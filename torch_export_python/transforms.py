# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""AST-based source-to-source transforms for raw Inductor output → standalone Python.

Takes raw Inductor-generated Python code (from run_and_get_code) and produces
standalone Python that depends only on torch, triton, and triton.language.

Pipeline:
1. Kernel extraction: async_compile.triton() → @triton.jit + kernel[grid]() launches
2. Structural transforms: strip benchmark tail, extract call(), remove device guards
3. Content transforms: strip debug comments, replace helpers, remove inductor calls
4. AST-based DCE: remove unused imports, unused assignments, collapse blanks
"""

from __future__ import annotations

import ast


def strip_inductor_boilerplate(src: str, *, version: str = "") -> str:
    """Full transform pipeline: raw Inductor output -> cleaned Python."""
    src, kernel_meta = _extract_and_inline_kernels(src)
    src = _convert_run_to_launch(src, kernel_meta)

    src = _strip_benchmark_tail(src)
    src = _extract_call_from_runner(src)
    src = _strip_debug_comments(src)
    src = _remove_device_guards(src)
    src = _replace_triton_helpers(src)
    src = _remove_inductor_calls(src)
    src = _add_unboxed_call(src)
    src = _cleanup_source(src)
    src = _add_generated_header(src, version=version)
    return src


# ---------------------------------------------------------------------------
# Phase 1: Kernel extraction (inlined from PyTorch's get_clean_triton)
# ---------------------------------------------------------------------------


class _KernelMeta:
    """Launch metadata extracted from a @triton_heuristics decorator."""

    __slots__ = (
        "heuristic_type",
        "size_hints",
        "reduction_hint",
        "constexpr_params",
        "non_constexpr_params",
        "num_warps",
        "num_stages",
        "inductor_meta",
    )

    def __init__(
        self,
        heuristic_type: str,
        size_hints: dict[str, int],
        reduction_hint: str,
        constexpr_params: list[str],
        non_constexpr_params: list[str],
        num_warps: int | None = None,
        num_stages: int | None = None,
        inductor_meta: dict[str, object] | None = None,
    ) -> None:
        self.heuristic_type = heuristic_type
        self.size_hints = size_hints
        self.reduction_hint = reduction_hint
        self.constexpr_params = constexpr_params
        self.non_constexpr_params = non_constexpr_params
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.inductor_meta = inductor_meta or {}


def _extract_and_inline_kernels(src: str) -> tuple[str, dict[str, _KernelMeta]]:
    """Extract kernel metadata, strip Inductor wrappers, and inline kernel sources.

    Parses the outer source as AST to find async_compile.triton() assignments,
    extracts metadata from the @triton_heuristics decorators inside each kernel
    string, then replaces the assignments with cleaned kernel code (decorator
    stripped) and removes async_compile boilerplate.
    """
    tree = ast.parse(src)
    line_offsets = _line_offsets(src)
    kernel_meta: dict[str, _KernelMeta] = {}
    replacements: list[tuple[int, int, str]] = []

    for node in tree.body:
        if isinstance(node, ast.Assign) and _is_triton_kernel_assign(node):
            kernel_name = node.value.args[0].value
            kernel_src = node.value.args[1].value
            meta, cleaned = _parse_and_clean_kernel(kernel_src)
            kernel_meta[kernel_name] = meta
            replacements.append(
                (
                    _node_start(line_offsets, node),
                    _node_end(line_offsets, node),
                    cleaned,
                )
            )
        elif _is_async_compile_boilerplate(node):
            replacements.append(
                (
                    _node_start(line_offsets, node),
                    _node_end(line_offsets, node),
                    "",
                )
            )

    for start, end, replacement in sorted(replacements, reverse=True):
        src = src[:start] + replacement + src[end:]

    return src, kernel_meta


def _is_triton_kernel_assign(node: ast.Assign) -> bool:
    if len(node.targets) != 1:
        return False
    v = node.value
    return (
        isinstance(v, ast.Call)
        and isinstance(v.func, ast.Attribute)
        and isinstance(v.func.value, ast.Name)
        and v.func.value.id == "async_compile"
        and v.func.attr == "triton"
        and len(v.args) >= 2
        and isinstance(v.args[0], ast.Constant)
        and isinstance(v.args[1], ast.Constant)
    )


def _is_async_compile_boilerplate(node: ast.AST) -> bool:
    if isinstance(node, ast.Assign):
        return (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "async_compile"
        )
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        func = node.value.func
        return (
            isinstance(func, ast.Attribute)
            and isinstance(func.value, ast.Name)
            and func.value.id == "async_compile"
        )
    if isinstance(node, ast.Delete):
        return any(
            isinstance(t, ast.Name) and t.id == "async_compile" for t in node.targets
        )
    return False


def _parse_and_clean_kernel(kernel_src: str) -> tuple[_KernelMeta, str]:
    """Parse metadata from @triton_heuristics decorator and strip it."""
    tree = ast.parse(kernel_src)

    func_def = next(
        (n for n in tree.body if isinstance(n, ast.FunctionDef)),
        None,
    )
    assert func_def is not None, "No function definition in kernel source"

    heuristic_dec = None
    for dec in func_def.decorator_list:
        if (
            isinstance(dec, ast.Call)
            and isinstance(dec.func, ast.Attribute)
            and isinstance(dec.func.value, ast.Name)
            and dec.func.value.id == "triton_heuristics"
        ):
            heuristic_dec = dec
            break
    assert heuristic_dec is not None, "No @triton_heuristics decorator found"

    heuristic_type = heuristic_dec.func.attr
    constexpr_params, non_constexpr_params = _classify_params(func_def)
    meta = _KernelMeta(
        heuristic_type=heuristic_type,
        size_hints=_extract_size_hints(heuristic_dec),
        reduction_hint=_extract_reduction_hint(heuristic_dec),
        constexpr_params=constexpr_params,
        non_constexpr_params=non_constexpr_params,
        num_warps=_extract_int_kwarg(heuristic_dec, "num_warps"),
        num_stages=_extract_int_kwarg(heuristic_dec, "num_stages"),
        inductor_meta=_extract_inductor_meta(heuristic_dec),
    )

    lines = kernel_src.split("\n")
    cleaned = "\n".join(
        lines[: heuristic_dec.lineno - 1] + lines[heuristic_dec.end_lineno :]
    )
    return meta, cleaned


def _extract_size_hints(decorator: ast.Call) -> dict[str, int]:
    for kw in decorator.keywords:
        if kw.arg == "size_hints" and isinstance(kw.value, ast.Dict):
            return {
                k.value: v.value
                for k, v in zip(kw.value.keys, kw.value.values)
                if isinstance(k, ast.Constant) and isinstance(v, ast.Constant)
            }
    return {}


def _extract_reduction_hint(decorator: ast.Call) -> str:
    for kw in decorator.keywords:
        if kw.arg == "reduction_hint" and isinstance(kw.value, ast.Attribute):
            return kw.value.attr
    return "DEFAULT"


def _extract_int_kwarg(decorator: ast.Call, name: str) -> int | None:
    for kw in decorator.keywords:
        if kw.arg == name and isinstance(kw.value, ast.Constant):
            value = kw.value.value
            if isinstance(value, int):
                return value
    return None


def _extract_inductor_meta(decorator: ast.Call) -> dict[str, object]:
    for kw in decorator.keywords:
        if kw.arg == "inductor_meta":
            try:
                value = ast.literal_eval(kw.value)
            except (ValueError, SyntaxError):
                return {}
            if isinstance(value, dict):
                return value
    return {}


def _classify_params(
    func_def: ast.FunctionDef,
) -> tuple[list[str], list[str]]:
    constexpr: list[str] = []
    non_constexpr: list[str] = []
    for arg in func_def.args.args:
        if (
            arg.annotation is not None
            and isinstance(arg.annotation, ast.Attribute)
            and isinstance(arg.annotation.value, ast.Name)
            and arg.annotation.value.id == "tl"
            and arg.annotation.attr == "constexpr"
        ):
            constexpr.append(arg.arg)
        else:
            non_constexpr.append(arg.arg)
    return constexpr, non_constexpr


def _convert_run_to_launch(src: str, kernel_meta: dict[str, _KernelMeta]) -> str:
    """Convert kernel.run() calls to kernel[grid]() launch syntax.

    Preserves the original dynamic expressions from the .run() arguments,
    avoiding the static-to-dynamic round-trip that get_clean_triton required.
    """
    tree = ast.parse(src)
    line_offsets = _line_offsets(src)

    run_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "run"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in kernel_meta
    ]
    run_calls.sort(key=lambda n: _node_start(line_offsets, n), reverse=True)

    for call in run_calls:
        kernel_name = call.func.value.id
        meta = kernel_meta[kernel_name]

        pos_args = [ast.get_source_segment(src, arg) or "" for arg in call.args]

        if meta.heuristic_type == "template":
            grid_args, all_args = _template_launch_args(meta, pos_args)
        else:
            grid_args, all_args = _heuristic_launch_args(meta, pos_args)

        replacement = _format_triton_launch(
            kernel_name, grid_args, all_args, call.col_offset
        )

        start = _node_start(line_offsets, call)
        end = _node_end(line_offsets, call)
        src = src[:start] + replacement + src[end:]

    return src


def _heuristic_launch_args(
    meta: _KernelMeta, pos_args: list[str]
) -> tuple[list[str], list[str]]:
    launch = _launch_params(meta)
    num_warps = launch.pop("num_warps", 4)
    num_stages = launch.pop("num_stages", 1)

    xnumel_idx = _xnumel_param_index(meta)
    if xnumel_idx is not None and xnumel_idx < len(pos_args):
        xnumel_expr = pos_args[xnumel_idx]
    else:
        xnumel_expr = pos_args[-2] if len(pos_args) >= 2 else "1"

    xblock = launch.get("XBLOCK", 1)
    grid_args = [f"triton.cdiv({xnumel_expr}, {xblock})", "1", "1"]

    all_args: list[str] = list(pos_args)
    all_args.extend(f"{k}={v}" for k, v in launch.items())
    all_args.append(f"num_warps={num_warps}")
    all_args.append(f"num_stages={num_stages}")
    return grid_args, all_args


def _template_launch_args(
    meta: _KernelMeta, pos_args: list[str]
) -> tuple[list[str], list[str]]:
    if meta.inductor_meta.get("grid_type") != "FixedGrid":
        raise ValueError(
            "Only FixedGrid @triton_heuristics.template kernels are supported"
        )

    extra_launcher_args = meta.inductor_meta.get("extra_launcher_args")
    if not (
        isinstance(extra_launcher_args, list)
        and all(isinstance(arg, str) for arg in extra_launcher_args)
    ):
        raise ValueError(
            "FixedGrid template kernels must provide extra_launcher_args"
        )

    n_grid_args = len(extra_launcher_args)
    if n_grid_args > 3:
        raise ValueError("Triton launch grids with more than 3 dims are unsupported")
    if len(pos_args) < n_grid_args:
        raise ValueError("Template kernel launch is missing FixedGrid arguments")

    kernel_args = pos_args[: len(pos_args) - n_grid_args]
    grid_args = pos_args[len(pos_args) - n_grid_args :]
    grid_args.extend(["1"] * (3 - len(grid_args)))

    all_args = list(kernel_args)
    all_args.append(f"num_warps={meta.num_warps or 4}")
    all_args.append(f"num_stages={meta.num_stages or 1}")
    return grid_args, all_args


def _xnumel_param_index(meta: _KernelMeta) -> int | None:
    """Find the index of the xnumel parameter in the kernel's non-constexpr params."""
    for i, name in enumerate(meta.non_constexpr_params):
        if name == "xnumel":
            return i
    return None


def _launch_params(meta: _KernelMeta) -> dict[str, int]:
    """Call Inductor's heuristic functions to select launch configuration."""
    from torch._inductor.runtime.hints import ReductionHint
    from torch._inductor.runtime.triton_heuristics import (
        persistent_reduction as persistent_reduction_heuristic,
    )
    from torch._inductor.runtime.triton_heuristics import (
        pointwise as pointwise_heuristic,
    )
    from torch._inductor.runtime.triton_heuristics import (
        reduction as reduction_heuristic,
    )

    hint_map = {
        "INNER": ReductionHint.INNER,
        "OUTER": ReductionHint.OUTER,
        "OUTER_TINY": ReductionHint.OUTER_TINY,
        "DEFAULT": ReductionHint.DEFAULT,
    }
    reduction_hint = hint_map.get(meta.reduction_hint, ReductionHint.DEFAULT)

    triton_meta: dict[str, object] = {
        "native_matmul": False,
        "device": _heuristic_device_properties(),
        "signature": dict.fromkeys(
            meta.non_constexpr_params + meta.constexpr_params, ""
        ),
    }

    heuristic_fn = {
        "persistent_reduction": persistent_reduction_heuristic,
        "reduction": reduction_heuristic,
        "pointwise": pointwise_heuristic,
    }.get(meta.heuristic_type)

    assert heuristic_fn is not None, f"Unknown heuristic type: {meta.heuristic_type}"

    kwargs: dict[str, object] = {
        "size_hints": meta.size_hints,
        "triton_meta": triton_meta,
        "inductor_meta": dict(meta.inductor_meta),
        "return_configs": True,
    }
    if meta.heuristic_type != "pointwise":
        kwargs["reduction_hint"] = reduction_hint

    configs = heuristic_fn(**kwargs)
    assert configs, f"No configs generated for {meta.heuristic_type}"

    config = configs[0]
    result: dict[str, int] = {}
    for param in meta.constexpr_params:
        if param in config.kwargs:
            result[param] = config.kwargs[param]
    result["num_warps"] = config.num_warps
    result["num_stages"] = config.num_stages
    return result


def _heuristic_device_properties() -> object:
    import torch
    from torch._inductor.runtime.hints import DeviceProperties

    if torch.cuda.is_available():
        return DeviceProperties.create(torch.device("cuda", torch.cuda.current_device()))

    return DeviceProperties(
        type="cuda",
        index=0,
        multi_processor_count=1,
        cc=0,
        major=None,
        regs_per_multiprocessor=None,
        max_threads_per_multi_processor=None,
        max_threads_per_block=1024,
        warp_size=32,
    )


# ---------------------------------------------------------------------------
# Phase 2: Structural transforms
# ---------------------------------------------------------------------------


def _strip_benchmark_tail(src: str) -> str:
    """Remove get_args, benchmark_compiled_module, and __main__ guard."""
    for marker in ["\n\ndef get_args():\n", "\n\ndef benchmark_compiled_module"]:
        idx = src.rfind(marker)
        if idx != -1:
            return src[:idx].rstrip() + "\n"
    return src


def _extract_call_from_runner(src: str) -> str:
    """Extract call() from Runner class, make it a top-level function."""
    tree = ast.parse(src)

    runner_class = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Runner":
            runner_class = node
            break

    if runner_class is None:
        return src

    call_method = None
    for node in runner_class.body:
        if isinstance(node, ast.FunctionDef) and node.name == "call":
            call_method = node
            break

    if call_method is None:
        return src

    lines = src.split("\n")

    body_start = call_method.body[0].lineno - 1
    body_end = call_method.body[-1].end_lineno
    method_line = lines[call_method.lineno - 1]
    method_indent = len(method_line) - len(method_line.lstrip())
    body_indent = method_indent + 4

    body_lines = []
    for i in range(body_start, body_end):
        line = lines[i]
        if line.strip() == "":
            body_lines.append("")
        elif line.startswith(" " * body_indent):
            body_lines.append("    " + line[body_indent:])
        else:
            body_lines.append(line)

    call_fn = "\ndef call(args):\n" + "\n".join(body_lines) + "\n"
    before_runner = "\n".join(lines[: runner_class.lineno - 1])

    remaining = lines[runner_class.end_lineno :]
    filtered = [
        line
        for line in remaining
        if line.strip()
        not in {
            "runner = Runner(partitions=[])",
            "call = runner.call",
            "recursively_apply_fns = runner.recursively_apply_fns",
        }
    ]

    return before_runner + call_fn + "\n".join(filtered)


def _remove_device_guards(src: str) -> str:
    """Remove torch.cuda._DeviceGuard and set_device, de-indent body."""
    lines = src.split("\n")
    result: list[str] = []
    dedent_col = -1

    for line in lines:
        stripped = line.lstrip()
        indent = len(line) - len(stripped)

        if "torch.cuda._DeviceGuard" in stripped and stripped.startswith("with "):
            dedent_col = indent
            continue

        if dedent_col >= 0 and "torch.cuda.set_device" in stripped:
            continue

        if dedent_col >= 0:
            if line.strip() == "":
                result.append("")
            elif indent > dedent_col:
                result.append(line[:dedent_col] + line[dedent_col + 4 :])
            else:
                dedent_col = -1
                result.append(line)
        else:
            result.append(line)

    return "\n".join(result)


# ---------------------------------------------------------------------------
# Phase 3: Content transforms
# ---------------------------------------------------------------------------


_DEBUG_COMMENT_HEADERS = (
    "# kernel path:",
    "# Topologically Sorted Source Nodes:",
    "# Source node to ATen node mapping:",
    "# Graph fragment:",
    "# AOT ID:",
)


def _strip_debug_comments(src: str) -> str:
    """Remove inductor debug comment blocks."""
    lines = src.split("\n")
    cleaned: list[str] = []
    skip = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(_DEBUG_COMMENT_HEADERS):
            skip = True
            continue
        if skip and stripped.startswith("#   "):
            continue
        if skip and stripped.startswith("# ") and "return" in stripped:
            continue
        skip = False
        cleaned.append(line)
    return "\n".join(cleaned)


_TRITON_HELPER_IMPLS: dict[str, tuple[str, str]] = {
    "triton_helpers.maximum": (
        "_triton_helpers_maximum",
        "@triton.jit\n"
        "def _triton_helpers_maximum(a, b):\n"
        "    return tl.where(a != a, a, tl.where(a > b, a, b))\n",
    ),
}


def _replace_triton_helpers(src: str) -> str:
    """Replace torch._inductor.runtime helper references with standalone equivalents."""
    src = src.replace("tl_math.abs(", "tl.abs(")
    src = src.replace("tl_math.exp(", "tl.exp(")
    src = src.replace("tl_math.log(", "tl.log(")
    src = src.replace("tl_math.sqrt(", "tl.sqrt(")
    src = src.replace("libdevice.sqrt(", "tl.sqrt(")
    src = src.replace("libdevice.rsqrt(", "tl.math.rsqrt(")

    helpers_to_inject: list[str] = []
    for old_name, (new_name, impl) in _TRITON_HELPER_IMPLS.items():
        if old_name in src:
            src = src.replace(old_name, new_name)
            helpers_to_inject.append(impl)

    if helpers_to_inject:
        idx = src.find("@triton.jit")
        if idx != -1:
            injection = "\n\n".join(helpers_to_inject) + "\n\n"
            src = src[:idx] + injection + src[idx:]

    for prefix in ("tl_math.", "libdevice."):
        if prefix in src:
            raise ValueError(
                f"Generated Triton source still contains '{prefix}' after replacement. "
                f"Add a mapping for the unmapped call to _replace_triton_helpers()."
            )

    return src


def _remove_inductor_calls(src: str) -> str:
    """Remove inductor runtime calls not needed in standalone code."""
    lines = src.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        if stripped == "triton_helpers.set_driver_to_gpu()":
            continue
        if "get_raw_stream(" in stripped:
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def _count_return_elements(func_def: ast.FunctionDef) -> int:
    """Count the number of elements in the function's return tuple."""
    for stmt in reversed(func_def.body):
        if isinstance(stmt, ast.Return) and stmt.value is not None:
            if isinstance(stmt.value, ast.Tuple):
                return len(stmt.value.elts)
            return 1
    return 1


def _add_unboxed_call(src: str) -> str:  # noqa: C901
    """Rename call(args) to _call(args) and add an unboxed call() wrapper.

    Inductor always returns a tuple.  When the original function returned a
    single tensor, the wrapper unwraps it so the calling convention matches.
    """
    tree = ast.parse(src)

    call_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "call":
            call_fn = node
            break

    if call_fn is None:
        return src

    arg_names: list[str] = []
    for stmt in call_fn.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        if isinstance(stmt.value, ast.Name) and stmt.value.id == "args":
            target = stmt.targets[0]
            if isinstance(target, ast.Tuple):
                arg_names = [elt.id for elt in target.elts if isinstance(elt, ast.Name)]
            elif isinstance(target, ast.Name):
                arg_names = [target.id]
            break

    if not arg_names:
        return src

    n_outputs = _count_return_elements(call_fn)

    lines = src.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("def call(args)"):
            lines[i] = line.replace("def call(args)", "def _call(args)", 1)
            break

    params = ", ".join(arg_names)
    if n_outputs == 1:
        wrapper_lines = ["", f"def call({params}):", f"    return _call([{params}])[0]"]
    else:
        wrapper_lines = ["", f"def call({params}):", f"    return _call([{params}])"]
    insert_at = call_fn.end_lineno
    lines[insert_at:insert_at] = wrapper_lines

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Phase 4: AST-based dead code elimination
# ---------------------------------------------------------------------------


def _cleanup_source(src: str) -> str:
    """Remove unused imports, assignments, and collapse blank lines."""
    src = _remove_duplicate_imports(src)
    src = _prune_unused_import_aliases(src)
    src = _remove_unused_imports(src)
    src = _remove_unused_top_level_assignments(src)
    src = _collapse_blank_lines(src)
    return src


def _remove_duplicate_imports(src: str) -> str:
    tree = ast.parse(src)
    seen: set[str] = set()
    removable: set[int] = set()
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        key = ast.get_source_segment(src, node)
        if key is None:
            continue
        if key in seen:
            removable.update(range(node.lineno, node.end_lineno + 1))
        else:
            seen.add(key)
    return _remove_lines(src, removable)


def _prune_unused_import_aliases(src: str) -> str:
    """Remove individual unused aliases from multi-alias import statements."""
    tree = ast.parse(src)
    loaded = _loaded_names(tree)
    replacements: dict[int, str] = {}
    for node in tree.body:
        if not isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if node.lineno != node.end_lineno:
            continue
        used = [a for a in node.names if _imported_name(a) in loaded]
        if not used or len(used) == len(node.names):
            continue
        replacements[node.lineno] = _format_import_node(node, used)
    if not replacements:
        return src
    lines = src.splitlines()
    for lineno, replacement in replacements.items():
        lines[lineno - 1] = replacement
    return "\n".join(lines) + "\n"


def _remove_unused_imports(src: str) -> str:
    tree = ast.parse(src)
    loaded = _loaded_names(tree)
    removable: set[int] = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if _all_aliases_unused(node.names, loaded):
                removable.update(range(node.lineno, node.end_lineno + 1))
    return _remove_lines(src, removable)


def _remove_unused_top_level_assignments(src: str) -> str:
    tree = ast.parse(src)
    loaded = _loaded_names(tree)
    removable: set[int] = set()
    for node in tree.body:
        name = _single_assignment_target_name(node)
        if name is None or name in {"call"}:
            continue
        if name in loaded or _assignment_has_side_effects(node):
            continue
        removable.update(range(node.lineno, node.end_lineno + 1))
    return _remove_lines(src, removable)


def _collapse_blank_lines(src: str) -> str:
    lines = src.splitlines()
    collapsed: list[str] = []
    blank_count = 0
    for line in lines:
        if line.strip():
            blank_count = 0
            collapsed.append(line)
        elif blank_count < 1:
            blank_count += 1
            collapsed.append(line)
    return "\n".join(collapsed).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Generated header
# ---------------------------------------------------------------------------


def _add_generated_header(src: str, *, version: str = "") -> str:
    header = "# @" + "generated by torch_export_python — do not hand-edit\n"
    if version:
        header += f"# {version}\n"
    return header + src


# ---------------------------------------------------------------------------
# AST helpers: general
# ---------------------------------------------------------------------------


def _is_function_named(node: ast.AST, name: str) -> bool:
    return isinstance(node, ast.FunctionDef) and node.name == name


def _is_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    test = node.test
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.Eq)
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )


def _loaded_names(tree: ast.AST) -> set[str]:
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def _imported_name(alias: ast.alias) -> str:
    if alias.asname is not None:
        return alias.asname
    return alias.name.split(".", 1)[0]


def _all_aliases_unused(aliases: list[ast.alias], loaded: set[str]) -> bool:
    return all(_imported_name(a) not in loaded for a in aliases)


def _format_import_node(
    node: ast.Import | ast.ImportFrom, aliases: list[ast.alias]
) -> str:
    if isinstance(node, ast.Import):
        return "import " + ", ".join(_format_alias(a) for a in aliases)
    module = "." * node.level + (node.module or "")
    return f"from {module} import " + ", ".join(_format_alias(a) for a in aliases)


def _format_alias(alias: ast.alias) -> str:
    if alias.asname is None:
        return alias.name
    return f"{alias.name} as {alias.asname}"


def _single_assignment_target_name(node: ast.AST) -> str | None:
    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    ):
        return node.targets[0].id
    return None


def _assignment_has_side_effects(node: ast.AST) -> bool:
    value = node.value if isinstance(node, (ast.Assign, ast.AnnAssign)) else None
    if value is None:
        return False
    return any(
        isinstance(child, (ast.Call, ast.Yield, ast.YieldFrom, ast.Await))
        for child in ast.walk(value)
    )


def _remove_lines(src: str, removable: set[int]) -> str:
    if not removable:
        return src
    return (
        "\n".join(
            line
            for lineno, line in enumerate(src.splitlines(), start=1)
            if lineno not in removable
        )
        + "\n"
    )


# ---------------------------------------------------------------------------
# AST helpers: kernel launch formatting
# ---------------------------------------------------------------------------


def _line_offsets(source: str) -> list[int]:
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _node_start(line_offsets: list[int], node: ast.AST) -> int:
    return line_offsets[node.lineno - 1] + node.col_offset


def _node_end(line_offsets: list[int], node: ast.AST) -> int:
    return line_offsets[node.end_lineno - 1] + node.end_col_offset


def _format_triton_launch(
    kernel_name: str,
    grid_args: list[str],
    args: list[str],
    indent_columns: int,
) -> str:
    indent = " " * indent_columns
    inner_indent = " " * (indent_columns + 4)
    grid = "\n".join(f"{inner_indent}{arg}," for arg in grid_args)
    call_args = "\n".join(f"{inner_indent}{arg}," for arg in args)
    return f"{kernel_name}[(\n{grid}\n{indent})](\n{call_args}\n{indent})"
