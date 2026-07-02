# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Main entry point for torch_export_python."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from torch_export_python.transforms import strip_inductor_boilerplate

DynamicShapes = dict[str, tuple[Any, ...]]


@dataclass
class ExportedKernel:
    """Result of torch_export_python: source code + calling convention metadata.

    The generated code exposes two calling conventions:

        call(t0, t1, ...)          # unboxed — natural Python signature
        _call([t0, t1, ...])       # boxed — list is consumed (frees refs early)

    ExportedKernel wraps these as run() and boxed_run() respectively.
    Tensors are in original function argument order. Dynamic shapes are
    derived from the input tensor shapes automatically.
    """

    source: str
    dynamic_shape_names: list[str]
    tensor_arg_count: int
    n_outputs: int = 1
    _module: Any = field(default=None, repr=False, compare=False)

    def _ensure_loaded(self) -> Any:
        if self._module is None:
            content_hash = hashlib.sha256(self.source.encode()).hexdigest()[:16]
            mod_name = f"_exported_kernel_{content_hash}"
            if mod_name in sys.modules:
                self._module = sys.modules[mod_name]
            else:
                tmpdir = tempfile.mkdtemp()
                mod_path = Path(tmpdir) / f"{mod_name}.py"
                mod_path.write_text(self.source)
                spec = importlib.util.spec_from_file_location(mod_name, mod_path)
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                sys.modules[mod_name] = mod
                spec.loader.exec_module(mod)
                self._module = mod
        return self._module

    def boxed_run(self, args: list[torch.Tensor]) -> Any:
        """Execute with the boxed calling convention: args list is consumed.

        The generated _call() calls args.clear() to free references early,
        so the input list will be empty after this call. Use this when you
        want to allow the kernel to deallocate inputs as soon as they're
        no longer needed.
        """
        result = self._ensure_loaded()._call(args)
        if self.n_outputs == 1:
            return result[0]
        return result

    def run(self, *args: torch.Tensor) -> Any:
        """Execute with a convenient non-boxed calling convention.

        Copies args into a temporary list so the caller's references stay
        live. For explicit lifetime control, use boxed_run() instead.
        """
        return self._ensure_loaded().call(*args)


def _inductor_codegen(
    ep: torch.export.ExportedProgram,
) -> str:
    """Compile an ExportedProgram through Inductor and return the generated source.

    Bypasses both torch._dynamo and aot_autograd entirely. Instead:
    1. Apply Inductor decompositions via ExportedProgram.run_decompositions()
    2. Run Inductor's pre-grad and joint graph passes
    3. Call compile_fx_inner directly for codegen

    This gives us full control over the calling convention — the generated
    code's args are exactly the ExportedProgram's placeholders with no
    reordering or symint lifting.
    """
    from unittest import mock

    from torch._dynamo.utils import detect_fake_mode
    from torch._inductor.compile_fx import (
        _recursive_joint_graph_passes,
        _recursive_pre_grad_passes,
        compile_fx_inner,
        output_node,
    )
    from torch._inductor.decomposition import select_decomp_table
    from torch._inductor.graph import GraphLowering
    from torch._inductor.virtualized import V

    decomposed_ep = ep.run_decompositions(decomp_table=select_decomp_table())
    gm = decomposed_ep.module()

    # Strip export artifacts that compile_fx_inner can't handle:
    # 1. Guard call_module nodes from torch.export
    for node in list(gm.graph.nodes):
        if node.op == "call_module" and "guards" in node.target:
            gm.graph.erase_node(node)
    # 2. _PyTreeCodeGen wrapping (Inductor needs plain CodeGen)
    gm.graph._codegen = torch.fx.graph.CodeGen()
    gm.graph.lint()
    gm.recompile()

    fake_inputs = [
        node.meta["val"] for node in gm.graph.nodes if node.op == "placeholder"
    ]

    fake_mode = detect_fake_mode(fake_inputs)
    if fake_mode is None:
        fake_mode = torch._subclasses.FakeTensorMode(allow_non_fake_inputs=True)

    gm = _recursive_pre_grad_passes(gm, fake_inputs)
    _recursive_joint_graph_passes(gm)

    out_node = output_node(gm)
    model_outputs = [a for a in out_node.args[0] if isinstance(a, torch.fx.Node)]
    out_node.meta["user_visible_output_idxs"] = list(range(len(model_outputs)))

    source_codes: list[str] = []

    def save_output_code(code: str) -> None:
        source_codes.append(code)

    with (
        mock.patch.object(GraphLowering, "save_output_code", save_output_code),
        V.set_fake_mode(fake_mode),
    ):
        compile_fx_inner(gm, fake_inputs, is_inference=True)

    if not source_codes:
        raise RuntimeError("Inductor produced no source code")
    return source_codes[0]


def _get_param_names(fn: Callable[..., Any], n_args: int) -> list[str]:
    try:
        sig = inspect.signature(fn)
        names = [
            p.name
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        return names[:n_args]
    except (ValueError, TypeError):
        return [f"x{i}" for i in range(n_args)]


def _build_wrapper_dynamic_shapes(
    fn: Callable[..., Any],
    n_args: int,
    dynamic_shapes: DynamicShapes | None,
) -> dict[str, Any] | None:
    if not dynamic_shapes:
        return None
    param_names = _get_param_names(fn, n_args)
    name_to_idx = {name: i for i, name in enumerate(param_names)}
    result = {}
    for name, shape_spec in dynamic_shapes.items():
        idx = name_to_idx.get(name)
        if idx is None:
            raise ValueError(
                f"Unknown parameter {name!r}. Available: {', '.join(param_names)}"
            )
        result[f"x{idx}"] = shape_spec
    return result


def _dynamic_shape_names(dynamic_shapes: DynamicShapes | None) -> list[str]:
    if not dynamic_shapes:
        return []
    from torch.export import Dim

    names: list[str] = []
    seen: set[str] = set()
    for shape_spec in dynamic_shapes.values():
        for d in shape_spec:
            if isinstance(d, Dim):
                if d.__name__ not in seen:
                    names.append(d.__name__)
                    seen.add(d.__name__)
    return names


def export_and_codegen(
    fn: Callable[..., Any],
    args: tuple[torch.Tensor, ...],
    *,
    dynamic_shapes: DynamicShapes | None = None,
) -> str:
    """Stage 1: trace fn via torch.export and run Inductor codegen.

    Returns raw Inductor source (with Runner class, benchmarks, debug comments
    still present). Call postprocess() on the result for a clean standalone
    kernel.
    """
    wrapper_shapes = _build_wrapper_dynamic_shapes(fn, len(args), dynamic_shapes)
    wrapper = _make_wrapper(fn, len(args))
    ep = torch.export.export(
        wrapper,
        args,
        dynamic_shapes=wrapper_shapes,
        strict=False,
    )
    return _inductor_codegen(ep)


def torch_export_python(
    fn: Callable[..., Any],
    args: tuple[torch.Tensor, ...],
    *,
    dynamic_shapes: DynamicShapes | None = None,
) -> ExportedKernel:
    """Export fn as standalone Python source code with inlined Triton kernels.

    Uses torch.export for tracing with dynamic shapes, then calls Inductor's
    compile_fx_inner directly (bypassing Dynamo and aot_autograd) for codegen.
    The generated call() uses a stable calling convention:

        kernel.run(t0, t1, ...)   # same args as the original function

    Dynamic shapes are specified as a dict mapping parameter names to shape
    tuples, using torch.export.Dim for dynamic dimensions and Dim.STATIC
    for static ones::

        from torch.export import Dim
        B = Dim("B")
        kernel = torch_export_python(fn, args, dynamic_shapes={
            "x": (B, Dim.STATIC, Dim.STATIC),
            "weight": (Dim.STATIC,),
        })

    Args:
        fn: Eager PyTorch function to compile (forward only).
        args: Example input tensors for tracing.
        dynamic_shapes: Dict mapping parameter names to shape tuples.
            Each tuple element is either a Dim (dynamic), a Dim expression
            like B * 2 (derived dynamic), or Dim.STATIC (static).

    Returns:
        ExportedKernel with source code and calling convention metadata.
    """
    raw_src = export_and_codegen(fn, args, dynamic_shapes=dynamic_shapes)
    return postprocess(
        raw_src,
        dynamic_shape_names=_dynamic_shape_names(dynamic_shapes),
        tensor_arg_count=len(args),
        version=f"torch={torch.__version__}",
    )


def _count_source_outputs(src: str) -> int:
    """Count the number of return elements in the generated _call function."""
    import ast

    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_call":
            for stmt in reversed(node.body):
                if isinstance(stmt, ast.Return) and stmt.value is not None:
                    if isinstance(stmt.value, ast.Tuple):
                        return len(stmt.value.elts)
                    return 1
    return 1


def postprocess(
    raw_src: str,
    *,
    dynamic_shape_names: list[str] | None = None,
    tensor_arg_count: int = 0,
    version: str = "",
) -> ExportedKernel:
    """Clean raw Inductor codegen output and wrap it in an ExportedKernel.

    Applies strip_inductor_boilerplate to remove benchmark code, extract
    the call function, and strip debug comments, then returns an
    ExportedKernel ready for execution via kernel.run().
    """
    src = strip_inductor_boilerplate(raw_src, version=version)
    return ExportedKernel(
        source=src,
        dynamic_shape_names=dynamic_shape_names or [],
        tensor_arg_count=tensor_arg_count,
        n_outputs=_count_source_outputs(src),
    )


def _make_wrapper(fn: Callable[..., Any], n_args: int) -> torch.nn.Module:
    """Wrap fn in an nn.Module for torch.export.export (which requires nn.Module)."""

    class Wrapper(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._fn = fn

    param_names = [f"x{i}" for i in range(n_args)]
    params_str = ", ".join(param_names)
    code = f"def forward(self, {params_str}):\n    return self._fn({params_str})\n"
    ns: dict[str, Any] = {}
    exec(code, ns)  # noqa: S102
    Wrapper.forward = ns["forward"]  # type: ignore[attr-defined]
    return Wrapper()
