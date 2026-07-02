# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""End-to-end tests for torch_export_python."""

from __future__ import annotations

import importlib
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch.export import Dim

from tests.snapshots import flex_attention, rms_norm, xsa_fwd
from torch_export_python import torch_export_python
from torch_export_python._testing import gpu_only
from torch_export_python.export import DynamicShapes

# ---------------------------------------------------------------------------
# End-to-end tests: export -> exec -> bitwise compare vs torch.compile
# ---------------------------------------------------------------------------


def _compile_reference(
    fn: Any,
    args: tuple[torch.Tensor, ...],
    dynamic_shapes: DynamicShapes | None = None,
) -> Any:
    """Run fn through torch.compile and return the result.

    Marks the same dimensions dynamic so Inductor sees the same symbolic shapes.
    """
    if dynamic_shapes:
        import inspect

        sig = inspect.signature(fn)
        param_names = [
            p.name
            for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        for name, shape_spec in dynamic_shapes.items():
            idx = param_names.index(name)
            for dim_idx, d in enumerate(shape_spec):
                if isinstance(d, Dim) and d is not Dim.STATIC:
                    torch._dynamo.mark_dynamic(args[idx], dim_idx)
    compiled = torch.compile(fn)
    return compiled(*args)


def _assert_bitwise_equal(exported: Any, reference: Any) -> None:
    assert isinstance(exported, tuple) == isinstance(reference, tuple), (
        f"Return type mismatch: exported is {type(exported).__name__}, "
        f"reference is {type(reference).__name__}"
    )
    if not isinstance(exported, tuple):
        exported = (exported,)
    if not isinstance(reference, tuple):
        reference = (reference,)
    assert len(exported) == len(reference), (
        f"Length mismatch: {len(exported)} vs {len(reference)}"
    )
    for i, (exp, ref) in enumerate(zip(exported, reference)):
        torch.testing.assert_close(exp, ref, atol=0, rtol=0, msg=f"output {i}")


@gpu_only
def test_xsa_fwd_e2e() -> None:
    args = xsa_fwd.make_args(n_kv=4, head_dim=128)
    ds = {
        "output": (xsa_fwd.B, xsa_fwd.T, Dim.STATIC, Dim.STATIC),
        "xv": (xsa_fwd.B, xsa_fwd.T, Dim.STATIC, Dim.STATIC),
    }

    kernel = torch_export_python(xsa_fwd.xsa_with_stats, args, dynamic_shapes=ds)

    exported_result = kernel.run(*args)
    compiled_result = _compile_reference(xsa_fwd.xsa_with_stats, args, ds)
    _assert_bitwise_equal(exported_result, compiled_result)


@gpu_only
def test_xsa_fwd_static_e2e() -> None:
    args = xsa_fwd.make_args(n_kv=8, head_dim=64)

    kernel = torch_export_python(xsa_fwd.xsa_with_stats, args)

    exported_result = kernel.run(*args)
    compiled_result = _compile_reference(xsa_fwd.xsa_with_stats, args)
    _assert_bitwise_equal(exported_result, compiled_result)


@gpu_only
def test_rms_norm_e2e() -> None:
    args = rms_norm.make_args(hidden_dim=256)

    kernel = torch_export_python(
        rms_norm.fn, args, dynamic_shapes=rms_norm.DYNAMIC_SHAPES
    )

    exported_result = kernel.run(*args)
    compiled_result = _compile_reference(rms_norm.fn, args, rms_norm.DYNAMIC_SHAPES)
    _assert_bitwise_equal(exported_result, compiled_result)


@gpu_only
def test_flex_attention_e2e() -> None:
    args = flex_attention.make_args()

    kernel = torch_export_python(flex_attention.flex_attention_causal, args)

    exported_result = kernel.run(*args)
    compiled_result = _compile_reference(flex_attention.flex_attention_causal, args)
    _assert_bitwise_equal(exported_result, compiled_result)


@gpu_only
def test_dynamic_shapes() -> None:
    """Export with one (B,T), run with different (B,T) — verify correctness."""
    export_args = rms_norm.make_args(B=2, T=64)

    kernel = torch_export_python(
        rms_norm.fn, export_args, dynamic_shapes=rms_norm.DYNAMIC_SHAPES
    )

    run_args = rms_norm.make_args(B=4, T=128)
    exported_result = kernel.run(*run_args)
    compiled_result = _compile_reference(rms_norm.fn, run_args, rms_norm.DYNAMIC_SHAPES)
    _assert_bitwise_equal(exported_result, compiled_result)


@gpu_only
def test_exported_kernel_metadata() -> None:
    """Verify that ExportedKernel reports correct metadata."""
    args = rms_norm.make_args(B=2, T=64)

    kernel = torch_export_python(
        rms_norm.fn, args, dynamic_shapes=rms_norm.DYNAMIC_SHAPES
    )

    assert kernel.dynamic_shape_names == ["B", "T"]
    assert kernel.tensor_arg_count == 2


@gpu_only
def test_save_to_file_and_reload() -> None:
    """Exercise the real user workflow: export, save .py file, import, call."""
    args = rms_norm.make_args(hidden_dim=256)
    kernel = torch_export_python(
        rms_norm.fn, args, dynamic_shapes=rms_norm.DYNAMIC_SHAPES
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "my_kernel.py"
        path.write_text(kernel.source)

        spec = importlib.util.spec_from_file_location("my_kernel", path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        result = mod.call(*args)
        compiled_result = _compile_reference(rms_norm.fn, args, rms_norm.DYNAMIC_SHAPES)
        _assert_bitwise_equal(result, compiled_result)
