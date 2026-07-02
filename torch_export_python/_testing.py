# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Test utilities for torch_export_python.

Types and helpers used by snapshot specs, e2e tests, and generate.py.
Import from here — never from tests/ via module path.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import pytest
import torch

from torch_export_python.export import DynamicShapes

gpu_only = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)


@dataclass
class SnapshotSpec:
    """Everything needed to generate and test an Inductor snapshot."""

    fn: Callable[..., Any]
    dynamic_shapes: DynamicShapes | None = None
    make_args: Callable[[], tuple[torch.Tensor, ...]] = field(default=lambda: ())
    seed: int = 42

    def postprocess(self, raw_src: str, version: str = "") -> Any:
        from torch_export_python.export import postprocess

        return postprocess(raw_src, version=version)

    def run(self, raw_src: str) -> Any:
        torch.manual_seed(self.seed)
        args = self.make_args()
        kernel = self.postprocess(raw_src)
        return kernel.run(*args)
