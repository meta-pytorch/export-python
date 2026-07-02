# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Regenerate Inductor snapshot files for the current PyTorch version.

Usage:
    python tests/generate_snapshots.py               # generate all
    python tests/generate_snapshots.py rms_norm        # generate one

This produces <spec_name>_pt<version>.py files in tests/snapshots/.
Run `EXPECTTEST_ACCEPT=1 pytest tests/snapshots/` afterward to update
the .expected files.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from tests.conftest import discover_all_specs
from torch_export_python._testing import SnapshotSpec

_SNAPSHOT_DIR = Path(__file__).parent / "snapshots"

_GENERATED_HEADER = f"""\
# @{"generated"} by tests/generate_snapshots.py
# torch={torch.__version__}
# Do not edit manually -- regenerate with: python tests/generate_snapshots.py
# --- end generated header ---
"""


def _pt_version() -> str:
    v = torch.__version__
    parts = v.split(".")
    return f"pt{parts[0]}{parts[1]}"


def generate(op_name: str, spec: SnapshotSpec) -> Path:
    from torch_export_python import export_and_codegen

    torch.manual_seed(spec.seed)
    args = spec.make_args()

    src = export_and_codegen(spec.fn, args, dynamic_shapes=spec.dynamic_shapes)

    out_path = _SNAPSHOT_DIR / f"{op_name}_raw_{_pt_version()}.py"
    out_path.write_text(_GENERATED_HEADER + src)
    print(f"wrote {out_path}")
    return out_path


def main() -> None:
    all_specs = discover_all_specs()
    names = sys.argv[1:] if len(sys.argv) > 1 else list(all_specs.keys())
    for name in names:
        if name not in all_specs:
            print(f"unknown spec: {name} (available: {', '.join(all_specs)})")
            sys.exit(1)
        generate(name, all_specs[name])
    print("\nNow run: EXPECTTEST_ACCEPT=1 pytest tests/snapshots/")


if __name__ == "__main__":
    main()
