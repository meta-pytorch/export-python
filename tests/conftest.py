# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
from pathlib import Path
from typing import Any

import torch

from torch_export_python._testing import SnapshotSpec

_ACCEPT = os.environ.get("EXPECTTEST_ACCEPT") == "1"
_SEPARATOR = "# --- execution hashes ---\n"
_SNAPSHOT_DIR = Path(__file__).parent / "snapshots"
_END_HEADER = "# --- end generated header ---\n"
_SNAPSHOT_FILE_RE = re.compile(r"^(.+)_raw_pt\d+\.py$")
_SNAPSHOT_PATTERN = re.compile(r"^.+_raw_pt\d+\.py$")


def discover_all_specs() -> dict[str, SnapshotSpec]:
    specs: dict[str, SnapshotSpec] = {}
    for mod_path in sorted(_SNAPSHOT_DIR.glob("*.py")):
        if mod_path.name.startswith("_") or _SNAPSHOT_FILE_RE.match(mod_path.name):
            continue
        mod = importlib.import_module(f"tests.snapshots.{mod_path.stem}")
        gen = getattr(mod, "snapshot_specs", None)
        if gen is not None:
            specs.update(gen())
    return specs


def _spec_for_snapshot(filename: str) -> SnapshotSpec | None:
    m = _SNAPSHOT_FILE_RE.match(filename)
    if not m:
        return None
    return discover_all_specs().get(m.group(1))


def _parse_expected(path: Path) -> tuple[str, list[str]]:
    if not path.exists():
        return "", []
    text = path.read_text()
    if _SEPARATOR in text:
        source, hash_section = text.split(_SEPARATOR, 1)
        comment_lines = [
            line.lstrip("# ").strip()
            for line in hash_section.splitlines()
            if line.startswith("# ")
        ]
        if comment_lines:
            blob = "\n".join(comment_lines)
            hashes = json.loads(blob)
        else:
            hashes = []
        return source, hashes
    return text, []


def _write_expected(path: Path, source: str, hashes: list[str]) -> None:
    parts = [source]
    if hashes:
        parts.append(_SEPARATOR)
        blob = json.dumps(hashes, indent=1)
        parts.append("".join(f"# {line}\n" for line in blob.splitlines()))
    path.write_text("".join(parts))


def _strip_generated_header(src: str) -> str:
    if _END_HEADER in src:
        return src.split(_END_HEADER, 1)[1]
    return src


def _hash_outputs(result: Any) -> list[str]:
    if not isinstance(result, tuple):
        result = (result,)
    hashes = []
    for t in result:
        raw = t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        hashes.append(hashlib.sha256(raw).hexdigest())
    return hashes
