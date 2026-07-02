# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Snapshot tests: transform correctness and execution hash checks.

Parametrized version of the conftest.py pytest_collect_file approach,
compatible with Buck's test runner which only collects from explicit srcs.
"""

from __future__ import annotations

import re

import pytest
import torch

from tests.conftest import (
    _ACCEPT,
    _SNAPSHOT_DIR,
    _SNAPSHOT_PATTERN,
    _hash_outputs,
    _parse_expected,
    _spec_for_snapshot,
    _strip_generated_header,
    _write_expected,
)

_VERSION_RE = re.compile(r"^# (torch=\S+)", re.MULTILINE)

_HASH_DEVICE = "NVIDIA B200"


def _is_hash_device() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_name(0) == _HASH_DEVICE


requires_hash_device = pytest.mark.skipif(
    not _is_hash_device(),
    reason=f"Execution hashes are generated on {_HASH_DEVICE}",
)

_SNAPSHOT_FILES = sorted(
    p.name for p in _SNAPSHOT_DIR.glob("*.py") if _SNAPSHOT_PATTERN.match(p.name)
)


@pytest.mark.parametrize("filename", _SNAPSHOT_FILES)
def test_transform(filename: str) -> None:
    input_path = _SNAPSHOT_DIR / filename
    expected_path = input_path.with_suffix(".expected")

    spec = _spec_for_snapshot(filename)
    assert spec is not None, f"No SnapshotSpec found for {filename}"

    full_text = input_path.read_text()
    m = _VERSION_RE.search(full_text)
    version = m.group(1) if m else ""
    raw_src = _strip_generated_header(full_text)
    actual = spec.postprocess(raw_src, version=version).source

    expected_source, existing_hashes = _parse_expected(expected_path)

    if _ACCEPT:
        if actual != expected_source:
            _write_expected(expected_path, actual, existing_hashes)
        return

    assert expected_path.exists(), (
        f"{expected_path.name} not found. Run with EXPECTTEST_ACCEPT=1 to create it."
    )

    assert actual == expected_source, (
        f"Transformed source does not match {expected_path.name}. "
        f"Run with EXPECTTEST_ACCEPT=1 to update."
    )


@requires_hash_device
@pytest.mark.parametrize("filename", _SNAPSHOT_FILES)
def test_execution(filename: str) -> None:
    input_path = _SNAPSHOT_DIR / filename
    expected_path = input_path.with_suffix(".expected")

    spec = _spec_for_snapshot(filename)
    assert spec is not None, f"No SnapshotSpec found for {filename}"

    raw_src = _strip_generated_header(input_path.read_text())
    result = spec.run(raw_src)
    actual_hashes = _hash_outputs(result)

    existing_source, expected_hashes = _parse_expected(expected_path)

    if _ACCEPT:
        if actual_hashes != expected_hashes:
            _write_expected(expected_path, existing_source, actual_hashes)
        return

    assert expected_hashes, (
        f"No execution hashes in {expected_path.name}. "
        f"Run with EXPECTTEST_ACCEPT=1 on a GPU machine to create them."
    )

    assert actual_hashes == expected_hashes, (
        f"Execution hashes do not match {expected_path.name}. "
        f"Run with EXPECTTEST_ACCEPT=1 to update."
    )
