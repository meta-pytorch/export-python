# Inductor Snapshots

Raw Inductor output snapshots used to test `postprocess`
(transform raw Inductor output into an executable kernel). Each snapshot is named `<op>_raw_pt<MAJ><MIN>.py`
(e.g., `rms_norm_raw_pt210.py`) and tied to the PyTorch version that
produced it.

When PyTorch changes its Inductor codegen output, generate new snapshots
for the new version rather than overwriting existing ones. This gives
test coverage across Inductor output formats.

## Files

- `torch_export_python/_testing.py` — `SnapshotSpec` dataclass
- `<op>.py` — op definition, args factory, and `snapshot_specs()` generator (auto-discovered)
- `<spec_name>_raw_pt<MAJ><MIN>.py` — raw Inductor output (machine-generated)
- `<spec_name>_raw_pt<MAJ><MIN>.expected` — expected transform output + execution hashes
- `tests/generate_snapshots.py` — regenerates snapshot `.py` files for the current PyTorch

## Dynamism variants

A single op can have multiple snapshot specs with different dynamism modes
or parameter variations. Dynamic variants use `Dim` to mark certain dimensions
as symbolic (e.g., batch and sequence length), while `_static` variants use
fully concrete shapes with no symbolic dimensions. All variants are defined in
the same `<op>.py` file and yielded by its `snapshot_specs()` generator.

For example, `xsa_fwd.py` defines:

- `xsa_fwd_d64` — dynamic `B` and `T` dimensions, head_dim=64
- `xsa_fwd_d128` — dynamic `B` and `T` dimensions, head_dim=128
- `xsa_fwd_static` — all dimensions are concrete integers

This produces snapshot files like `xsa_fwd_d64_raw_pt210.py` and
`xsa_fwd_static_raw_pt210.py`. Testing both modes ensures the postprocess
transforms handle Inductor output with and without symbolic shape variables.

## Workflow

```bash
# Regenerate snapshots for current PyTorch version
python tests/generate_snapshots.py

# Update .expected files (needs GPU for execution hashes)
EXPECTTEST_ACCEPT=1 pytest tests/snapshots/

# Run snapshot tests
pytest tests/snapshots/
```

## Snapshots

| Suffix | PyTorch version | Notes |
|--------|----------------|-------|
| pt210  | 2.10.0a0+git366b450 (nightly, April 2026) | Initial snapshots |
