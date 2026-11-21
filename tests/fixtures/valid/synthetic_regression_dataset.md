# Synthetic regression dataset

Scenarios do not use a static data file. They call the deterministic generator defined in
`specs/data/contracts/synthetic-dataset.md` (`tests/fixtures/generators/synthetic.py`),
which produces the reference configuration's columns, a known ground-truth target, and optional
defects (missing values, sentinels, duplicates, leaks, drift) on demand.
