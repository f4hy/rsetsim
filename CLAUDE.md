# CLAUDE.md

## Overview

`rsetsim` provides exact set similarity search (`SearchIndex.query`) and the
all-pairs similarity join (`all_pairs`) in Rust, exposed via PyO3/maturin.
The Python API mirrors `SetSimilaritySearch` (ekzhu).

- `src/core.rs`: PyO3-free (rayon for parallelism). It builds a frequency
  ordering (`frequency_ranks`), sets stored in (size, id) order in CSR
  (`Ranked`), and a CSR inverted index over prefixes (`Postings`).
  `Similarity` holds every per-measure bound:
  - `required(a, b)`: overlap needed for a pair
  - `probe_alpha` / `index_alpha`: prefix lengths for `SearchIndex`
  - `ap_index_alpha` / `ap_min_size`: all-pairs, where the partner is never
    larger than the probe
  - `size_bounds`: size filter

  All bounds round toward weaker filtering (`EPS`). They may only cost
  speed, never recall. Has Rust brute-force equivalence tests.
- `src/lib.rs`: maps hashable Python tokens to `u32` ids through a `PyDict`
  and releases the GIL (`py.detach`) for the Rust work.

## Commands

```sh
cargo test --no-default-features
cargo fmt --check && cargo clippy --no-default-features --all-targets -- -D warnings
pip install -e '.[dev]' && maturin develop --release && pytest
ruff check . && ruff format --check .
python benchmarks/bench.py   # slow: the pure-Python reference takes ~10 min at 100k
```

## Invariants

- Results are exact. Every filter must be a provable bound (prefix,
  size, positional), and every candidate is verified with `overlap()`. When
  adding a filter or a measure, extend the brute-force tests in both
  `core.rs` and `tests/test_rsetsim.py` (Hypothesis).
- Pairs/queries with zero overlap are never reported (matches the reference).
- `containment_min` means `|A∩B| / max(|A|,|B|)` (= min of both
  containments), matching SetSimilaritySearch.
- Query tokens unknown to the index count toward the query size but are
  ordered after all known tokens.
- Keep `version` in sync between `Cargo.toml` and `pyproject.toml`.
  `abi3-py311` must match `requires-python`.

## Releasing

`release.yml`: `workflow_dispatch` publishes to TestPyPI, and a `v*` tag
publishes to PyPI, both via Trusted Publishing (OIDC). A trusted publisher
must be configured first on pypi.org/test.pypi.org (owner `f4hy`, repo
`rsetsim`, workflow `release.yml`, environment `pypi`/`testpypi`).
