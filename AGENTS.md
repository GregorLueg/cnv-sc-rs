# Agent instructions

Read by Claude Code (via `CLAUDE.md`), Codex and other agents that honour
`AGENTS.md`. Humans are welcome too. One maintainer, Gregor, works on this
repo, and he often runs several agent sessions on it in parallel, so assume
another session may be changing things.

## Crate

`cnv-sc-rs`: copy number inference from single cell expression. A port of
the expression path of numbat and hahmmr (both MIT). Library only, numerics
only, no I/O. Inputs are plain slices: CSR counts (`u32`), per-gene
chromosome and position, and a reference. No bixverse or store types.

Tier 0 (current) is the inferCNV capability. Tier 1 adds alleles. Tier 2 adds
the clone phylogeny. Plans are in `dev/`.

## Licence rules, binding

**Never open, install, read or grep scistreer** (GPL-3), its source or its
installed R package. Not here, not in a sibling worktree, not through a
subagent. Do not install numbat into any R library, because it pulls in
scistreer. See [PROVENANCE.md](PROVENANCE.md).

numbat and hahmmr are MIT: read and port them freely. Implementation follows
[docs/SPEC.md](docs/SPEC.md). Cite `SPEC x.y` in doc comments. A deviation
from numbat goes into SPEC section 11 first.

## Commands

```bash
cargo build --release
cargo test --release
cargo test --release -- model::pln::tests::test_name --exact --nocapture
cargo bench --bench <name>
```

## R oracle

Isolated R library at `reference/.rlib` (gitignored): hahmmr from
`~/repos/others/hahmmr`, plus `poilog` and `roptim`. Set it up once:

```bash
mkdir -p reference/.rlib && printf 'FLIBS=\n' > reference/.rlib/Makevars
R_LIBS=reference/.rlib Rscript -e 'install.packages(c("roptim","poilog"), lib="reference/.rlib", repos="https://cloud.r-project.org")'
R_MAKEVARS_USER=$PWD/reference/.rlib/Makevars R CMD INSTALL --library=reference/.rlib ~/repos/others/hahmmr
```

The `FLIBS=` override works around missing gfortran libs on this Mac.
Fixture scripts live in `reference/<topic>.R`. Run them with
`R_LIBS=reference/.rlib Rscript reference/<topic>.R`. They write to
`reference/fixtures/` (committed, small, plain TSV). numbat functions are
`source()`d from `~/repos/others/numbat/R/*.R`. **Expected values always come
from running R, never from memory.**

## Numerics

- Storage generic over `CnvFloat` (a `BonsaiFloat`), default `f32`. Every
  reduction and loglikelihood accumulates in `f64`.
- Loglikelihoods are exact (include `lgamma(x+1)`), not up to a constant.
- Determinism: same input, same output, any thread count. Never `.sum()` on a
  `ParallelIterator`; reduce per unit in a fixed order.

## Conventions

- British English. `#![warn(missing_docs)]`; every item gets `### Params` and
  `### Returns`.
- One `thiserror` enum in `src/errors.rs`; add to the matching section.
- Tuning constants are named `const`s whose doc comment gives the source: a
  numbat/hahmmr file:line, or "our choice". Measurements, timings and speed
  comparisons go in `docs/PERFORMANCE.md`, never in code comments.
- `wide` types only in `src/utils/simd.rs`. No SIMD tier without a
  measurement in `docs/PERFORMANCE.md`.
- Benches: plain `main`, `harness = false`. Check the output before reporting
  a timing. Measure a stage's share of the whole before optimising it.

## Python package

`python/` is its own cargo workspace root, so a root `cargo` command never compiles pyo3.

- `python/src/`: the PyO3 crate `cnv-sc-py`, lib `_cnv_sc_rs`.
- `python/cnv_sc_rs/`: the Python package. `infer_cnv`, `CnvParams` and `CnvResult` in `core.py`, `infer_cnv_adata` in `_anndata.py`, input validation in `_validate.py`, `_cnv_sc_rs.pyi` stubs.
- `python/tests/`: pytest suite. `python/docs/` is the mkdocs site.
- Versioned independently of the core crate, on purpose. See the comment at the top of `python/Cargo.toml`. The wheel reports the vendored core version as `__core_version__`. Changelog in `python/CHANGELOG.md`.
- Python 3.10 or newer. Runtime dependencies are numpy, scipy, polars and beartype; `anndata` is an optional extra.

```sh
cd python
uv sync                                    # environment, dev group included
uv run maturin develop --release           # build the extension into the venv
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
```

## Style guides

Read the matching guide before writing or reviewing code:

- Rust: [.claude/skills/rust-style/SKILL.md](.claude/skills/rust-style/SKILL.md)
- Python: [.claude/skills/python-style/SKILL.md](.claude/skills/python-style/SKILL.md)

Heavy work goes to Rust. Python validates inputs, calls into Rust and hands back numpy arrays or polars frames. No numerics in Python.

## How to write code here

### Decision ladder

Before writing anything, walk down this list and stop at the first yes:

1. Does this need to exist? No: skip it (YAGNI).
2. Does the stdlib do it? Use it.
3. Does a native platform feature do it? Use it.
4. Does an installed dependency (or the upstream crates `ann-search-rs` and `bonsai-rs`) do it? Use it.
5. Is it one line? Write one line.
6. Only then: the minimum that works.

### Rules

- KISS. No needless abstraction, no helpers that wrap one call, no being clever for its own sake.
- No Java. No trait or class hierarchies for their own sake, no `*Manager`, `*Factory`, `*Service`, no builder for a struct with three fields. Plain functions and flat data first; a trait earns its place when there are two real implementations.
- Write only the code the task asks for. No speculative options, scaffolding or tests nobody asked for. Doc comments are not optional, see the style guides.
- Validate inputs once, at the boundary. Do not check the same thing in both Python and Rust.
- Comments are rare: gotchas, invariants, non-obvious decisions. Never narrate the code, never leave tombstones for removed code. Delete dead code outright.
- If a docstring and the function body disagree, the body wins: fix the docstring.
- Do not guess APIs or signatures. Read the source, including the upstream crates `ann-search-rs` and `bonsai-rs` in `~/.cargo/registry`, or ask. If a file is truncated or the task is unclear, ask.
- `pub` Rust items and public Python names may be used by other packages (the Python package and others). Ask before removing them.
- Do not touch `README.md`, `CHANGELOG.md` or `NEWS.md` unless asked. If a change alters behaviour, API or performance, say which docs are now out of date.
- Measure before claiming. Nothing is faster, fixed or working until a number or a passing test says so. Do not name a bottleneck before the stages are timed. Reference values from R or Python come from running them, never from memory.
- British English everywhere: `normalise`, `behaviour`, `serialise`.
- No emojis. No em dashes as punctuation.

## Working together

- One branch (or worktree) per task. Never push to `main`, never merge, never publish or bump versions unless asked. Gregor reviews and merges.
- Commit once the change builds and its tests pass. One-line messages, no body: `feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`, `test: ...`, `bench: ...`.
- Before planning, before each commit and before handing back, check `main` for drift (`git log --oneline HEAD..main`) and rebase if it moved. On conflicts, stop and ask.
- Benchmarks only count on a quiet machine. Announce a timing run to the other sessions on the machine, run nothing heavy during someone else's run, and mark numbers from an overlapping run as suspect.
