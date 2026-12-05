# Handover: tier 1 (alleles) and tier 2 spec

Written 2026-12-05. Plan: [plan_tier1.md](plan_tier1.md).

## State

Branch `worktree-structured-greeting-mist`, on top of main `4b424ba`
(0.2.0 released, tagged `v0.2.0`). Fast-forwards:
`git merge --ff-only worktree-structured-greeting-mist`. 107 tests green,
clippy clean. `python/` compiles (`cargo check`), extension not rebuilt or
tested.

Done:

| step | commit | what |
|---|---|---|
| M0 | `3dab5f5` | SPEC 12 (alleles), plan, `reference/allele.R` fixtures |
| D | `031f046` | `model/bbinom.rs`, `model/allele.rs`, Brent in `utils/optim.rs` |
| E1 | `d922d86` | joint 15-state HMM with `p_s`, 5-state allele HMM (`hmm/`) |
| E2 | `35a6e82` | `joint.rs`, `diploid.rs`, `allele_segments.rs`, `statrs` dep |
| F | `96bb57e` | `allele_posterior.rs`, `AlleleCsr`/`AlleleBlocks` in `genome.rs` |
| M2 | `1b1c3e3` | `run_cnv(.., alleles: Option<AlleleInput>, ..)`, iteration D13 |
| | `0e852d2` | group retest on consensus with `use_loh = FALSE`, as numbat (changes tier 0 in some cases) |
| T2 | `05cd98b`, `320335a` | `docs/SPEC_TREE.md`, all owner decisions in its section 9 |

Every kernel matches the R oracle (hahmmr/numbat); tolerances are in the
tests. With no alleles, tier 0 output was byte-identical before
`0e852d2`. That commit makes the group retest use `use_loh = FALSE`, which
moves tier 0 results only when the first consensus has under 1.5e8 bp
neutral and LOH segments. Unmeasured on GSE148673.

Simulation (4 chr x 750 genes, 600 cells): planted copy-neutral LOH and a
deletion both called; tumour/normal accuracy 1.000; tier 0 misses the LOH.

Deviations added this phase: D12 to D16 in SPEC 11.

## Open, in order

1. **M3 real data.** Pick a dataset with BAMs or a finished cellsnp-lite
   plus Eagle2 output; compare against numbat stages (sourced, never
   installed).
2. **M4 timing.** Small allele case first:
   `CNV_ALLELES=1 cargo bench --bench pipeline` at 2000 x 4000. Announce to
   other sessions before timing (CLAUDE.md rules). Allele numerics are
   unmeasured.
3. **T2 implementation.** Clean-room: a fresh session implements from
   `docs/SPEC_TREE.md` only, never reading scistreer or other GPL tree code.
   Literature survey in `dev/tree_methods.md` (working report, uncommitted
   in this worktree).
4. **Out of date:** README, CHANGELOG (tier 1 API, `run_cnv` signature,
   `use_loh` change), `src/lib.rs` crate doc, Python bindings (no allele
   inputs), CLAUDE.md oracle recipe.
5. **bixverse-rs side** (later): cellsnp mtx/VCF to a v5 SNP store (DP layer
   0, AD layer 1), het calling, Eagle2 GT and cM in a new tail section, an
   `AlleleStoreBlocks` adapter next to `StoreBlocks`. Ask which cnv-sc-rs
   copy to depend on.

## Environment gotchas

- `~/repos/others/hahmmr` is gone. Re-clone
  `kharchenkolab/hahmmr` @ `02103dd` there; this session used a scratchpad
  copy. `reference/.rlib` exists only in this worktree (gitignored);
  rebuild it with the CLAUDE.md recipe elsewhere.
- The CRAN poilog is newer than the one behind `pln_grid.tsv`;
  regenerating `reference/pln.R` changes only the `ln_poilog` column. Don't
  commit that.
- Workstream subagent worktrees (`worktree-agent-*`) are merged and can be
  removed.
