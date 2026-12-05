# cnv-sc-rs: tier 1 (alleles) plan

## Context

Tier 0 (0.2.0, tagged) ports numbat's expression path. Tier 1 adds phased
het SNP counts, which buys copy-neutral LOH, separates `loh`/`bamp`/`bdel`
from `neu`/`amp`/`del` (drops D5), and gives a tumour/normal call that
leans on allelic imbalance instead of expression alone. Execution step 1
copies this file to `dev/plan_tier1.md`.

What mapping found (numbat @ `b444f3c`, hahmmr v1.0.0 from GitHub, both MIT;
scistreer not opened):
- **Allele path** is numbat R plus hahmmr C++: `get_allele_bulk`,
  `combine_bulk` (genes and SNPs interleaved into one sequence),
  `run_joint_hmm_s15` with allele emissions and `p_s` from cM,
  `run_allele_hmm_s5` + `find_common_diploid`, full `retest_cnv`
  (`approx_theta_post`, `LLR_y`), `classify_alleles` (2-state
  forward-backward), `get_allele_post`, `get_joint_post`, `get_clone_post`
  with the allele term.
- **cellsnp-lite fork** is upstream 1.2.4 C with perf commits only. Output
  contract unchanged: SNP x cell MatrixMarket AD/DP/OTH, `base.vcf` without
  GT, `samples.tsv`. No library API. Apache-2.0.
- **bixverse-rs v5** (on main) has `FeatureKind::Snp`, up to 8 raw layers on
  one sparsity pattern (written for AD/DP), `GenomeIntervals`. No slot for
  phased GT or cM. Library size is the sum of layer 0. The cnv adapter
  (`sc_analysis/cnv.rs`, `StoreBlocks`) is on `release-0.14.0-review`, not
  main.
- **GPL boundary** of the tree stage: scistreer (`score_tree`, `perform_nni`,
  `annotate_tree`, `get_mut_graph`, `mut_to_tree`) plus ape/phangorn
  (`upgma`, `nj`) and parallelDist. Also GPL-flagged formula sources inside
  the MIT code: hahmmr `bbinom.cpp` (extraDistr), `logSumExp` (seqHMM),
  numbat `log1mexp` (VGAM). All are formulae: write from the maths, cite the
  maths, not the file.
- `~/repos/others/hahmmr` is gone and `reference/.rlib` doesn't exist here.
  numbat ships `df_allele_example`, `bulk_example`, `count_mat_example`:
  usable oracle inputs.

Decisions taken:
1. Allele preprocessing (mtx/VCF parsing, het calling, Eagle2 GT join, cM
   lookup) lives in bixverse-rs. The crate stays slices-only.
2. Re-clone hahmmr to `~/repos/others/hahmmr` and rebuild the oracle lib.

Open (yours): clone handling, see "Clones and tier 2" below.

## Crate input contract

```
SnpTable      per SNP: chrom u32, pos u64, cm f64, alt_on_hap1 bool ('1|0')
AlleleCsr<'a> cells x SNPs CSR, u32 indptr/indices, two value arrays ad, dp
              (one sparsity pattern, as v5 layers)
AlleleBlocks  trait mirroring CellBlocks: with_block(lo, hi, f(&AlleleCsr))
              same cell axis as the counts, checked
```

Upstream (bixverse) delivers het SNPs only, OTH filter applied, GT phased.
The crate does: SNP-to-gene point overlap against `GenomeOrder` (first
overlapping gene in genomic order; numbat picks alphabetically, new
deviation), exclusion intervals on SNPs, `min_depth` after aggregation,
drop chromosomes with <= 1 SNP. `run_cnv` takes `Option<AlleleInput>`;
`None` is tier 0, bit-identical output.

## Model additions (SPEC 12 onwards, each with N/ and H/ file:line)

| module | content | numbat/hahmmr source |
|---|---|---|
| `model/bbinom.rs` | exact log beta-binomial (`lchoose + lbeta`), from the formula | H/src/bbinom.cpp:41-99 |
| `model/allele.rs` | `switch_prob_cm` (floor 1e-10), 2-state allele HMM: scaled forward loglik, forward-backward posterior; `approx_theta_post` (1-D bounded on [0.001, 0.499], Laplace sd); `LLR_y` | N/R/utils.R:463-475, 1450-1479, 1652-1659; N/R/hmm.R:14-61; H/src/hmm.cpp:40-148 |
| `hmm/` | position-dependent transitions `A(p_s)` (only phase persistence depends on `p_s`, so no 15x15 per position); joint emission = PLN column (5 `phi`) + bbinom column (5 `theta`), either optional per position; s15 joint Viterbi; s5 allele Viterbi | H/R/hahmmr.R:220-275, 487-521, 555-728 |
| `segments.rs` | joint sequence build (`combine_bulk`), full retest (allele x expression intervals, `LLR` <- `logBF`, `LLR_x + LLR_y` for consensus winner), `classify_alleles` -> per-SNP `haplo_post`, `find_common_diploid` (s5 balanced segments, t-tests, Simes, max cliques) | N/R/utils.R:216-307, 691-877, 1114-1338 |
| `posterior.rs` | per-cell allele posterior (250 bp spacing filter, binomial at p 0.5/0.9/0.66/0.75, no 0.05 floor), joint posterior `l_x + l_y`, clone posterior with `l_clone_y` | N/R/main.R:1451-1613, 1022-1109 |

Notes:
- `gamma` fixed at 20 (numbat never calls `fit_gamma`); `annot_theta_mle`'s
  30 only matters on the fixed-consensus path, which we don't port.
- D7 goes: with a joint step, numbat's unfloored recompute is final again.
  D5 applies only to `None` (tier 0) runs.
- D10 generalises: consensus overlap on a global position index over the
  merged gene+SNP sequence.
- t-distribution CDF for `find_common_diploid`: add `statrs` (MIT) rather
  than write an incomplete beta. Check `p.adjust` method and t-test variant
  against the R source before SPEC.
- Out of scope: `call_clonal_loh` / `detect_clonal_loh` (default off in
  numbat), multiome-specific code (numbat has none beyond bins as genes).

Pipeline passes: allele blocks join pass 3 (group and leaf AD/DP sums per
SNP; `pAD` is linear in AD so per-cell phasing then summing is exact) and
pass 4 (per-cell major/total sums per segment). Groups x SNPs x 2 u32 is
the only new resident state.

## Clones and tier 2 (your question)

Yes, now is when the clean-room scistreer starts making sense, but as a
parallel spec-only track, not inside tier 1:
- Its input is the cells x segments `p_cnv` matrix from the joint
  posterior. Expression-only `p_cnv` is too noisy to be worth a tree;
  tier 1 is what makes the tree's input good. So implementation waits for
  tier 1 M2.
- Method choice comes before the spec. Step T1 is a literature search,
  not a port: a subagent (opus, web search) surveys cell lineage tree
  inference from noisy per-cell mutation/CNV probabilities since ScisTree.
  Candidates to check, not prejudged: ScisTree2, CellPhy, SCITE/infSCITE,
  SiCloneFit, PhISCS, MEDALT, SCICoNE, CONET, sitka, Lazac. Per method: model,
  fit to our input (cells x segments `p_cnv`, a few to ~100 sites, 1e4 to 1e6
  cells), complexity and published scale, accuracy evidence, licence. It
  reads papers, READMEs and licence files only, never GPL source. Output
  `dev/tree_methods.md` (working report, not committed) with a
  recommendation. You pick.
- It also verifies the citation: PROVENANCE names "Gao et al.,
  Bioinformatics 36(3):742 (2020)". I believe that paper is Yufeng Wu's
  ScisTree, with scistreer being Teng Gao's reimplementation. Unverified;
  T1 settles it and PROVENANCE gets fixed.
- T2: one session writes `docs/SPEC_TREE.md` from the chosen method's paper
  (plus NJ/UPGMA from textbooks if needed). It opens no GPL source. A
  different session implements, as bonsai-rs did; bonsai's `LiveTree` and
  NNI moves are reusable if the method is NNI-based.
- numbat's MIT tree glue (`mark_tumor_lineage`, `simplify_history`,
  `get_move_cost`, `contract_nodes`) is portable, but it reads scistreer's
  graph attributes. Port its semantics onto our own tree type, not
  scistreer's data model.

Tier 1 itself: tree-free clone posterior (D8 with the allele term), and
iteration 2 regroups by the clone argmax instead of tree clades
(`max_iter` param, default 2). One extra read pass per iteration. Swap the
regrouping for tree clades when tier 2 lands.

## Milestones

**M0, orchestrator.**
1. Drift check, copy plan to `dev/`.
2. Re-clone hahmmr, build `reference/.rlib` (CLAUDE.md recipe).
3. SPEC sections 12+ from the mapping, deviations into section 11.
4. PROVENANCE: hahmmr source now GitHub v1.0.0; GPL-flagged formula
   sources written from the maths.
5. `reference/allele.R` fixtures from `df_allele_example`/`bulk_example`
   with sourced numbat files (no numbat install). Commit.

T1 (tree literature search) runs in the background during M0; I relay the
recommendation when it lands. T2 waits for your pick.

**M1, sequential workstreams (one subagent at a time, own worktree,
merged before the next).**

| ws | scope | parity target |
|---|---|---|
| D allele numerics | `bbinom.rs`, `allele.rs` | hahmmr `dbbinom`, `likelihood_allele`, `forward_back_allele`; numbat `approx_theta_post`, `calc_allele_LLR`, `switch_prob_cm` |
| E joint HMM + segments | `hmm/` generalisation, joint sequence, s5, common diploid, full retest, `classify_alleles` | hahmmr `run_joint_hmm_s15`, `run_allele_hmm_s5` on `bulk_example`; numbat `retest_cnv`, `find_common_diploid` |
| F posteriors | allele, joint and clone posterior | numbat `get_allele_post`, `get_joint_post`, `get_clone_post` on fixture tables |

**M2, orchestrator.** `AlleleBlocks`, `run_cnv` with `Option<AlleleInput>`,
iteration. Tier 0 fixtures and `benches/pipeline` output unchanged with
`None`.

**M3, correctness.**
1. Simulation with planted copy-neutral LOH, gains, losses and normal cells:
   LOH recovered (tier 0 can't), tumour/normal accuracy vs tier 0.
2. numbat stages (sourced, not installed) on `count_mat_example` +
   `df_allele_example` up to the joint posterior, compared segment by
   segment. Real dataset with BAMs chosen with you.

**M4, performance.** Stage split on the small case, report, then optimise
the dominant stage only. Allele numerics are unmeasured.

**Later, other repos.** bixverse-rs: cellsnp mtx/VCF -> v5 SNP store (DP as
layer 0 so library size means depth, AD layer 1), het calling, Eagle2 GT and
cM into a new tail section, `AlleleStoreBlocks` next to `StoreBlocks`.
Python package: allele inputs. Which cnv-sc-rs copy bixverse uses is asked
then.

## Verification

1. `cargo test --release`, with fixture parity per kernel (tolerances in
   each test).
2. Tier 0 regression: existing fixtures plus pipeline dump identical with
   `alleles = None`.
3. M3 simulation and numbat stage comparison.
4. `cargo bench --bench pipeline` small case first, report before scaling.
