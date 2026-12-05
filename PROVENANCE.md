# Provenance

What was read and under which licence. This is the basis for the MIT licence
on this crate.

## Sources used

| source | licence | used for |
|---|---|---|
| numbat @ `b444f3c` (1.5.2), Teng Gao et al. | MIT, [LICENSES/numbat.md](LICENSES/numbat.md) | tier 0 pipeline, smoothing, reference handling, retest, consensus, per-cell posteriors |
| hahmmr v1.0.0 (`kharchenkolab/hahmmr` @ `02103dd`), hahmmr authors | MIT, [LICENSES/hahmmr.md](LICENSES/hahmmr.md) | Poisson-lognormal density and fit, 15-state joint HMM, 5- and 2-state allele HMMs, Viterbi, forward-backward |
| Gao et al., *Haplotype-aware analysis of somatic copy number variations from single-cell transcriptomes*, Nature Biotechnology 41, 417-426 (2023) | paper | model background |

Both packages are MIT, so this crate ports them directly. [docs/SPEC.md](docs/SPEC.md)
cites file and line for each piece. Deviations are listed in SPEC section 11.

## Formulae marked as taken from GPL packages

A few helpers inside the MIT code say in a comment that they come from a
GPL package: hahmmr's beta-binomial (`src/bbinom.cpp`, from extraDistr),
hahmmr's `logSumExp` (`src/hmm.cpp`, from seqHMM) and numbat's `log1mexp`
(`R/utils.R`, from VGAM). Each is a textbook formula. We write them from the
maths (SPEC 12.4 for the beta-binomial), not from those files, and never
open the GPL packages.

## GPL software run by the oracle

The R oracle in `reference/` runs numbat's MIT functions, and some of them
call igraph (GPL-2+), e.g. `igraph::maximal.cliques` in
`find_common_diploid`. igraph is run to produce fixture numbers and is never
read or ported; our clique search is written from Bron and Kerbosch.

## scistreer: off limits

scistreer is **GPL-3**. A port would be a derivative work and could not be
MIT.

No session on this repository opens, installs, reads or greps scistreer's
source or its installed R package. That covers direct access, a sibling
worktree and a subagent. numbat imports scistreer, so the R oracle in
`reference/` does not install numbat. It `source()`s the specific MIT R files
it needs from the numbat checkout instead.

Tier 2 (clone phylogeny) will be written from papers only. scistreer
implements ScisTree: Wu, *Accurate and efficient cell lineage tree inference
from noisy single cell data: the maximum likelihood perfect phylogeny
approach*, Bioinformatics 36(3):742-750 (2020), doi:10.1093/bioinformatics/btz676.
Which method tier 2 follows is still open. One session transcribes the
maths into a spec, and a different session implements from that spec, as in
bonsai-rs.

Pretraining caveat: scistreer is public, so it may be in a model's training
data. The answer is the same as for a human who once saw the code. The
implementation is written from the spec, and this file records how.
