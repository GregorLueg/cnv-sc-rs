//! Joint gene and SNP sequence of a pseudobulk (SPEC 12.2, 12.3) and the
//! global position axis it lives on (D10).
//!
//! The [`PositionAxis`] holds every annotated gene (at its start) and every
//! SNP of the table, merged in genomic order, once for all bulks. A bulk's
//! joint sequence is a strictly increasing subset of it, so a segment's
//! `[lo, hi)` on the axis means the same stretch of genome in every bulk.
//! Without SNPs the axis is the gene order and its indices are the global
//! gene indices of tier 0.

use rayon::prelude::*;

use crate::errors::CnvErrors;
use crate::genome::GenomeOrder;
use crate::hmm::JointHmmInput;
use crate::model::allele::switch_prob_cm;
use crate::segments::{BulkGenes, Genome, check_lens, genome_runs};
use crate::utils::traits::{CnvFloat, wide};

///////////
// Types //
///////////

/// Het SNPs, phased, in genomic order (SPEC 12.1).
#[derive(Clone, Copy, Debug)]
pub struct SnpTable<'a> {
    /// Chromosome per SNP, contiguous runs in ascending id order
    pub chrom: &'a [u32],
    /// Position per SNP, non-decreasing within a chromosome
    pub pos: &'a [u64],
    /// Genetic map position in cM; non-finite drops the SNP (N/R/utils.R:219)
    pub cm: &'a [f64],
    /// Whether the alt allele is on haplotype 1 (`GT == '1|0'`)
    pub alt_on_hap1: &'a [bool],
    /// Global gene index of the gene the SNP sits in (D12), on the same
    /// chromosome
    pub gene: &'a [Option<u32>],
}

impl SnpTable<'_> {
    /// Number of SNPs.
    ///
    /// ### Returns
    ///
    /// The count.
    pub fn len(&self) -> usize {
        self.chrom.len()
    }

    /// Whether the table is empty.
    ///
    /// ### Returns
    ///
    /// `true` without SNPs.
    pub fn is_empty(&self) -> bool {
        self.chrom.is_empty()
    }

    /// Check lengths and genomic order.
    ///
    /// ### Returns
    ///
    /// `Ok(())` or an input error.
    pub(crate) fn check(&self) -> Result<(), CnvErrors> {
        check_lens(
            self.len(),
            &[
                ("snp pos", self.pos.len()),
                ("snp cm", self.cm.len()),
                ("snp alt_on_hap1", self.alt_on_hap1.len()),
                ("snp gene", self.gene.len()),
            ],
        )?;
        let sorted = (1..self.len())
            .all(|i| (self.chrom[i - 1], self.pos[i - 1]) <= (self.chrom[i], self.pos[i]));
        if !sorted {
            return Err(CnvErrors::NotGenomicOrder {
                what: "SNPs are not sorted by chromosome and position",
            });
        }
        Ok(())
    }
}

/// The global position axis: all genes and SNPs merged in genomic order
/// (D10, SPEC 12.3).
///
/// Order is `(chrom, pos)`; at the same base pair SNPs come before genes,
/// SNPs in table order and genes in global gene order. That is the order of
/// numbat's `arrange(CHROM, POS)` after `full_join` (SNP rows first, gene
/// rows appended); genes at the same start follow numbat's GTF order there.
#[derive(Clone, Debug)]
pub struct PositionAxis {
    /// Chromosome per position
    pub chrom: Vec<u32>,
    /// Base pair per position: gene start or SNP position
    pub pos: Vec<u64>,
    /// Global gene index of a gene position, `None` for a SNP position
    pub gene: Vec<Option<u32>>,
    /// Axis index of each global gene
    pub of_gene: Vec<u32>,
    /// Axis index of each SNP of the table
    pub of_snp: Vec<u32>,
}

impl PositionAxis {
    /// Merge the genes and SNPs.
    ///
    /// ### Params
    ///
    /// * `genome` - Gene annotation in genomic order, chromosome ids
    ///   ascending
    /// * `snps` - SNP table
    ///
    /// ### Returns
    ///
    /// The axis, or an input error. With no SNPs, axis index `i` is gene `i`.
    pub fn new(genome: &Genome, snps: &SnpTable) -> Result<Self, CnvErrors> {
        let runs = genome_runs(genome)?;
        if runs.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err(CnvErrors::NotGenomicOrder {
                what: "gene chromosome ids are not ascending",
            });
        }
        snps.check()?;
        let n_genes = genome.chrom.len();
        let n = n_genes + snps.len();
        if n > u32::MAX as usize {
            return Err(CnvErrors::InvalidParameter {
                name: "n_positions",
                value: n.to_string(),
                expected: "at most u32::MAX genes and SNPs",
            });
        }
        // (chrom, pos, kind, index): kind 0 = SNP, 1 = gene
        let mut keys: Vec<(u32, u64, u8, u32)> = Vec::with_capacity(n);
        keys.extend((0..snps.len()).map(|s| (snps.chrom[s], snps.pos[s], 0, s as u32)));
        keys.extend((0..n_genes).map(|g| (genome.chrom[g], genome.pos[g], 1, g as u32)));
        keys.sort_unstable();
        let mut axis = Self {
            chrom: Vec::with_capacity(n),
            pos: Vec::with_capacity(n),
            gene: Vec::with_capacity(n),
            of_gene: vec![0; n_genes],
            of_snp: vec![0; snps.len()],
        };
        for (i, &(c, p, kind, k)) in keys.iter().enumerate() {
            axis.chrom.push(c);
            axis.pos.push(p);
            if kind == 0 {
                axis.of_snp[k as usize] = i as u32;
                axis.gene.push(None);
            } else {
                axis.of_gene[k as usize] = i as u32;
                axis.gene.push(Some(k));
            }
        }
        Ok(axis)
    }

    /// The axis as a [`Genome`] for the consensus (SPEC 6.5).
    ///
    /// ### Returns
    ///
    /// A view on the axis.
    pub fn genome(&self) -> Genome<'_> {
        Genome {
            chrom: &self.chrom,
            pos: &self.pos,
        }
    }
}

/// Parameters of the allele pseudobulk (SPEC 12.2, 12.11).
#[derive(Clone, Copy, Debug)]
pub struct JointParams {
    /// Phase switch rate per cM
    pub nu: f64,
    /// SNPs with a lower pseudobulk depth are dropped
    pub min_depth: u32,
}

impl JointParams {
    /// Create parameters.
    ///
    /// ### Params
    ///
    /// * `nu` - Phase switch rate, `>= 0`
    /// * `min_depth` - Minimum pseudobulk depth of a SNP
    ///
    /// ### Returns
    ///
    /// The parameter struct.
    pub fn new(nu: f64, min_depth: u32) -> Self {
        Self { nu, min_depth }
    }
}

impl Default for JointParams {
    /// numbat defaults, N/R/main.R:71-72.
    fn default() -> Self {
        Self {
            nu: 1.0,
            min_depth: 0,
        }
    }
}

/// One pseudobulk's joint sequence (SPEC 12.3), rows in axis order.
///
/// A row has an expression observation where `y` is `Some` and an allele
/// observation where `dp > 0` (then `snp` is `Some`).
#[derive(Clone, Debug)]
pub struct JointBulk<T: CnvFloat> {
    /// Axis index per row, strictly increasing
    pub axis: Vec<u32>,
    /// Chromosome per row, contiguous runs
    pub chrom: Vec<u32>,
    /// Base pair per row: SNP position or gene start
    pub pos: Vec<u64>,
    /// Expressed gene of the row (numbat's non-`NA` `gene`)
    pub gene: Vec<Option<u32>>,
    /// SNP table index of the row
    pub snp: Vec<Option<u32>>,
    /// Gene count, on the gene's first row only
    pub y: Vec<Option<u32>>,
    /// `lambda_bar` of the row's gene, 0 without a gene
    pub lambda: Vec<T>,
    /// Phased allele count `pAD`, 0 without a SNP
    pub pad: Vec<u32>,
    /// Allele depth `DP`, 0 without a SNP
    pub dp: Vec<u32>,
    /// Phase switch probability into the row; 0 on gene-only rows
    pub p_s: Vec<f64>,
    /// Library size over all annotated genes
    pub d: f64,
}

impl<T: CnvFloat> JointBulk<T> {
    /// Number of rows.
    ///
    /// ### Returns
    ///
    /// The count.
    pub fn len(&self) -> usize {
        self.axis.len()
    }

    /// Whether the sequence is empty.
    ///
    /// ### Returns
    ///
    /// `true` without rows.
    pub fn is_empty(&self) -> bool {
        self.axis.is_empty()
    }

    /// Check lengths and axis order.
    ///
    /// ### Returns
    ///
    /// `Ok(())` or an input error.
    pub fn check(&self) -> Result<(), CnvErrors> {
        check_lens(
            self.len(),
            &[
                ("chrom", self.chrom.len()),
                ("pos", self.pos.len()),
                ("gene", self.gene.len()),
                ("snp", self.snp.len()),
                ("y", self.y.len()),
                ("lambda", self.lambda.len()),
                ("pad", self.pad.len()),
                ("dp", self.dp.len()),
                ("p_s", self.p_s.len()),
            ],
        )?;
        if self.axis.windows(2).any(|w| w[0] >= w[1]) {
            return Err(CnvErrors::NotGenomicOrder {
                what: "axis indices are not strictly increasing",
            });
        }
        if self.pad.iter().zip(&self.dp).any(|(k, n)| k > n) {
            return Err(CnvErrors::InvalidCounts {
                what: "pAD exceeds DP",
            });
        }
        Ok(())
    }

    /// The sequence as the joint HMM sees it (SPEC 12.6).
    ///
    /// ### Params
    ///
    /// * `mu` - Baseline `mu`
    /// * `sigma` - Baseline `sigma`
    ///
    /// ### Returns
    ///
    /// A view on the bulk.
    pub fn hmm_input(&self, mu: f64, sigma: f64) -> JointHmmInput<'_, T> {
        JointHmmInput {
            chrom: &self.chrom,
            y: &self.y,
            lambda: &self.lambda,
            pad: &self.pad,
            dp: &self.dp,
            p_s: &self.p_s,
            d: self.d,
            mu,
            sigma,
        }
    }

    /// `lnFC = ln((Y / d) / lambda)` of a row, numbat's `lnFC` with
    /// infinities as `NA` (N/R/utils.R:296-303).
    ///
    /// ### Params
    ///
    /// * `i` - Row
    ///
    /// ### Returns
    ///
    /// The log fold change, `None` without a count or for `Y = 0`.
    pub fn ln_fc(&self, i: usize) -> Option<f64> {
        let y = self.y[i]?;
        let v = ((f64::from(y) / self.d) / wide(self.lambda[i])).ln();
        v.is_finite().then_some(v)
    }

    /// Expression rows with their counts and `lambda`, for the baseline fit
    /// (SPEC 6.1).
    ///
    /// ### Returns
    ///
    /// `(rows, y, lambda)` over rows with a count.
    pub fn expression(&self) -> (Vec<usize>, Vec<u32>, Vec<T>) {
        let rows: Vec<usize> = (0..self.len()).filter(|&i| self.y[i].is_some()).collect();
        let y = rows.iter().map(|&i| self.y[i].expect("filtered")).collect();
        let l = rows.iter().map(|&i| self.lambda[i]).collect();
        (rows, y, l)
    }
}

///////////
// Build //
///////////

/// Build one bulk's joint sequence (SPEC 12.2 steps 2-5, 12.3;
/// `get_allele_bulk`, `combine_bulk`, `get_bulk`, N/R/utils.R:216-401).
///
/// 1. SNPs with `DP > 0`, `DP >= min_depth` and finite `cm`; chromosomes
///    left with <= 1 SNP lose them. `p_s` from the cM gaps between the
///    remaining SNPs.
/// 2. SNPs in a gene of `dropped` go, after `p_s`: numbat's
///    `filter(lambda_ref != 0 | is.na(gene))` (N/R/utils.R:386) drops the
///    rows of genes that passed `filter_genes` (2.2) but not the `|logFC|`
///    filter (7.2 step 6), because their `lambda_ref` is `NA` after the join.
/// 3. A SNP keeps its gene if the gene is expressed (in `bulk`), else it
///    has none. Expressed genes without a SNP row enter at their start with
///    `p_s = 0`. The count sits on the first row of each gene.
///
/// numbat also drops rows inside MHC by position (N/R/utils.R:280); here the
/// exclusion intervals of SPEC 1 and 12.1 have done that upstream.
///
/// ### Params
///
/// * `axis` - Global position axis
/// * `snps` - SNP table the axis was built from
/// * `ad` - Pseudobulk alt count per SNP
/// * `dp` - Pseudobulk depth per SNP
/// * `bulk` - The bulk's expressed genes (7.2), all `lambda > 0`
/// * `dropped` - Global indices of genes that passed `filter_genes` (2.2)
///   but not the `|logFC|` filter (7.2 step 6)
/// * `params` - `nu` and `min_depth`
///
/// ### Returns
///
/// The joint sequence, or an input error.
pub fn build_joint<T: CnvFloat>(
    axis: &PositionAxis,
    snps: &SnpTable,
    ad: &[u32],
    dp: &[u32],
    bulk: &BulkGenes<T>,
    dropped: &[u32],
    params: &JointParams,
) -> Result<JointBulk<T>, CnvErrors> {
    snps.check()?;
    check_lens(
        snps.len(),
        &[
            ("ad", ad.len()),
            ("dp", dp.len()),
            ("axis SNPs", axis.of_snp.len()),
        ],
    )?;
    check_lens(
        bulk.gene.len(),
        &[("y", bulk.y.len()), ("lambda", bulk.lambda.len())],
    )?;
    if ad.iter().zip(dp).any(|(a, d)| a > d) {
        return Err(CnvErrors::InvalidCounts {
            what: "AD exceeds DP",
        });
    }
    let n_genes = axis.of_gene.len();
    let mut all_genes = bulk
        .gene
        .iter()
        .chain(dropped)
        .chain(snps.gene.iter().flatten());
    if let Some(&g) = all_genes.find(|&&g| g as usize >= n_genes) {
        return Err(CnvErrors::InvalidParameter {
            name: "gene",
            value: g.to_string(),
            expected: "a global gene index on the axis",
        });
    }
    if !(params.nu >= 0.0 && params.nu.is_finite()) {
        return Err(CnvErrors::InvalidParameter {
            name: "nu",
            value: params.nu.to_string(),
            expected: "finite and >= 0",
        });
    }
    // bulk row of each expressed gene; dropped genes
    let mut expressed: Vec<Option<u32>> = vec![None; n_genes];
    for (k, &g) in bulk.gene.iter().enumerate() {
        expressed[g as usize] = Some(k as u32);
    }
    let mut is_dropped = vec![false; n_genes];
    for &g in dropped {
        is_dropped[g as usize] = true;
    }

    // step 1: allele pseudobulk, then p_s per chromosome
    let kept: Vec<usize> = (0..snps.len())
        .filter(|&s| dp[s] > 0 && dp[s] >= params.min_depth && snps.cm[s].is_finite())
        .collect();
    let mut p_s = vec![0.0; snps.len()];
    let mut snp_rows: Vec<usize> = Vec::with_capacity(kept.len());
    let mut lo = 0;
    while lo < kept.len() {
        let c = snps.chrom[kept[lo]];
        let hi = lo + kept[lo..].partition_point(|&s| snps.chrom[s] == c);
        if hi - lo > 1 {
            for k in lo + 1..hi {
                let (a, b) = (kept[k - 1], kept[k]);
                p_s[b] = switch_prob_cm(Some(snps.cm[b] - snps.cm[a]), params.nu);
            }
            snp_rows.extend_from_slice(&kept[lo..hi]);
        }
        lo = hi;
    }

    // steps 2-3: rows as (axis index, snp)
    let mut has_snp = vec![false; n_genes];
    let mut rows: Vec<(u32, Option<u32>)> = Vec::with_capacity(snp_rows.len() + bulk.gene.len());
    for s in snp_rows {
        if let Some(g) = snps.gene[s] {
            if is_dropped[g as usize] {
                continue;
            }
            has_snp[g as usize] = true;
        }
        rows.push((axis.of_snp[s], Some(s as u32)));
    }
    for &g in bulk.gene {
        if !has_snp[g as usize] {
            rows.push((axis.of_gene[g as usize], None));
        }
    }
    rows.sort_unstable();

    let n = rows.len();
    let mut out = JointBulk {
        axis: Vec::with_capacity(n),
        chrom: Vec::with_capacity(n),
        pos: Vec::with_capacity(n),
        gene: Vec::with_capacity(n),
        snp: Vec::with_capacity(n),
        y: Vec::with_capacity(n),
        lambda: Vec::with_capacity(n),
        pad: Vec::with_capacity(n),
        dp: Vec::with_capacity(n),
        p_s: Vec::with_capacity(n),
        d: bulk.d,
    };
    let mut counted = vec![false; n_genes];
    for (a, snp) in rows {
        let ai = a as usize;
        let gene = match snp {
            Some(s) => snps.gene[s as usize].filter(|&g| expressed[g as usize].is_some()),
            None => axis.gene[ai],
        };
        let k = gene.and_then(|g| expressed[g as usize]).map(|k| k as usize);
        let first = gene.is_some_and(|g| !std::mem::replace(&mut counted[g as usize], true));
        out.axis.push(a);
        out.chrom.push(axis.chrom[ai]);
        out.pos.push(axis.pos[ai]);
        out.gene.push(gene);
        out.snp.push(snp);
        out.y.push(k.filter(|_| first).map(|k| bulk.y[k]));
        out.lambda.push(k.map_or(T::zero(), |k| bulk.lambda[k]));
        match snp {
            Some(s) => {
                let s = s as usize;
                out.pad.push(if snps.alt_on_hap1[s] {
                    ad[s]
                } else {
                    dp[s] - ad[s]
                });
                out.dp.push(dp[s]);
                out.p_s.push(p_s[s]);
            }
            None => {
                out.pad.push(0);
                out.dp.push(0);
                out.p_s.push(0.0);
            }
        }
    }
    Ok(out)
}

/////////////////
// SNP mapping //
/////////////////

/// Gene of each SNP by point overlap (SPEC 12.1 step 3, D12): the first
/// gene in genomic order with `start <= pos <= end` on the SNP's
/// chromosome.
///
/// Per chromosome, a prefix maximum of the gene ends turns the search into
/// two binary searches: among the genes starting at or before `pos`, the
/// first whose prefix maximum reaches `pos` is the first that covers it.
///
/// ### Params
///
/// * `order` - Genomic order of all annotated genes
/// * `chrom` - Chromosome per SNP
/// * `pos` - Position per SNP, same length
///
/// ### Returns
///
/// Global gene index per SNP, `None` without overlap.
pub fn snp_genes(order: &GenomeOrder, chrom: &[u32], pos: &[u64]) -> Vec<Option<u32>> {
    let mut max_end = Vec::with_capacity(order.n_genes());
    for &(_, lo, hi) in &order.chrom_ranges {
        let mut m = 0u64;
        for g in lo..hi {
            m = m.max(order.end[g]);
            max_end.push(m);
        }
    }
    chrom
        .par_iter()
        .zip(pos.par_iter())
        .map(|(&c, &p)| {
            let r = order.chrom_ranges.iter().find(|r| r.0 == c)?;
            let (lo, hi) = (r.1, r.2);
            let n_start = order.start[lo..hi].partition_point(|&s| s <= p);
            let q = max_end[lo..lo + n_start].partition_point(|&e| e < p);
            (q < n_start).then_some((lo + q) as u32)
        })
        .collect()
}

/// SNPs inside an exclusion interval (SPEC 12.1 step 2): `lo < pos < hi` on
/// the interval's chromosome, numbat's open MHC test on `POS`
/// (N/R/utils.R:280).
///
/// ### Params
///
/// * `exclude` - `(chrom, lo, hi)` intervals in bp
/// * `chrom` - Chromosome per SNP
/// * `pos` - Position per SNP, same length
///
/// ### Returns
///
/// Per SNP, `true` if excluded.
pub fn snp_excluded(exclude: &[(u32, u64, u64)], chrom: &[u32], pos: &[u64]) -> Vec<bool> {
    chrom
        .iter()
        .zip(pos)
        .map(|(&c, &p)| {
            exclude
                .iter()
                .any(|&(ec, lo, hi)| ec == c && p > lo && p < hi)
        })
        .collect()
}

/// Drop the rows of excluded SNPs from a joint sequence, after `p_s` was
/// computed over them (SPEC 12.1 step 2): numbat filters MHC rows after
/// the join (N/R/utils.R:280), so the next SNP keeps the switch
/// probability from its excluded neighbour.
///
/// A SNP inside an exclusion interval only maps to genes that overlap the
/// interval, which never pass `filter_genes` (SPEC 2.2), so no dropped row
/// carries a gene count.
///
/// ### Params
///
/// * `bulk` - The joint sequence, changed in place
/// * `excluded` - Per SNP of the table, whether it is excluded
pub fn drop_excluded_snps<T: CnvFloat>(bulk: &mut JointBulk<T>, excluded: &[bool]) {
    let keep: Vec<bool> = bulk
        .snp
        .iter()
        .map(|s| s.is_none_or(|s| !excluded[s as usize]))
        .collect();
    if keep.iter().all(|&k| k) {
        return;
    }
    debug_assert!(
        keep.iter().zip(&bulk.y).all(|(&k, y)| k || y.is_none()),
        "an excluded SNP row carries a gene count"
    );
    /// Keep the flagged entries of one column.
    ///
    /// ### Params
    ///
    /// * `v` - The column
    /// * `keep` - Per entry, whether it stays
    fn retain<V: Copy>(v: &mut Vec<V>, keep: &[bool]) {
        let mut i = 0;
        v.retain(|_| {
            i += 1;
            keep[i - 1]
        });
    }
    retain(&mut bulk.axis, &keep);
    retain(&mut bulk.chrom, &keep);
    retain(&mut bulk.pos, &keep);
    retain(&mut bulk.gene, &keep);
    retain(&mut bulk.snp, &keep);
    retain(&mut bulk.y, &keep);
    retain(&mut bulk.lambda, &keep);
    retain(&mut bulk.pad, &keep);
    retain(&mut bulk.dp, &keep);
    retain(&mut bulk.p_s, &keep);
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/reference/fixtures");

    /// Rows of a TSV fixture, header dropped.
    fn read_tsv(name: &str) -> Vec<Vec<String>> {
        let s = std::fs::read_to_string(format!("{FIXTURES}/{name}"))
            .unwrap_or_else(|e| panic!("{name}: {e}; run reference/allele_segments.R"));
        s.lines()
            .skip(1)
            .map(|l| l.split('\t').map(|c| c.trim().to_string()).collect())
            .collect()
    }

    /// Parse an optional integer, `NA` as `None`.
    fn opt(s: &str) -> Option<u32> {
        (s != "NA").then(|| s.parse().unwrap())
    }

    /// The chr5 gene universe and SNP table of the fixtures.
    struct Universe {
        chrom: Vec<u32>,
        start: Vec<u64>,
        s_chrom: Vec<u32>,
        s_pos: Vec<u64>,
        s_cm: Vec<f64>,
        s_hap1: Vec<bool>,
        s_gene: Vec<Option<u32>>,
    }

    impl Universe {
        fn load() -> Self {
            let g = read_tsv("aseg_genes.tsv");
            let s = read_tsv("aseg_snps.tsv");
            Self {
                chrom: vec![5; g.len()],
                start: g.iter().map(|r| r[1].parse().unwrap()).collect(),
                s_chrom: vec![5; s.len()],
                s_pos: s.iter().map(|r| r[1].parse().unwrap()).collect(),
                s_cm: s.iter().map(|r| r[2].parse().unwrap()).collect(),
                s_hap1: s.iter().map(|r| r[3] == "TRUE").collect(),
                s_gene: s.iter().map(|r| opt(&r[4])).collect(),
            }
        }

        fn genome(&self) -> Genome<'_> {
            Genome {
                chrom: &self.chrom,
                pos: &self.start,
            }
        }

        fn snps(&self) -> SnpTable<'_> {
            SnpTable {
                chrom: &self.s_chrom,
                pos: &self.s_pos,
                cm: &self.s_cm,
                alt_on_hap1: &self.s_hap1,
                gene: &self.s_gene,
            }
        }
    }

    #[test]
    fn test_build_joint_vs_numbat_get_bulk() {
        let u = Universe::load();
        let axis = PositionAxis::new(&u.genome(), &u.snps()).unwrap();
        for k in 1..=2 {
            let meta = &read_tsv(&format!("aseg_meta_{k}.tsv"))[0];
            let d: f64 = meta[0].parse().unwrap();
            let params = JointParams::new(meta[1].parse().unwrap(), meta[2].parse().unwrap());
            let exp = read_tsv(&format!("aseg_exp_{k}.tsv"));
            let (mut gene, mut y, mut lambda, mut dropped) = (vec![], vec![], vec![], vec![]);
            for r in &exp {
                let g: u32 = r[0].parse().unwrap();
                if r[3] == "TRUE" {
                    gene.push(g);
                    y.push(r[1].parse::<u32>().unwrap());
                    lambda.push(r[2].parse::<f64>().unwrap());
                } else {
                    dropped.push(g);
                }
            }
            let (mut ad, mut dp) = (vec![0u32; u.s_pos.len()], vec![0u32; u.s_pos.len()]);
            for r in read_tsv(&format!("aseg_sums_{k}.tsv")) {
                let s: usize = r[0].parse().unwrap();
                ad[s] = r[1].parse().unwrap();
                dp[s] = r[2].parse().unwrap();
            }
            let bulk = BulkGenes {
                gene: &gene,
                y: &y,
                lambda: &lambda,
                d,
            };
            let j = build_joint(&axis, &u.snps(), &ad, &dp, &bulk, &dropped, &params).unwrap();
            j.check().unwrap();
            let want = read_tsv(&format!("aseg_joint_{k}.tsv"));
            assert_eq!(j.len(), want.len(), "case {k}");
            let mut max_ps = 0.0f64;
            for (i, r) in want.iter().enumerate() {
                assert_eq!(j.snp[i], opt(&r[0]), "case {k} row {i}");
                assert_eq!(j.gene[i], opt(&r[1]), "case {k} row {i}");
                assert_eq!(j.pos[i], r[2].parse::<u64>().unwrap(), "case {k} row {i}");
                assert_eq!(j.y[i], opt(&r[3]), "case {k} row {i}");
                assert_eq!(j.pad[i], opt(&r[4]).unwrap_or(0), "case {k} row {i}");
                assert_eq!(j.dp[i], opt(&r[5]).unwrap_or(0), "case {k} row {i}");
                let p: f64 = r[6].parse().unwrap();
                max_ps = max_ps.max((j.p_s[i] - p).abs() / p.max(1e-300));
                match (j.ln_fc(i), r[7].as_str()) {
                    (None, "NA") => {}
                    (Some(v), w) => {
                        let w: f64 = w.parse().unwrap();
                        assert!((v - w).abs() <= 1e-12 * w.abs().max(1.0), "row {i}");
                    }
                    (None, w) => panic!("case {k} row {i}: lnFC None vs {w}"),
                }
            }
            // numbat's 1 - exp(-2 nu d) cancels for tiny d, ours uses expm1
            assert!(max_ps < 1e-6, "case {k}: p_s rel diff {max_ps:e}");
        }
    }

    #[test]
    fn test_axis_without_snps_is_gene_order() {
        let chrom = [1u32, 1, 1, 2, 2];
        let pos = [10u64, 10, 30, 5, 9];
        let genome = Genome {
            chrom: &chrom,
            pos: &pos,
        };
        let empty = SnpTable {
            chrom: &[],
            pos: &[],
            cm: &[],
            alt_on_hap1: &[],
            gene: &[],
        };
        let axis = PositionAxis::new(&genome, &empty).unwrap();
        assert_eq!(axis.of_gene, vec![0, 1, 2, 3, 4]);
        assert_eq!(axis.chrom, chrom);
        assert_eq!(axis.pos, pos);

        // a SNP at a gene start sorts before the gene
        let snps = SnpTable {
            chrom: &[1, 2],
            pos: &[10, 7],
            cm: &[0.0, 0.0],
            alt_on_hap1: &[true, false],
            gene: &[Some(0), None],
        };
        let axis = PositionAxis::new(&genome, &snps).unwrap();
        assert_eq!(axis.of_snp, vec![0, 5]);
        assert_eq!(axis.of_gene, vec![1, 2, 3, 4, 6]);
        assert_eq!(axis.genome().pos, &[10, 10, 10, 30, 5, 7, 9]);
    }

    #[test]
    fn test_build_joint_rules() {
        // genes 0..2 on chr 1, gene 3 on chr 2; SNPs: two in gene 0, one in
        // dropped gene 1, one intergenic, one alone on chr 2
        let chrom = [1u32, 1, 1, 2];
        let pos = [100u64, 200, 300, 50];
        let genome = Genome {
            chrom: &chrom,
            pos: &pos,
        };
        let s_chrom = [1u32, 1, 1, 1, 2];
        let s_pos = [120u64, 150, 210, 250, 60];
        let s_gene = [Some(0), Some(0), Some(1), None, Some(3)];
        let cm: Vec<f64> = s_pos.iter().map(|&p| p as f64 * 1e-3).collect();
        let hap1 = [true, true, true, false, true];
        let snps = SnpTable {
            chrom: &s_chrom,
            pos: &s_pos,
            cm: &cm,
            alt_on_hap1: &hap1,
            gene: &s_gene,
        };
        let axis = PositionAxis::new(&genome, &snps).unwrap();
        let ad = [1u32, 2, 3, 4, 5];
        let dp = [4u32, 4, 6, 8, 10];
        let bulk = BulkGenes {
            gene: &[0u32, 2, 3],
            y: &[7u32, 8, 9],
            lambda: &[0.1f64, 0.2, 0.3],
            d: 100.0,
        };
        let j = build_joint(&axis, &snps, &ad, &dp, &bulk, &[1], &JointParams::default()).unwrap();
        // chr 1: SNPs at 120, 150 (gene 0), 250 (intergenic); gene 2 at 300.
        // The SNP in dropped gene 1 is gone; chr 2 has one SNP, so gene 3
        // alone
        assert_eq!(j.pos, vec![120, 150, 250, 300, 50]);
        assert_eq!(j.gene, vec![Some(0), Some(0), None, Some(2), Some(3)]);
        assert_eq!(j.y, vec![Some(7), None, None, Some(8), Some(9)]);
        assert_eq!(j.dp, vec![4, 4, 8, 0, 0]);
        // alt_on_hap1 false flips the count
        assert_eq!(j.pad, vec![1, 2, 4, 0, 0]);
        // p_s after the dropped SNP still spans its gap: 210 -> 250
        assert_eq!(j.p_s[2], switch_prob_cm(Some(cm[3] - cm[2]), 1.0));
        assert_eq!((j.p_s[0], j.p_s[3]), (0.0, 0.0));
        assert_eq!(j.axis, vec![1, 2, 5, 6, 7]);
    }

    #[test]
    fn test_snp_genes_first_overlap_in_genomic_order() {
        // chr 1: g0 [100, 150], g1 [120, 400], g2 [130, 140]; chr 2: g3 [100, 200]
        let order =
            GenomeOrder::new(&[2, 1, 1, 1], &[100, 100, 120, 130], &[200, 150, 400, 140]).unwrap();
        let chrom = [1, 1, 1, 1, 1, 2, 3];
        let pos = [99, 100, 135, 200, 401, 200, 150];
        // genomic order: g0 = 0, g1 = 1, g2 = 2, chr 2 gene = 3
        assert_eq!(
            snp_genes(&order, &chrom, &pos),
            vec![None, Some(0), Some(0), Some(1), None, Some(3), None]
        );
    }

    #[test]
    fn test_snp_excluded_open_interval() {
        let ex = [(6, 100, 200)];
        assert_eq!(
            snp_excluded(&ex, &[6, 6, 6, 6, 5], &[100, 101, 199, 200, 150]),
            vec![false, true, true, false, false]
        );
    }

    #[test]
    fn test_drop_excluded_snps_keeps_p_s_of_the_rest() {
        let u = Universe::load();
        let (genome, snps) = (u.genome(), u.snps());
        let axis = PositionAxis::new(&genome, &snps).unwrap();
        let n = snps.len();
        let (ad, dp) = (vec![3u32; n], vec![10u32; n]);
        let bulk = BulkGenes::<f64> {
            gene: &[],
            y: &[],
            lambda: &[],
            d: 1.0,
        };
        let jp = JointParams::default();
        let full = build_joint(&axis, &snps, &ad, &dp, &bulk, &[], &jp).unwrap();
        let mut excluded = vec![false; n];
        let s = full.snp[1].unwrap() as usize;
        excluded[s] = true;
        let mut cut = full.clone();
        drop_excluded_snps(&mut cut, &excluded);
        assert_eq!(cut.len(), full.len() - 1);
        assert!(cut.snp.iter().all(|&x| x != Some(s as u32)));
        // the row after the dropped SNP keeps its switch probability
        assert_eq!(cut.p_s[1], full.p_s[2]);
        cut.check().unwrap();
    }
}
