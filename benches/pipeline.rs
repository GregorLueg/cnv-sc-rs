//! End-to-end `run_cnv` on simulated counts: stage split, wall-clock and peak
//! heap. Size from `CNV_CELLS` and `CNV_GENES` (default 10k x 10k). With
//! `CNV_DUMP=<dir>` the counts, genes and truth are also written there as
//! plain text, so other tools can run on the identical matrix. With
//! `CNV_COPY=1` every block is copied into fresh buffers, as a store would.
//! With `CNV_ALLELES=1` phased SNP counts are simulated too and the run
//! takes the allele path (SPEC 12).
//!
//! Simulation: 20 equal chromosomes, log-normal gene means, PLN noise
//! (sigma 0.3), depth uniform in [2000, 6000). A third of the cells are
//! normal, a third carry a gain on chr2, a third carry that gain plus a loss
//! on chr5. Alleles: one het SNP inside each gene, read in a cell with
//! probability [`SNP_COVERAGE`], beta-binomial around the haplotype ratio
//! of the cell's copy numbers, given phase with random switches.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use cnv_sc_rs::cnv::{AlleleInput, CnvParams, run_cnv};
use cnv_sc_rs::errors::CnvErrors;
use cnv_sc_rs::genome::{AlleleCsr, CellBlocks, CsrCounts};
use cnv_sc_rs::posterior::effective_state;
use cnv_sc_rs::prelude::Verbosity;
use cnv_sc_rs::reference::Reference;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Beta, Binomial, Distribution, LogNormal, Normal, Poisson};
use rayon::prelude::*;

/// Heap allocator that tracks live and peak bytes.
struct Counting;

/// Live heap bytes.
static LIVE: AtomicUsize = AtomicUsize::new(0);
/// Peak of `LIVE` since the last reset.
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        let now = LIVE.fetch_add(l.size(), Ordering::Relaxed) + l.size();
        PEAK.fetch_max(now, Ordering::Relaxed);
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
    }
}

#[global_allocator]
static ALLOC: Counting = Counting;

/// A source that copies each block into fresh buffers, as a store would.
struct Copying<'a>(CsrCounts<'a>);

impl CellBlocks for Copying<'_> {
    fn n_cells(&self) -> usize {
        self.0.n_cells()
    }

    fn n_genes(&self) -> usize {
        self.0.n_genes
    }

    fn with_block<R>(
        &self,
        lo: usize,
        hi: usize,
        f: impl FnOnce(&CsrCounts<'_>) -> Result<R, CnvErrors>,
    ) -> Result<R, CnvErrors> {
        let (a, b) = (self.0.indptr[lo] as usize, self.0.indptr[hi] as usize);
        let indptr: Vec<u32> = self.0.indptr[lo..=hi]
            .iter()
            .map(|&p| p - a as u32)
            .collect();
        let (idx, val) = (self.0.indices[a..b].to_vec(), self.0.data[a..b].to_vec());
        f(&CsrCounts::new(&indptr, &idx, &val, self.0.n_genes)?)
    }
}

/// Chromosomes, equal size.
const N_CHROM: usize = 20;

/// Probability that a cell has reads on a given SNP.
const SNP_COVERAGE: f64 = 0.05;

/// Beta-binomial dispersion of the simulated allele counts.
const SIM_GAMMA: f64 = 20.0;

/// Probability of a phase switch error between neighbouring SNPs.
const SIM_SWITCH: f64 = 0.01;

/// Simulated phased SNPs and their counts.
struct SimAlleles {
    /// Chromosome per SNP
    chrom: Vec<u32>,
    /// Position per SNP
    pos: Vec<u64>,
    /// cM per SNP
    cm: Vec<f64>,
    /// Given phase per SNP
    alt_on_hap1: Vec<bool>,
    /// CSR row offsets
    indptr: Vec<u32>,
    /// SNP per nonzero
    indices: Vec<u32>,
    /// Alt count per nonzero
    ad: Vec<u32>,
    /// Depth per nonzero
    dp: Vec<u32>,
}

/// Simulate one het SNP inside each gene and its counts per cell.
///
/// ### Params
///
/// * `chrom` - Chromosome per gene
/// * `start` - Start per gene
/// * `truth` - Clone per cell
/// * `ratio` - Haplotype A share of the copies, per clone and gene
///
/// ### Returns
///
/// The SNPs and counts.
fn simulate_alleles(
    chrom: &[u32],
    start: &[u64],
    truth: &[u8],
    ratio: impl Fn(u8, usize) -> f64 + Sync,
) -> SimAlleles {
    let mut rng = StdRng::seed_from_u64(23);
    let n = chrom.len();
    let pos: Vec<u64> = start.iter().map(|s| s + 2_000).collect();
    let cm: Vec<f64> = pos.iter().map(|&p| p as f64 / 1e6).collect();
    // alt allele on haplotype A, and the given phase with switch errors
    let alt_a: Vec<bool> = (0..n).map(|_| rng.random_bool(0.5)).collect();
    let mut flip = false;
    let alt_on_hap1: Vec<bool> = (0..n)
        .map(|j| {
            if j > 0 && (chrom[j] != chrom[j - 1] || rng.random_bool(SIM_SWITCH)) {
                flip = !flip;
            }
            alt_a[j] ^ flip
        })
        .collect();
    let rows: Vec<Vec<(u32, u32, u32)>> = truth
        .par_iter()
        .enumerate()
        .map(|(cell, &clone)| {
            let mut rng = StdRng::seed_from_u64(500_000 + cell as u64);
            let depth = Poisson::new(1.0).unwrap();
            (0..n)
                .filter_map(|j| {
                    if !rng.random_bool(SNP_COVERAGE) {
                        return None;
                    }
                    let dp = 1 + depth.sample(&mut rng) as u32;
                    let a = ratio(clone, j).clamp(0.01, 0.99);
                    let p_alt = if alt_a[j] { a } else { 1.0 - a };
                    let p = Beta::new(SIM_GAMMA * p_alt, SIM_GAMMA * (1.0 - p_alt))
                        .unwrap()
                        .sample(&mut rng);
                    let ad = Binomial::new(dp as u64, p).unwrap().sample(&mut rng) as u32;
                    Some((j as u32, ad, dp))
                })
                .collect()
        })
        .collect();
    let mut sim = SimAlleles {
        chrom: chrom.to_vec(),
        pos,
        cm,
        alt_on_hap1,
        indptr: vec![0],
        indices: Vec::new(),
        ad: Vec::new(),
        dp: Vec::new(),
    };
    for r in &rows {
        for &(j, a, d) in r {
            sim.indices.push(j);
            sim.ad.push(a);
            sim.dp.push(d);
        }
        sim.indptr.push(sim.indices.len() as u32);
    }
    sim
}

/// Read a size from the environment.
///
/// ### Params
///
/// * `key` - Variable name
/// * `default` - Value when unset
///
/// ### Returns
///
/// The parsed size.
fn env_size(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .map(|v| v.parse().expect("size"))
        .unwrap_or(default)
}

fn main() {
    let c = env_size("CNV_CELLS", 10_000);
    let g = env_size("CNV_GENES", 10_000);
    let per = g / N_CHROM;
    let g = per * N_CHROM;

    let t = Instant::now();
    let mut rng = StdRng::seed_from_u64(11);
    let ln = LogNormal::new(0.0, 1.5).unwrap();
    let mut lambda: Vec<f64> = (0..g).map(|_| ln.sample(&mut rng)).collect();
    let tot: f64 = lambda.iter().sum();
    lambda.iter_mut().for_each(|l| *l /= tot);
    let chrom: Vec<u32> = (0..g).map(|i| 1 + (i / per) as u32).collect();
    let start: Vec<u64> = (0..g).map(|i| 1_000 + 10_000 * (i % per) as u64).collect();
    let end: Vec<u64> = start.iter().map(|s| s + 5_000).collect();
    let truth: Vec<u8> = (0..c).map(|_| rng.random_range(0..3u8)).collect();
    let phi = |clone: u8, i: usize| {
        let (ch, j) = (i / per, i % per);
        if clone >= 1 && ch == 1 && j < per * 2 / 5 {
            1.5
        } else if clone == 2 && ch == 4 && (per / 4..per * 3 / 4).contains(&j) {
            0.5
        } else {
            1.0
        }
    };
    let rows: Vec<Vec<(u32, u32)>> = truth
        .par_iter()
        .enumerate()
        .map(|(cell, &clone)| {
            let mut rng = StdRng::seed_from_u64(1_000 + cell as u64);
            let noise = Normal::<f64>::new(0.0, 0.3).unwrap();
            let d = rng.random_range(2_000.0..6_000.0);
            (0..g)
                .filter_map(|i| {
                    let rate = d * lambda[i] * phi(clone, i) * noise.sample(&mut rng).exp();
                    let y = Poisson::new(rate.max(1e-12)).unwrap().sample(&mut rng) as u32;
                    (y > 0).then_some((i as u32, y))
                })
                .collect()
        })
        .collect();
    let (mut indptr, mut indices, mut data) = (vec![0u32], Vec::new(), Vec::new());
    for r in &rows {
        indices.extend(r.iter().map(|x| x.0));
        data.extend(r.iter().map(|x| x.1));
        indptr.push(indices.len() as u32);
    }
    drop(rows);
    println!(
        "simulated {c} cells x {g} genes, nnz {} ({:.1}%), in {:.1}s",
        data.len(),
        100.0 * data.len() as f64 / (c * g) as f64,
        t.elapsed().as_secs_f64()
    );

    if let Ok(dir) = std::env::var("CNV_DUMP") {
        std::fs::create_dir_all(&dir).unwrap();
        let mut f =
            std::io::BufWriter::new(std::fs::File::create(format!("{dir}/counts.mtx")).unwrap());
        writeln!(f, "%%MatrixMarket matrix coordinate integer general").unwrap();
        writeln!(f, "{c} {g} {}", data.len()).unwrap();
        for cell in 0..c {
            for k in indptr[cell] as usize..indptr[cell + 1] as usize {
                writeln!(f, "{} {} {}", cell + 1, indices[k] + 1, data[k]).unwrap();
            }
        }
        let mut f =
            std::io::BufWriter::new(std::fs::File::create(format!("{dir}/genes.tsv")).unwrap());
        writeln!(f, "gene\tchromosome\tstart\tend\tlambda").unwrap();
        for i in 0..g {
            writeln!(
                f,
                "g{i}\tchr{}\t{}\t{}\t{:e}",
                chrom[i], start[i], end[i], lambda[i]
            )
            .unwrap();
        }
        let mut f =
            std::io::BufWriter::new(std::fs::File::create(format!("{dir}/cells.tsv")).unwrap());
        writeln!(f, "cell\tclone").unwrap();
        for (i, t) in truth.iter().enumerate() {
            writeln!(f, "c{i}\t{t}").unwrap();
        }
        println!("dumped to {dir}");
    }

    let sim = std::env::var("CNV_ALLELES")
        .is_ok_and(|v| v == "1")
        .then(|| {
            let ratio = |clone: u8, i: usize| match phi(clone, i) {
                1.5 => 2.0 / 3.0,
                0.5 => 1.0,
                _ => 0.5,
            };
            let t = Instant::now();
            let s = simulate_alleles(&chrom, &start, &truth, ratio);
            println!(
                "simulated {} SNPs, nnz {}, in {:.1}s",
                s.chrom.len(),
                s.dp.len(),
                t.elapsed().as_secs_f64()
            );
            s
        });
    let allele_csr = sim
        .as_ref()
        .map(|s| AlleleCsr::new(&s.indptr, &s.indices, &s.ad, &s.dp, s.chrom.len()).unwrap());
    let alleles = sim
        .as_ref()
        .zip(allele_csr.as_ref())
        .map(|(s, a)| AlleleInput {
            chrom: &s.chrom,
            pos: &s.pos,
            cm: &s.cm,
            alt_on_hap1: &s.alt_on_hap1,
            counts: a,
        });

    let counts = CsrCounts::new(&indptr, &indices, &data, g).unwrap();
    let lambda32: Vec<f32> = lambda.iter().map(|&l| l as f32).collect();
    let reference = Reference::Profiles {
        lambda: &lambda32,
        n_ref: 1,
    };
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let t = Instant::now();
    let copy = std::env::var("CNV_COPY").is_ok_and(|v| v == "1");
    let params = Some(CnvParams::default());
    let res = if copy {
        let src = Copying(counts);
        run_cnv::<f32, AlleleCsr>(
            &src,
            &chrom,
            &start,
            &end,
            &reference,
            alleles,
            params,
            Verbosity::Normal,
        )
    } else {
        run_cnv::<f32, AlleleCsr>(
            &counts,
            &chrom,
            &start,
            &end,
            &reference,
            alleles,
            params,
            Verbosity::Normal,
        )
    }
    .unwrap();
    println!(
        "source: {}",
        if copy { "copied blocks" } else { "in memory" }
    );
    let wall = t.elapsed().as_secs_f64();
    let peak = PEAK.load(Ordering::Relaxed) - base;
    println!(
        "total {wall:.2}s on {} threads, peak heap above input {:.1} MB, input {:.1} MB",
        rayon::current_num_threads(),
        peak as f64 / 1e6,
        (indices.len() * 8 + indptr.len() * 4) as f64 / 1e6
    );
    if let Ok(dir) = std::env::var("CNV_DUMP") {
        // genes are simulated in genomic order, so genomic index == gene index
        let mut f =
            std::io::BufWriter::new(std::fs::File::create(format!("{dir}/segments.tsv")).unwrap());
        writeln!(f, "chrom\tlo\thi\tstate").unwrap();
        for s in &res.consensus {
            let st = format!("{:?}", effective_state(s)).to_lowercase();
            writeln!(f, "{}\t{}\t{}\t{st}", s.chrom, s.lo, s.hi).unwrap();
        }
        let mut f =
            std::io::BufWriter::new(std::fs::File::create(format!("{dir}/kept.tsv")).unwrap());
        writeln!(f, "gene").unwrap();
        for k in &res.bins.kept {
            writeln!(f, "{k}").unwrap();
        }
    }
    let p_tumour: Option<Vec<f32>> = match (res.clones.as_ref(), res.clones_joint.as_ref()) {
        (Some(cl), _) => Some(cl.p_tumour.clone()),
        (None, Some(cl)) => Some(cl.p_cnv.clone()),
        (None, None) => None,
    };
    match p_tumour {
        Some(p) => {
            let ok = res
                .cells
                .iter()
                .enumerate()
                .filter(|&(row, &cell)| (p[row] > 0.5) == (truth[cell as usize] > 0))
                .count();
            println!(
                "segments {}, tumour/normal accuracy {:.3}",
                res.consensus.len(),
                ok as f64 / res.cells.len() as f64
            );
        }
        None => println!("no CNV called"),
    }
}
