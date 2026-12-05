//! Errors in `cnv-sc-rs`.
//!
//! One enum for the whole crate, grouped by subsystem. Add new variants to the
//! matching section rather than the bottom. Anything a caller could plausibly
//! hit returns `Err`; panics are reserved for broken invariants.

use thiserror::Error;

/// All error variants that can occur across `cnv-sc-rs` operations.
#[derive(Debug, Error)]
pub enum CnvErrors {
    // -- input validation --
    /// Two inputs that must agree in length or shape do not.
    #[error("Shape mismatch for {what}: expected {expected}, got {got}.")]
    ShapeMismatch {
        /// Which input or dimension disagrees
        what: &'static str,
        /// Expected length or size
        expected: usize,
        /// Supplied length or size
        got: usize,
    },

    /// An input with no cells, genes or segments where at least one is needed.
    #[error("Empty input: {what}.")]
    EmptyInput {
        /// What was empty
        what: &'static str,
    },

    /// A parameter outside its valid range.
    #[error("Invalid parameter `{name}` = {value}; expected {expected}.")]
    InvalidParameter {
        /// Parameter name
        name: &'static str,
        /// Supplied value, formatted
        value: String,
        /// Description of the valid range
        expected: &'static str,
    },

    // -- genome --
    /// A CSR count matrix that is not well formed.
    #[error("Invalid count matrix: {what}.")]
    InvalidCounts {
        /// What is wrong
        what: &'static str,
    },

    /// A [`CellBlocks`](crate::genome::CellBlocks) source failed to read a
    /// block, e.g. an on-disk store. Carries the source's own message.
    #[error("Reading counts failed: {0}")]
    CountSource(String),

    /// A gene whose end lies before its start.
    #[error("Gene {gene} has end {end} before start {start}.")]
    InvalidGeneInterval {
        /// Caller index of the gene
        gene: usize,
        /// Start in bp
        start: u64,
        /// End in bp
        end: u64,
    },

    // -- reference --
    /// A reference profile or reference cell set that cannot be used.
    #[error("Invalid reference: {what}.")]
    InvalidReference {
        /// What is wrong
        what: &'static str,
    },

    // -- emission models --
    /// An optimiser hit its iteration cap without meeting its tolerance.
    #[error("{what} did not converge within {iterations} iterations.")]
    NonConvergence {
        /// What was being optimised
        what: &'static str,
        /// Iterations spent
        iterations: usize,
    },
    // -- hmm and segments --
    /// Genes, segments or chromosomes are not in genomic order.
    #[error("Input not in genomic order: {what}.")]
    NotGenomicOrder {
        /// What is out of order
        what: &'static str,
    },

    // -- clustering --
    /// The kNN-Ward linkage in `bonsai-rs` failed.
    #[error("Linkage failed: {0}")]
    Linkage(#[from] bonsai_rs::errors::BonsaiErrors),

    // -- posteriors --
    /// A pseudobulk count exceeds `u32`, the count type of the emissions.
    #[error("Pseudobulk count {count} of gene {gene} exceeds u32.")]
    CountOverflow {
        /// Genomic index of the gene
        gene: usize,
        /// The summed count
        count: u64,
    },

    /// A pseudobulk allele count exceeds `u32`, the count type of the
    /// allele emissions.
    #[error("Pseudobulk allele count {count} of SNP {snp} exceeds u32.")]
    AlleleCountOverflow {
        /// Index of the SNP in the table
        snp: usize,
        /// The summed count
        count: u64,
    },
}
