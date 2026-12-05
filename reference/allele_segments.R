# Fixtures for SPEC 12.3, 12.5, 12.8 and the tier 1 consensus: the joint
# sequence (`get_bulk` / `combine_bulk`), the common diploid search
# (`find_common_diploid`), the full retest with alleles (`retest_cnv`),
# `classify_alleles`, the consensus winner by LLR_x + LLR_y
# (`get_segs_consensus`) and the retest on consensus (`retest_bulks`).
#
# Inputs are numbat's bundled `count_mat_example`, `df_allele_example`,
# `ref_hca`, `gtf_hg38` and `bulk_example` (all chr5), plus synthetic
# multi-bulk inputs for the common diploid search. numbat is not installed
# (it imports scistreer); its MIT R files are source()d.
#
# Run from the repo root:
#   R_LIBS=<oracle lib> Rscript reference/allele_segments.R

suppressPackageStartupMessages({
  library(hahmmr)
  library(dplyr)
  library(Matrix)
  library(data.table)
  library(glue)
  library(logger)
  library(stringr)
  library(gtools)
  library(parallel)
})
source("~/repos/others/numbat/R/utils.R")
source("~/repos/others/numbat/R/main.R")
source("~/repos/others/numbat/R/hmm.R")
source("~/repos/others/numbat/R/diagnostics.R")
log_message <- function(...) invisible(NULL)
log_threshold(ERROR)

out_dir <- "reference/fixtures"
fmt <- function(v) ifelse(is.na(v), "NA", formatC(v, digits = 17, format = "g"))
int <- function(v) ifelse(is.na(v), "NA", as.character(v))
wtsv <- function(df, name) {
  write.table(df, file.path(out_dir, name), sep = "\t", quote = FALSE,
              row.names = FALSE, na = "NA")
}
d <- "~/repos/others/numbat/data/"
for (f in c("bulk_example", "df_allele_example", "count_mat_example", "ref_hca", "gtf_hg38")) {
  load(paste0(d, f, ".rda"))
}

## ---- joint sequence (SPEC 12.2, 12.3) ----

# Gene universe: the GTF's chr5 genes in GTF order (sorted by start; four
# start ties are not in end order, so the test keeps this order).
genes <- gtf_hg38 %>% filter(CHROM == 5) %>% mutate(idx = seq_len(n()) - 1L)
wtsv(data.frame(idx = genes$idx, start = genes$gene_start), "aseg_genes.tsv")

# Het SNPs with a genetic position: numbat's own gene mapping, as an index.
snps <- df_allele_example %>%
  filter(GT %in% c("1|0", "0|1"), !is.na(cM)) %>%
  distinct(snp_id, POS, cM, GT, gene) %>%
  arrange(POS) %>%
  mutate(idx = seq_len(n()) - 1L, gidx = genes$idx[match(gene, genes$gene)])
wtsv(data.frame(idx = snps$idx, pos = snps$POS, cm = fmt(snps$cM),
                alt_on_hap1 = snps$GT == "1|0", gene = int(snps$gidx)), "aseg_snps.tsv")

cells <- colnames(count_mat_example)
joint_case <- function(k, subset, nu, min_depth) {
  b <- get_bulk(count_mat_example, ref_hca, df_allele_example, gtf_hg38,
                subset = subset, nu = nu, min_depth = min_depth, verbose = FALSE)
  # the expression side as get_bulk builds it, before the |logFC| filter
  cm <- count_mat_example[, subset, drop = FALSE]
  fit <- fit_ref_sse(rowSums(cm), ref_hca, gtf_hg38)
  eb <- get_exp_bulk(cm, fit$lambdas_bar, gtf_hg38)
  kept <- eb %>% filter((logFC < 5 & logFC > -5) | Y_obs == 0)
  dropped <- setdiff(as.character(eb$gene), as.character(kept$gene))
  wtsv(data.frame(
    gene = genes$idx[match(as.character(eb$gene), genes$gene)],
    y = eb$Y_obs, lambda = fmt(eb$lambda_ref),
    kept = !(as.character(eb$gene) %in% dropped)
  ), glue("aseg_exp_{k}.tsv"))
  sums <- df_allele_example %>%
    filter(cell %in% subset) %>%
    group_by(snp_id) %>%
    summarise(AD = sum(AD), DP = sum(DP), .groups = "drop") %>%
    inner_join(snps %>% select(snp_id, idx), by = "snp_id") %>%
    arrange(idx)
  wtsv(data.frame(snp = sums$idx, ad = sums$AD, dp = sums$DP), glue("aseg_sums_{k}.tsv"))
  wtsv(data.frame(d = eb$d_obs[1], nu = nu, min_depth = min_depth), glue("aseg_meta_{k}.tsv"))
  wtsv(data.frame(
    snp = int(snps$idx[match(b$snp_id, snps$snp_id)]),
    gene = int(genes$idx[match(as.character(b$gene), genes$gene)]),
    pos = b$POS, y = int(b$Y_obs), pad = int(b$pAD), dp = int(b$DP), p_s = fmt(b$p_s),
    lnfc = fmt(b$lnFC)
  ), glue("aseg_joint_{k}.tsv"))
  b
}
b1 <- joint_case(1, cells[1:80], 1, 0)
b2 <- joint_case(2, cells[81:173], 0.5, 3)

## ---- retest with alleles and classify_alleles (SPEC 12.8) ----

# bulk_example as numbat's analyze_bulk leaves it: Viterbi `state`, smoothed
# `cnv_state`, `seg`, baseline mu/sig. Case "orig" is as shipped (5a neu,
# 5b del_1). Case "mod" relabels: 5a amp_1, 5b split into 5b (del_1) and a
# tail 5c (loh_1) with <= 10 SNPs, which takes the theta_sigma = 0 path.
be <- bulk_example %>% arrange(CHROM, snp_index)
mod <- be
snp_rows <- which(!is.na(mod$pAD))
tail_from <- snp_rows[length(snp_rows) - 7]
mod$seg <- as.character(mod$seg)
mod$cnv_state[mod$seg == "5a"] <- "amp_1"
mod$seg[seq_len(nrow(mod)) >= tail_from] <- "5c"
mod$cnv_state[mod$seg == "5c"] <- "loh_1"
mod <- mod %>% group_by(seg) %>% mutate(seg_start = min(POS), seg_end = max(POS)) %>% ungroup()

retest_case <- function(bulk, case) {
  segs <- retest_cnv(bulk, gamma = 20, theta_min = 0.08, logphi_min = 0.25)
  bulk <- bulk %>%
    select(-any_of(colnames(segs)[!colnames(segs) %in% c("seg", "CHROM", "seg_start", "seg_end")])) %>%
    left_join(segs, by = c("seg", "CHROM", "seg_start", "seg_end")) %>%
    mutate(cnv_state_post = ifelse(is.na(cnv_state_post), "neu", cnv_state_post),
           cnv_state = ifelse(is.na(cnv_state), "neu", cnv_state))
  cl <- classify_alleles(bulk)
  list(segs = segs %>% mutate(case = case), rows = cl)
}
r_orig <- retest_case(be, "orig")
r_mod <- retest_case(mod, "mod")

wtsv(data.frame(
  pos = be$POS, y = int(be$Y_obs), lambda = fmt(be$lambda_ref), pad = int(be$pAD),
  dp = int(be$DP), p_s = fmt(be$p_s), alt_on_hap1 = ifelse(is.na(be$GT), "NA", be$GT == "1|0"),
  state = be$state, cnv_state = be$cnv_state, seg = as.character(be$seg),
  cnv_state_mod = mod$cnv_state, seg_mod = mod$seg
), "aseg_retest_rows.tsv")
wtsv(data.frame(d = be$d_obs[!is.na(be$d_obs)][1], mu = fmt(be$mu[1]), sig = fmt(be$sig[1])),
     "aseg_retest_meta.tsv")
segs <- bind_rows(r_orig$segs, r_mod$segs)
wtsv(data.frame(
  case = segs$case, seg = segs$seg, cnv_state = segs$cnv_state, n_snps = segs$n_snps,
  theta_hat = fmt(segs$theta_hat), theta_mle = fmt(segs$theta_mle),
  theta_sigma = fmt(segs$theta_sigma), phi_mle = fmt(segs$phi_mle),
  phi_sigma = fmt(segs$phi_sigma), L_y_n = fmt(segs$L_y_n), L_y_d = fmt(segs$L_y_d),
  L_y_a = fmt(segs$L_y_a), logBF = fmt(segs$logBF), p_neu = fmt(segs$p_neu),
  p_loh = fmt(segs$p_loh), p_amp = fmt(segs$p_amp), p_del = fmt(segs$p_del),
  p_bamp = fmt(segs$p_bamp), p_bdel = fmt(segs$p_bdel), LLR_x = fmt(segs$LLR_x),
  LLR_y = fmt(segs$LLR_y), LLR = fmt(segs$LLR), cnv_state_post = segs$cnv_state_post
), "aseg_retest_out.tsv")
cls <- bind_rows(
  r_orig$rows %>% mutate(row = seq_len(n()) - 1L, case = "orig"),
  r_mod$rows %>% mutate(row = seq_len(n()) - 1L, case = "mod")
) %>% filter(!is.na(p_up))
wtsv(data.frame(case = cls$case, row = cls$row, p_up = fmt(cls$p_up),
                major = cls$haplo_post == "major"), "aseg_classify.tsv")

## ---- retest on consensus with alleles (SPEC 6.6, 12.8) ----

# One bulk, consensus from itself; numbat's retest_bulks runs with
# use_loh = FALSE (its default; N/R/main.R:340 does not pass it).
cons <- get_segs_consensus(be, min_LLR = 5, min_overlap = 0.45, retest = FALSE)
rb <- retest_bulks(be, cons, gamma = 20, min_LLR = 5)
rs <- rb %>% distinct(seg, cnv_state_post, theta_mle, theta_sigma, phi_mle, phi_sigma,
                      LLR, LLR_x, LLR_y, p_neu, p_loh, p_amp, p_del, p_bamp, p_bdel, mu, sig)
wtsv(data.frame(
  seg = as.character(rs$seg), cnv_state_post = rs$cnv_state_post, mu = fmt(rs$mu),
  sig = fmt(rs$sig), theta_mle = fmt(rs$theta_mle), theta_sigma = fmt(rs$theta_sigma),
  phi_mle = fmt(rs$phi_mle), phi_sigma = fmt(rs$phi_sigma), LLR = fmt(rs$LLR),
  LLR_x = fmt(rs$LLR_x), LLR_y = fmt(rs$LLR_y), p_neu = fmt(rs$p_neu),
  p_loh = fmt(rs$p_loh), p_amp = fmt(rs$p_amp), p_del = fmt(rs$p_del),
  p_bamp = fmt(rs$p_bamp), p_bdel = fmt(rs$p_bdel)
), "aseg_retest_cons.tsv")
wtsv(data.frame(seg = cons$seg_cons, start = cons$seg_start, end = cons$seg_end,
                cnv_state = cons$cnv_state), "aseg_cons_in.tsv")

## ---- consensus winner by LLR_x + LLR_y (SPEC 6.5 step 2, 12.8 step 7) ----

# Two bulks overlap on chr1: bulk 1 has the higher LLR_x, bulk 2 the higher
# LLR_x + LLR_y. A chr2 component checks the LLR_y = 0 case.
wseg <- data.frame(
  sample = c(1, 2, 1, 2), CHROM = c(1, 1, 2, 2), seg = c("1a", "1b", "2a", "2a"),
  cnv_state = c("del_1", "del_1", "amp_1", "amp_1"), cnv_state_post = c("del", "loh", "amp", "amp"),
  seg_start = c(1000, 1500, 5000, 5200), seg_end = c(9000, 9500, 8000, 8100),
  seg_start_index = c(10, 14, 100, 102), seg_end_index = c(90, 95, 160, 161),
  LLR = c(40, 30, 20, 25), LLR_x = c(30, 10, 12, 15), LLR_y = c(5, 40, 0, 0),
  stringsAsFactors = FALSE
)
# get_segs_consensus reads segment ends off the rows: one row at each end
wrows <- bind_rows(wseg %>% mutate(POS = seg_start), wseg %>% mutate(POS = seg_end))
wc <- get_segs_consensus(wrows, min_LLR = 5, min_overlap = 0.45, retest = FALSE)
wtsv(wseg, "aseg_winner_in.tsv")
wtsv(data.frame(sample = int(wc$sample), chrom = as.integer(as.character(wc$CHROM)),
                start = wc$seg_start, end = wc$seg_end, cnv_state = wc$cnv_state),
     "aseg_winner_out.tsv")

## ---- common diploid (SPEC 12.5) ----

dump_diploid <- function(bulks, res, name) {
  rows <- res$bulks
  wtsv(data.frame(
    sample = rows$sample, chrom = as.integer(as.character(rows$CHROM)), pos = rows$POS,
    state = rows$state, cnv_state = rows$cnv_state, seg = as.character(rows$seg),
    diploid = rows$diploid
  ), glue("aseg_dip_{name}_rows.tsv"))
  if (is.null(res$segs_consensus)) return(invisible(NULL))
  sc <- res$segs_consensus
  wtsv(data.frame(seg = sc$seg, chrom = as.integer(as.character(sc$CHROM)),
                  start = sc$seg_start, end = sc$seg_end, cnv_state = sc$cnv_state),
       glue("aseg_dip_{name}_part.tsv"))
  wtsv(data.frame(
    segs_bal = paste(res$segs_bal, collapse = ","),
    diploid = paste(mixedsort(res$diploid_segs), collapse = ","),
    bamp = res$bamp
  ), glue("aseg_dip_{name}_out.tsv"))
  if (!is.null(res$tests)) {
    wtsv(data.frame(i = res$tests$i, j = res$tests$j, p = fmt(res$tests$p), q = fmt(res$tests$q)),
         glue("aseg_dip_{name}_tests.tsv"))
    wtsv(data.frame(
      clique = seq_along(res$cliques),
      members = sapply(res$cliques, function(c) paste(sort(names(c)), collapse = ","))
    ), glue("aseg_dip_{name}_cliques.tsv"))
    fc <- as.data.frame(res$FC)
    wtsv(data.frame(sample = rownames(fc), sapply(fc, fmt), check.names = FALSE),
         glue("aseg_dip_{name}_fc.tsv"))
  }
}

# Synthetic: three bulks, five chromosomes of interleaved gene and SNP rows.
# chr1, chr2 balanced at lnFC ~ 0; chr3 balanced at a shift `s3`; chr4 has a
# first half imbalanced in bulks 1 and 2; chr5 balanced but with too few
# genes to be a candidate.
synth <- function(seed, s3) {
  set.seed(seed)
  layout <- lapply(1:5, function(ch) {
    n_gene <- if (ch == 5) 30 else 150
    kind <- sample(c(rep("g", n_gene), rep("s", 150)))
    n <- length(kind)
    gene <- ifelse(kind == "g", paste0("g", ch, "_", seq_len(n)), NA)
    # some SNPs sit inside the gene before them
    in_gene <- kind == "s" & c(FALSE, kind[-n] == "g") & runif(n) < 0.3
    gene[in_gene] <- gene[which(in_gene) - 1]
    list(kind = kind, pos = cumsum(sample(2000:60000, n)), gene = gene)
  })
  out <- list()
  for (s in 1:3) {
    for (ch in 1:5) {
      kind <- layout[[ch]]$kind
      n <- length(kind)
      shift <- if (ch == 3) s3 else 0
      lnfc <- ifelse(kind == "g", rnorm(n, shift, 0.25), NA)
      y <- ifelse(kind == "g", rpois(n, 60) + 1, NA)
      lambda <- ifelse(kind == "g", (y / 1e6) / exp(lnfc), NA)
      dp <- ifelse(kind == "s", rpois(n, 12) + 1, NA)
      imbal <- ch == 4 & seq_len(n) <= n / 2 & s %in% c(1, 2)
      phase <- cumsum(runif(n) < 0.05) %% 2
      p_alt <- ifelse(imbal, ifelse(phase == 0, 0.85, 0.15), 0.5)
      pad <- ifelse(kind == "s", rbinom(n, dp, p_alt), NA)
      p_s <- ifelse(kind == "s", 0.01, 0)
      p_s[which(kind == "s")[1]] <- 0
      out[[length(out) + 1]] <- data.frame(
        sample = s, CHROM = ch, POS = layout[[ch]]$pos, gene = layout[[ch]]$gene,
        Y_obs = y, lambda_ref = lambda, d_obs = 1e6, pAD = pad, DP = dp, p_s = p_s,
        stringsAsFactors = FALSE
      )
    }
  }
  bind_rows(out) %>%
    mutate(snp_id = paste(CHROM, POS, sep = "_"),
           lnFC = log((Y_obs / d_obs) / lambda_ref),
           loh = FALSE, CHROM = factor(CHROM, 1:22)) %>%
    group_by(sample, CHROM) %>%
    mutate(snp_index = seq_len(n())) %>%
    ungroup()
}

for (cs in list(list("synth_a", 7, 0.6), list("synth_b", 8, 0.12))) {
  bulks <- synth(cs[[2]], cs[[3]])
  wtsv(data.frame(
    sample = bulks$sample, chrom = as.integer(as.character(bulks$CHROM)), pos = bulks$POS,
    gene = ifelse(is.na(bulks$gene), "NA", bulks$gene), y = int(bulks$Y_obs),
    lambda = fmt(bulks$lambda_ref), pad = int(bulks$pAD), dp = int(bulks$DP), p_s = fmt(bulks$p_s)
  ), glue("aseg_dip_{cs[[1]]}_in.tsv"))
  res <- find_common_diploid(bulks, gamma = 20, theta_min = 0.08, t = 1e-5,
                             fc_min = 2^0.25, alpha = 1e-4, min_genes = 10, debug = TRUE)
  dump_diploid(bulks, res, cs[[1]])
}

# Real: three cell subsets of the example data through get_bulk.
real <- bind_rows(lapply(1:3, function(k) {
  sub <- cells[seq(k, length(cells), by = 3)]
  get_bulk(count_mat_example, ref_hca, df_allele_example, gtf_hg38, subset = sub,
           verbose = FALSE) %>% mutate(sample = k)
}))
wtsv(data.frame(
  sample = real$sample, chrom = as.integer(as.character(real$CHROM)), pos = real$POS,
  gene = ifelse(is.na(real$gene), "NA", as.character(real$gene)), y = int(real$Y_obs),
  lambda = fmt(real$lambda_ref), d = real$d_obs, pad = int(real$pAD), dp = int(real$DP),
  p_s = fmt(real$p_s)
), "aseg_dip_real_in.tsv")
# with <= 1 candidate numbat's debug = TRUE branch fails (no `G`), so only
# the rows are recorded
rows <- find_common_diploid(real, gamma = 20, theta_min = 0.08, t = 1e-5,
                            fc_min = 2^0.25, alpha = 1e-4, min_genes = 10)
dump_diploid(real, list(bulks = rows), "real")
