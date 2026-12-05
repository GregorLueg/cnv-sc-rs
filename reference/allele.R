# Fixtures for SPEC 12.2, 12.4, 12.7 and 12.8 steps 2-3 and 7: beta-binomial,
# switch probability, two-state allele HMM, theta posterior and LLR_y.
#
# Inputs are numbat's bundled `bulk_example` (one bulk, chr5, a neutral and
# a del_1 segment). numbat is not installed (it imports scistreer); its R
# files are source()d from the local checkout.
#
# Run from the repo root:
#   R_LIBS=<oracle lib> Rscript reference/allele.R

suppressPackageStartupMessages({
  library(hahmmr)
  library(dplyr)
  library(tibble)
})
source("~/repos/others/numbat/R/utils.R")
source("~/repos/others/numbat/R/hmm.R")

out_dir <- "reference/fixtures"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
fmt <- function(v) formatC(v, digits = 17, format = "g")
wtsv <- function(df, name) {
  write.table(df, file.path(out_dir, name), sep = "\t", quote = FALSE, row.names = FALSE)
}

gamma <- 20

## ---- beta-binomial (SPEC 12.4) ----

grid <- expand.grid(
  n = c(0, 1, 2, 5, 20, 100, 1000),
  frac = c(0, 0.1, 0.5, 0.9, 1),
  a_frac = c(0.5, 0.58, 0.42, 0.9, 0.1, 0.501, 0.999),
  g = c(1, 20, 30)
)
grid$k <- round(grid$n * grid$frac)
grid$a <- grid$g * grid$a_frac
grid$b <- grid$g * (1 - grid$a_frac)
grid <- unique(grid[, c("k", "n", "a", "b")])
grid$ln <- dbbinom(grid$k, grid$n, grid$a, grid$b, log = TRUE)
wtsv(data.frame(k = grid$k, n = grid$n, a = fmt(grid$a), b = fmt(grid$b), ln = fmt(grid$ln)),
     "allele_bbinom.tsv")

## ---- switch probability (SPEC 12.2 step 5) ----

d <- c(NA, 0, 1e-12, 1e-8, 1e-5, 1e-3, 0.1, 1, 10, 100)
sw <- do.call(rbind, lapply(c(0, 0.5, 1, 2), function(nu) {
  data.frame(d = d, nu = nu, p = switch_prob_cm(d, nu = nu))
}))
wtsv(data.frame(d = ifelse(is.na(sw$d), "NA", fmt(sw$d)), nu = sw$nu, p = fmt(sw$p)),
     "allele_switch.tsv")

## ---- bulk input ----

load("~/repos/others/numbat/data/bulk_example.rda")
bulk <- bulk_example %>% arrange(CHROM, POS)
na_str <- function(v) ifelse(is.na(v), "NA", fmt(v))
wtsv(data.frame(
  chrom = as.integer(as.character(bulk$CHROM)), pos = bulk$POS, seg = bulk$seg,
  ad = ifelse(is.na(bulk$AD), "NA", bulk$AD), dp = ifelse(is.na(bulk$DP), "NA", bulk$DP),
  pad = ifelse(is.na(bulk$pAD), "NA", bulk$pAD), gt = ifelse(is.na(bulk$GT), "NA", bulk$GT),
  inter_snp_cm = na_str(bulk$inter_snp_cm), p_s = na_str(bulk$p_s),
  major_count = ifelse(is.na(bulk$major_count), "NA", bulk$major_count),
  minor_count = ifelse(is.na(bulk$minor_count), "NA", bulk$minor_count)
), "allele_bulk.tsv")

# p_s as analyze_bulk recomputes it (N/R/utils.R:523), checked against the
# stored column.
stopifnot(isTRUE(all.equal(switch_prob_cm(bulk$inter_snp_cm, nu = 1), bulk$p_s)))

## ---- two-state allele HMM per segment (SPEC 12.7, 12.8) ----

snps <- bulk %>% filter(!is.na(pAD))
lik <- list()
fb <- list()
theta <- list()
for (s in levels(droplevels(snps$seg))) {
  x <- snps %>% filter(seg == s)
  for (th in c(0.001, 0.05, 0.1, 0.191, 0.25, 0.45)) {
    lik[[length(lik) + 1]] <- data.frame(
      seg = s, theta = th, ln_lik = fmt(calc_allele_lik(x$pAD, x$DP, x$p_s, th, gamma)))
  }
  for (th in c(0.1, 0.3)) {
    p_up <- forward_back_allele(get_allele_hmm(x$pAD, x$DP, x$p_s, theta = th, gamma = gamma))[, 1]
    fb[[length(fb) + 1]] <- data.frame(seg = s, theta = th, i = seq_along(p_up) - 1, p_up = fmt(p_up))
  }
  theta_hat <- theta_hat_seg(x$major_count, x$minor_count)
  post <- approx_theta_post(x$pAD, x$DP, x$p_s, gamma = gamma, start = theta_hat)
  llr_y <- calc_allele_LLR(x$pAD, x$DP, x$p_s, post$theta_mle, gamma = gamma)
  theta[[length(theta) + 1]] <- data.frame(
    seg = s, n_snps = nrow(x), theta_hat = fmt(theta_hat),
    theta_mle = fmt(post$theta_mle), theta_sigma = fmt(post$theta_sigma), llr_y = fmt(llr_y))
}

# Short-input branches: <= 10 SNPs gives theta 0, sigma 0; <= 1 SNP gives LLR_y 0.
x <- snps %>% filter(seg == "5b") %>% slice(1:10)
post <- approx_theta_post(x$pAD, x$DP, x$p_s, gamma = gamma, start = 0.1)
theta[[length(theta) + 1]] <- data.frame(
  seg = "5b_first10", n_snps = 10, theta_hat = fmt(0.1),
  theta_mle = fmt(post$theta_mle), theta_sigma = fmt(post$theta_sigma),
  llr_y = fmt(calc_allele_LLR(x$pAD, x$DP, x$p_s, 0.2, gamma = gamma)))

wtsv(do.call(rbind, lik), "allele_lik.tsv")
wtsv(do.call(rbind, fb), "allele_fb.tsv")
wtsv(do.call(rbind, theta), "allele_theta.tsv")
