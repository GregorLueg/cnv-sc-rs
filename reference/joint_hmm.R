# Fixtures for SPEC 12.5 step 1 and 12.6: the joint 15-state transitions at
# p_s > 0, joint HMM Viterbi paths (joint, expression only, alleles only) and
# the 5-state allele HMM.
#
# Inputs are numbat's bundled `bulk_example` (one bulk, chr5) and a synthetic
# two-chromosome sequence with planted two-copy allele states and phase
# switches.
#
# Run from the repo root:
#   R_LIBS=<oracle lib> Rscript reference/joint_hmm.R

suppressPackageStartupMessages({
  library(hahmmr)
})

out_dir <- "reference/fixtures"
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
fmt <- function(v) formatC(v, digits = 17, format = "g")
na_str <- function(v) ifelse(is.na(v), "NA", fmt(v))
na_int <- function(v) ifelse(is.na(v), "NA", as.character(v))
wtsv <- function(df, name) {
  write.table(df, file.path(out_dir, name), sep = "\t", quote = FALSE, row.names = FALSE)
}

states <- c("neu", "del_1_up", "del_1_down", "del_2_up", "del_2_down",
            "loh_1_up", "loh_1_down", "loh_2_up", "loh_2_down",
            "amp_1_up", "amp_1_down", "amp_2_up", "amp_2_down", "bamp", "bdel")
states_cn <- stringr::str_remove(states, "_up|_down")
states_phase <- stringr::str_extract(states, "up|down")
w <- c(neu = 1, del_1 = 1, del_2 = 1e-10, loh_1 = 1, loh_2 = 1e-10,
       amp_1 = 1, amp_2 = 1e-10, bamp = 1e-4, bdel = 1e-10)
states_s5 <- c("neu", "theta_1_up", "theta_1_down", "theta_2_up", "theta_2_down")

t <- 1e-5
gamma <- 20
theta_min <- 0.08

## ---- transitions at p_s > 0 (SPEC 12.6) ----

p_grid <- c(0, 1e-6, 0.01, 0.3, 0.5)
A <- hahmmr:::calc_trans_mat_s15(t, p_grid, w, states_cn, states_phase)
trans <- lapply(seq_along(p_grid), function(k) {
  la <- log(A[, , k])
  data.frame(p_s = fmt(p_grid[k]), from = rep(0:14, each = 15), to = rep(0:14, times = 15),
             log_a = fmt(as.vector(t(la))))
})
wtsv(do.call(rbind, trans), "joint_trans.tsv")

## ---- decoders ----

joint <- function(x, mode) {
  y <- x$y
  pad <- x$pad
  if (mode == "allele") y <- rep(NA, length(y))
  s <- run_joint_hmm_s15(
    pAD = pad, DP = x$dp, p_s = x$p_s, Y_obs = y, lambda_ref = x$lambda,
    d_total = x$d, mu = x$mu, sig = x$sig, t = t, gamma = gamma,
    theta_min = theta_min, phi_amp = 2^0.25, phi_del = 2^-0.25, bal_cnv = TRUE,
    exp_only = mode == "exp"
  )
  as.integer(match(s, states) - 1)
}

s5 <- function(x) {
  s <- run_allele_hmm_s5(pAD = x$pad, DP = x$dp, p_s = x$p_s, t = t,
                         theta_min = theta_min, gamma = gamma)
  as.integer(match(s, states_s5) - 1)
}

# One chromosome at a time, as numbat's group_by(CHROM).
decode_all <- function(df, meta) {
  out <- data.frame(z_joint = integer(0), z_exp = integer(0), z_allele = integer(0), z_s5 = integer(0))
  for (ch in unique(df$chrom)) {
    x <- c(as.list(df[df$chrom == ch, ]), meta)
    out <- rbind(out, data.frame(
      z_joint = joint(x, "joint"), z_exp = joint(x, "exp"),
      z_allele = joint(x, "allele"), z_s5 = s5(x)))
  }
  out
}

write_case <- function(df, meta, name) {
  z <- decode_all(df, meta)
  for (k in names(z)) {
    lab <- if (k == "z_s5") states_s5 else states
    cat(sprintf("%s %s: %s\n", name, k,
                paste(lab[sort(unique(z[[k]])) + 1], table(z[[k]]), collapse = " ")))
  }
  wtsv(cbind(data.frame(
    chrom = df$chrom, y = na_int(df$y), lambda = na_str(df$lambda),
    pad = na_int(df$pad), dp = na_int(df$dp), p_s = fmt(df$p_s)), z),
    sprintf("joint_%s.tsv", name))
  wtsv(data.frame(mu = fmt(meta$mu), sigma = fmt(meta$sig), d = fmt(meta$d), t = t,
                  gamma = gamma, theta_min = theta_min, logphi_min = 0.25),
       sprintf("joint_%s_meta.tsv", name))
}

## ---- bulk_example ----

load("~/repos/others/numbat/data/bulk_example.rda")
b <- bulk_example
stopifnot(length(unique(b$mu)) == 1, length(unique(b$sig)) == 1)
write_case(
  data.frame(chrom = as.integer(as.character(b$CHROM)), y = b$Y_obs, lambda = b$lambda_ref,
             pad = b$pAD, dp = b$DP, p_s = b$p_s),
  list(mu = unique(b$mu), sig = unique(b$sig), d = as.numeric(na.omit(unique(b$d_obs)))),
  "bulk")

## ---- synthetic: two-copy allele states and phase switches ----

set.seed(20261205)
mu <- 0.1
sig <- 0.4
d <- 2e6
rows <- list()
for (ci in 1:2) {
  n <- 500
  lambda <- rgamma(n, shape = 0.6, rate = 1)
  lambda <- lambda / sum(lambda) * 0.1
  # true allele fraction on the pAD haplotype before phase errors, and phi
  a <- rep(0.5, n)
  phi <- rep(1, n)
  if (ci == 1) {
    a[101:220] <- 0.9    # loh_2
    a[301:420] <- 0.75   # amp_1-ish imbalance, gain
    phi[301:420] <- 2^0.25
  } else {
    a[51:200] <- 0.92    # amp_2
    phi[51:200] <- 2.5
    a[301:400] <- 0.6    # loh_1-ish
  }
  # phase blocks: a switch every 15 to 40 positions flips the pAD haplotype
  p_s <- 10^runif(n, -7, -3)
  sw <- cumsum(sample(15:40, n, replace = TRUE))
  sw <- sw[sw <= n]
  p_s[sw] <- sample(c(0.1, 0.3, 0.5), length(sw), replace = TRUE)
  flip <- (cumsum(seq_len(n) %in% sw) %% 2) == 1
  a_obs <- ifelse(flip, 1 - a, a)
  # each position has expression, alleles, or both
  kind <- sample(c("both", "exp", "allele"), n, replace = TRUE, prob = c(0.3, 0.3, 0.4))
  dp <- rpois(n, 12) + 1
  pad <- rbinom(n, dp, a_obs)
  y <- rpois(n, exp(mu + rnorm(n, 0, sig)) * phi * d * lambda)
  has_a <- kind != "exp"
  has_y <- kind != "allele"
  pad[!has_a] <- NA
  dp[!has_a] <- NA
  y[!has_y] <- NA
  lambda[!has_y] <- NA
  # numbat gives positions without a SNP p_s = 0 (SPEC 12.3)
  p_s[!has_a] <- 0
  p_s[1] <- 0
  rows[[ci]] <- data.frame(chrom = ci, y = y, lambda = lambda, pad = pad, dp = dp, p_s = p_s)
}
write_case(do.call(rbind, rows), list(mu = mu, sig = sig, d = d), "synth")
