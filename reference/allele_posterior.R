# Fixtures for SPEC 12.9 and 12.10: per-cell allele posteriors
# (`get_allele_post`), the joint posterior (`get_joint_post`), multi-state
# expansion (`expand_states`) and the clone posterior with the allele term
# (`get_clone_post`).
#
# Allele counts are numbat's bundled `df_allele_example` (chr5, ATC2), 40
# cells. Haplotypes are `classify_alleles(bulk_example)`, the SNPs it calls
# in bulk segment 5b. The consensus is constructed: 5a neutral, the span of
# bulk segment 5b split into three non-neutral segments 5b-5d with different
# priors, 5c multi-state.
# The expression loglikelihoods of `exp_post` are synthetic; `exp_post` itself
# is numbat's `compute_posterior` on them with the 0.05 prior floor, as in
# `get_exp_post`. `get_clone_post` gets a minimal tidygraph `tbl_graph`.
#
# numbat is not installed (it imports scistreer); its MIT R files are
# source()d. Run from the repo root:
#   R_LIBS=<oracle lib> Rscript reference/allele_posterior.R

suppressPackageStartupMessages({
  library(hahmmr)
  library(dplyr)
  library(tidyr)
  library(data.table)
  library(glue)
  library(logger)
  library(stringr)
  library(tidygraph)
})
source("~/repos/others/numbat/R/utils.R")
source("~/repos/others/numbat/R/main.R")
source("~/repos/others/numbat/R/hmm.R")
log_message <- function(...) invisible(NULL)
log_threshold(ERROR)

out_dir <- "reference/fixtures"
fmt <- function(v) ifelse(is.na(v), "NA", formatC(v, digits = 17, format = "g"))
wtsv <- function(df, name) {
  write.table(df, file.path(out_dir, name), sep = "\t", quote = FALSE,
              row.names = FALSE, na = "NA")
}
d <- "~/repos/others/numbat/data/"
load(file.path(d, "df_allele_example.rda"))
load(file.path(d, "bulk_example.rda"))

# Haplotypes, segs

bulk <- classify_alleles(bulk_example)

segs_consensus <- data.frame(
  CHROM = "5",
  seg_cons = c("5a", "5b", "5c", "5d"),
  seg_start = c(169186, 52953878, 100000000, 140000000),
  seg_end = c(52953778, 99999999, 139999999, 181264409),
  cnv_state = c("neu", "del", "amp", "loh"),
  # 5b: bulk_example's retest priors (p_loh below the floor); 5c:
  # multi-state amp + loh; 5d: bamp below the floor
  p_loh = c(NA, 9.0794e-08, 0.5, 0.60),
  p_amp = c(NA, 7.48e-58, 0.5, 0.0),
  p_del = c(NA, 0.99999990, 0.0, 0.0),
  p_bamp = c(NA, 1e-12, 0.0, 0.03),
  p_bdel = c(NA, 0.0, 0.0, 0.37),
  n_states = c(0, 1, 2, 1),
  cnv_states = c("neu", "del", "amp,loh", "loh")
)

snp_seg <- function(pos) {
  i <- findInterval(pos, segs_consensus$seg_start)
  ifelse(i >= 1 & pos <= segs_consensus$seg_end[pmax(i, 1)],
         segs_consensus$seg_cons[pmax(i, 1)], NA)
}

haplotypes <- bulk %>%
  filter(!is.na(pAD), !is.na(haplo_post)) %>%
  select(-cnv_state) %>%
  mutate(CHROM = as.character(CHROM), seg = snp_seg(POS)) %>%
  filter(!is.na(seg)) %>%
  left_join(segs_consensus %>% select(seg = seg_cons, cnv_state), by = "seg") %>%
  select(CHROM, seg, cnv_state, snp_id, haplo_post)

cells <- sort(unique(df_allele_example$cell))[seq(1, 173, length.out = 40)]
df_allele <- df_allele_example %>% filter(cell %in% cells)

allele_post <- get_allele_post(df_allele, haplotypes, segs_consensus)

# exp_post

set.seed(12)
nn <- segs_consensus %>% filter(cnv_state != "neu")
exp_lik <- expand.grid(cell = cells, seg = nn$seg_cons, stringsAsFactors = FALSE) %>%
  mutate(
    CHROM = "5",
    l11 = -rnorm(n(), 400, 60),
    l10 = l11 + rnorm(n(), 0, 4),
    l21 = l11 + rnorm(n(), 0, 4),
    l31 = l11 + rnorm(n(), 0, 6),
    l00 = l11 + rnorm(n(), -3, 5),
    l20 = l11,
    l22 = l31
  ) %>%
  left_join(nn %>% select(seg = seg_cons, cnv_state), by = "seg") %>%
  # two cells whose expression fit failed: numbat drops them from exp_post
  filter(!cell %in% cells[c(5, 23)])

exp_post <- exp_lik %>%
  left_join(
    segs_consensus %>% select(seg = seg_cons, prior_loh = p_loh,
                              prior_amp = p_amp, prior_del = p_del,
                              prior_bamp = p_bamp, prior_bdel = p_bdel),
    by = "seg"
  ) %>%
  mutate_at(vars(contains("prior")), function(x) ifelse(x < 0.05, 0, x)) %>%
  compute_posterior()

joint_post <- get_joint_post(exp_post, allele_post, segs_consensus) %>%
  group_by(seg) %>%
  mutate(avg_entropy = mean(binary_entropy(p_cnv), na.rm = TRUE)) %>%
  ungroup()

exp_x <- expand_states(exp_post, segs_consensus)
allele_x <- expand_states(allele_post, segs_consensus)
joint_x <- expand_states(joint_post, segs_consensus)

# Clone post

nodes <- data.frame(
  name = c("root", "n1", "n2", "n3"),
  GT = c("", "5b", "5b,5c_amp", "5b,5d,5c_loh"),
  clone = 1:4,
  compartment = c("normal", "tumor", "tumor", "tumor"),
  leaf = c(TRUE, TRUE, TRUE, TRUE)
)
edges <- data.frame(from = c(1, 2, 2), to = c(2, 3, 4))
gtree <- tbl_graph(nodes = nodes, edges = edges)
clone_post <- get_clone_post(gtree, exp_x, allele_x)

# Write

cell_id <- function(x) match(x, cells) - 1L
seg_id <- c("5b" = 0L, "5c" = 1L, "5d" = 2L)
snp_tab <- df_allele %>%
  distinct(snp_id, POS) %>%
  arrange(POS) %>%
  mutate(snp = seq_len(n()) - 1L) %>%
  left_join(haplotypes %>% select(snp_id, seg, haplo_post), by = "snp_id")

wtsv(data.frame(
  pos = snp_tab$POS,
  seg = ifelse(is.na(snp_tab$seg) | snp_tab$seg == "5a", -1L, seg_id[snp_tab$seg]),
  alt_major = ifelse(is.na(snp_tab$haplo_post), 0L,
                     as.integer(snp_tab$haplo_post == "major"))
), "apost_snps.tsv")

ac <- df_allele %>%
  left_join(snp_tab %>% select(snp_id, snp), by = "snp_id") %>%
  mutate(c = cell_id(cell)) %>%
  arrange(c, snp)
wtsv(data.frame(cell = ac$c, snp = ac$snp, ad = ac$AD, dp = ac$DP),
     "apost_counts.tsv")

wtsv(nn %>% transmute(seg = seg_id[seg_cons], p_loh = fmt(p_loh),
                      p_del = fmt(p_del), p_amp = fmt(p_amp),
                      p_bamp = fmt(p_bamp), p_bdel = fmt(p_bdel)),
     "apost_segs.tsv")

zcols <- function(df) data.frame(
  z_n = fmt(df$Z_n), z_cnv = fmt(df$Z_cnv), z = fmt(df$Z),
  logbf = fmt(df$logBF), p_neu = fmt(df$p_neu), p_loh = fmt(df$p_loh),
  p_del = fmt(df$p_del), p_amp = fmt(df$p_amp), p_bamp = fmt(df$p_bamp),
  p_bdel = fmt(df$p_bdel), p_cnv = fmt(df$p_cnv)
)

wtsv(cbind(data.frame(cell = cell_id(allele_post$cell),
                      seg = seg_id[as.character(allele_post$seg)],
                      major = allele_post$major, total = allele_post$total,
                      l11 = fmt(allele_post$l11), l10 = fmt(allele_post$l10),
                      l21 = fmt(allele_post$l21), l31 = fmt(allele_post$l31)),
           zcols(allele_post)),
     "apost_allele.tsv")

wtsv(cbind(data.frame(cell = cell_id(exp_post$cell),
                      seg = seg_id[as.character(exp_post$seg)],
                      l11 = fmt(exp_post$l11), l10 = fmt(exp_post$l10),
                      l21 = fmt(exp_post$l21), l31 = fmt(exp_post$l31),
                      l00 = fmt(exp_post$l00)),
           zcols(exp_post)),
     "apost_exp.tsv")

wtsv(cbind(data.frame(cell = cell_id(joint_post$cell),
                      seg = seg_id[as.character(joint_post$seg)]),
           zcols(joint_post),
           data.frame(p_cnv_x = fmt(joint_post$p_cnv_x),
                      p_cnv_y = fmt(joint_post$p_cnv_y),
                      avg_entropy = fmt(joint_post$avg_entropy))),
     "apost_joint.tsv")

# expanded rows: per (cell, seg_state) p_cnv and Z_cnv of each table
xrows <- function(df, tag) {
  df %>% filter(grepl("_", as.character(seg))) %>%
    transmute(cell = cell_id(cell), seg = as.character(seg),
              which = tag, p_cnv = fmt(p_cnv), z_cnv = fmt(Z_cnv), z_n = fmt(Z_n))
}
wtsv(bind_rows(xrows(exp_x, "x"), xrows(allele_x, "y"), xrows(joint_x, "joint")),
     "apost_expand.tsv")

cp <- clone_post %>% arrange(cell_id(cell))
wtsv(data.frame(
  cell = cell_id(cp$cell), clone_opt = cp$clone_opt,
  p_1 = fmt(cp$p_1), p_2 = fmt(cp$p_2), p_3 = fmt(cp$p_3), p_4 = fmt(cp$p_4),
  p_x_1 = fmt(cp$p_x_1), p_x_2 = fmt(cp$p_x_2), p_x_3 = fmt(cp$p_x_3),
  p_x_4 = fmt(cp$p_x_4),
  p_y_1 = fmt(cp$p_y_1), p_y_2 = fmt(cp$p_y_2), p_y_3 = fmt(cp$p_y_3),
  p_y_4 = fmt(cp$p_y_4),
  p_cnv = fmt(cp$p_cnv), p_cnv_x = fmt(cp$p_cnv_x), p_cnv_y = fmt(cp$p_cnv_y)
), "apost_clone.tsv")

cat("allele rows", nrow(allele_post), "joint rows", nrow(joint_post),
    "clone rows", nrow(clone_post), "\n")
cat("allele rows per seg:\n"); print(table(allele_post$seg))
cat("cells with no allele row per seg:\n")
print(sapply(c("5b", "5c", "5d"), function(s) 40 - sum(allele_post$seg == s)))
