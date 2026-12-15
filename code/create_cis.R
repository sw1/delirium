pacman::p_load(tidyverse,yardstick)

if (dir.exists('D:\\research\\embeddings\\delirium')) {
  path <- 'D:\\research\\embeddings\\delirium'
} else {
  path <- 'C:\\Users\\swolosz1\\research\\embeddings\\delirium'
}

# ---- per-note testing predictions, one block of 589 rows per run ----
preds <- read_csv(file.path(path, 'from_python', 'heldout_preds_final.csv.gz'),
                  show_col_types = FALSE) %>%
  mutate(fkw = as.integer(str_match(run, 'fkw(\\d+)')[, 2]),
         th  = as.integer(str_match(run, '_th(\\d+)')[, 2]),
         fr  = as.integer(str_match(run, '_fr(\\d+)')[, 2]),
         pl  = as.integer(str_match(run, '_pl(\\d+)')[, 2]),
         cw  = as.integer(str_match(run, '_cw(\\d+)')[, 2]),
         lab = str_match(run, '_lab(\\w+)$')[, 2]) %>%
  filter(fkw == 1, cw == 5)                     # the runs reported in the manuscript

count(preds, run) %>% print(n = Inf)            # every run should show n = 589

# ---- metrics ----
mets <- function(x) {
  truth <- factor(x$labels, levels = c(1, 0))
  pred  <- factor(x$pred,   levels = c(1, 0))
  c(bacc  = bal_accuracy_vec(truth, pred),
    f1    = f_meas_vec(truth, pred),
    sens  = sens_vec(truth, pred),
    spec  = spec_vec(truth, pred),
    auc   = roc_auc_vec(truth, x$p1),
    brier = mean((x$p1 - x$labels)^2))
}

# resample within each class (stratified bootstrap)
strat_idx <- function(labels) {
  idx <- split(seq_along(labels), labels)
  unlist(lapply(idx, \(j) j[sample.int(length(j), replace = TRUE)]))
}

boot_ci_df <- function(d, B = 2000, seed = 2024) {
  set.seed(seed)
  est   <- mets(d)
  boots <- replicate(B, mets(d[strat_idx(d$labels), ]))
  tibble(metric   = names(est),
         estimate = est,
         lo       = apply(boots, 1, quantile, 0.025),
         hi       = apply(boots, 1, quantile, 0.975))
}

ci <- preds %>%
  group_by(run, lab, th, fr, pl) %>%
  group_modify(~ boot_ci_df(.x)) %>%
  ungroup()

# ---- check point estimates against the reported results ----
reported <- read_csv(file.path(path, 'from_python', 'run_cw_final_results.csv.gz'),
                     show_col_types = FALSE) %>%
  filter(set == 'expert', fkw == 1, cw == 5) %>%
  mutate(across(c(th, fr, pl), as.integer)) %>%
  select(lab, th, fr, pl, rep_bacc = b_accuracy, rep_f1 = f1, rep_auc = auc)

ci %>%
  filter(metric != 'brier') %>%
  select(lab, th, fr, pl, metric, estimate) %>%
  pivot_wider(names_from = metric, values_from = estimate) %>%
  left_join(reported, by = c('lab', 'th', 'fr', 'pl')) %>%
  mutate(d_bacc = bacc - rep_bacc, d_f1 = f1 - rep_f1, d_auc = auc - rep_auc) %>%
  arrange(desc(abs(d_bacc))) %>%
  print(n = Inf)                                # differences should be ~0

# ---- manuscript-ready text ----
ci <- ci %>%
  mutate(txt = if_else(metric == 'brier',
                       sprintf('%.3f (95%% CI, %.3f to %.3f)', estimate, lo, hi),
                       sprintf('%.2f (95%% CI, %.2f to %.2f)', estimate, lo, hi)))

write_rds(ci, file.path(path, 'data_out', 'ci_test.rds'))

ci %>%
  filter(lab == 'pseudo', th == 90, fr == 100, pl == 1) %>%
  select(metric, txt)                           # the headline model

# ---- paired comparisons: same resampled notes for both runs ----
pick <- function(lab_, pl_ = 1, fr_ = 100, th_ = 90) {
  out <- preds %>%
    filter(lab == lab_, pl == pl_, fr == fr_, lab_ != 'pseudo' | th == th_) %>%
    distinct(run) %>% pull(run)
  if (length(out) != 1) stop('matched ', length(out), ' runs: ', paste(out, collapse = ', '))
  out
}

paired_diff <- function(run_a, run_b, B = 2000, seed = 2024) {
  a <- preds %>% filter(run == run_a) %>% arrange(idx)
  b <- preds %>% filter(run == run_b) %>% arrange(idx)
  stopifnot(identical(a$labels, b$labels))      # same notes, same order
  set.seed(seed)
  est   <- mets(a) - mets(b)
  boots <- replicate(B, { i <- strat_idx(a$labels); mets(a[i, ]) - mets(b[i, ]) })
  tibble(metric = names(est), diff = est,
         lo = apply(boots, 1, quantile, 0.025),
         hi = apply(boots, 1, quantile, 0.975))
}

paired_diff(pick('pseudo'), pick('only'))           # pseudo vs strict expert
paired_diff(pick('pseudo'), pick('full'))           # pseudo vs liberal expert
paired_diff(pick('pseudo', pl_ = 2), pick('pseudo')) # domain pretraining vs finetune only


# point estimates at each fraction
ci %>%
  filter(lab %in% c('pseudo', 'full'), pl == 1, fr %in% c(100, 75, 50, 35),
         lab == 'full' | th == 90,
         metric %in% c('bacc', 'f1', 'sens')) %>%
  select(lab, fr, metric, txt) %>%
  arrange(lab, desc(fr), metric) %>%
  print(n = Inf)

# paired differences vs. 100% of expert labels, within each label set
frac_cmp <- crossing(lab = c('pseudo', 'full'), fr = c(75, 50, 35)) %>%
  mutate(res = map2(lab, fr, ~ paired_diff(pick(.x, fr_ = .y), pick(.x)))) %>%
  unnest(res) %>%
  filter(metric %in% c('bacc', 'f1', 'sens'))
print(frac_cmp, n = Inf)
