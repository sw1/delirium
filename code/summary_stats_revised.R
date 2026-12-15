# revision_analyses.R
# All analyses used to produce the corrected and new values in the Anesthesiology revision (v15).
# Run top to bottom; each section can also be run on its own after Section 0.
#
#   0  Setup and inputs
#   1  Bootstrap 95% CIs and paired differences for testing-set metrics   -> data_out/ci_test.rds, data_out/ci_paired.csv
#   2  Table 2: pseudo-labels and incidence by label set                   -> tbls/tbl2_labelsets.docx
#   3  Table 3: labels assigned when self-training used fewer expert labels -> tbls/tbl3_fractions.docx
#   4  Hidden expert labels with and without the screening terms           -> tbls/appx_tbl4_keyword_free.docx
#   5  ICD-based incidence and agreement between label sets
#   6  Mentions of the screening terms in the unreviewed summaries
#   7  Consensus groups and the 80% vs 90% discordant summaries (supplement)
#   8  Feature selection values (supplement)
#   9  Optional: full comparison against the manuscript (verify_all_manuscript_numbers.R)
#
# ---------------------------------------------------------------------------------------------------
# Step that runs on the cluster before Section 1 (Python, numpy only; no torch or transformers needed).
# Converts each run's saved testing-set predictions (heldout.pkl) to one CSV. Copy the output file to
# from_python/heldout_preds_final.csv.gz.
#
#   import os, gzip, csv, pickle
#   from collections import namedtuple
#   import numpy as np
#   root    = '/shared/anesthesia/wolosomething/delirium/cleanrun_01/longformer/out/sweep/run_cw_final'
#   out_dir = '/shared/anesthesia/wolosomething/delirium/cleanrun_01/longformer/summeries'
#   os.makedirs(out_dir, exist_ok=True)
#   PredictionOutput = namedtuple('PredictionOutput', ['predictions', 'label_ids', 'metrics'])
#   class Loader(pickle.Unpickler):
#       def find_class(self, module, name):
#           if module.startswith('transformers'):
#               if name == 'PredictionOutput': return PredictionOutput
#               raise RuntimeError(f'unexpected transformers object: {module}.{name}')
#           if module.startswith('torch'): raise RuntimeError(f'torch object in pickle: {module}.{name}')
#           if module.startswith('numpy._core'): module = module.replace('numpy._core', 'numpy.core')
#           return super().find_class(module, name)
#   with gzip.open(os.path.join(out_dir, 'heldout_preds_final.csv.gz'), 'wt', newline='') as fh:
#       w = csv.writer(fh); w.writerow(['run', 'idx', 'labels', 'pred', 'p1'])
#       for run in sorted(os.listdir(root)):
#           f = os.path.join(root, run, 'heldout.pkl')
#           if not os.path.exists(f): continue
#           with open(f, 'rb') as fp: y = Loader(fp).load()
#           lg = np.asarray(y.predictions[0] if isinstance(y.predictions, tuple) else y.predictions, dtype=float)
#           p1 = 1 / (1 + np.exp(lg[:, 0] - lg[:, 1]))
#           for i, (lab, pr, p) in enumerate(zip(y.label_ids, lg.argmax(1), p1)):
#               w.writerow([run, i, int(lab), int(pr), f'{p:.8g}'])
# ---------------------------------------------------------------------------------------------------

# ===================================================================================================
# 0. Setup and inputs
# ===================================================================================================
library(tidyverse)
library(glue)
library(yardstick)
library(flextable)

if (dir.exists('D:\\Dropbox\\embeddings\\delirium')) {
  path <- 'D:\\Dropbox\\embeddings\\delirium'
} else {
  path <- 'C:\\Users\\swolosz1\\Dropbox\\embeddings\\delirium'
}

tbl    <- read_csv(file.path(path, 'to_python', 'tbl.csv.gz'), show_col_types = FALSE) %>%
  left_join(read_csv(file.path(path, 'data_out', '02a_icd_tbl_pub.csv'), show_col_types = FALSE), by = 'id')
master <- read_rds(file.path(path, 'data_out', '03_tbl_final.rds'))
icd    <- read_rds(file.path(path, 'data_out', '05_full_icd_tbl.rds')) %>% select(id, icd_codes)
fs     <- read_rds(file.path(path, 'data_out', '08_rf_fs.rds'))
feats  <- read_rds(file.path(path, 'data_out', '09_alldat_preprocessed_for_pred.rds'))
pseud  <- read_rds(file.path(path, 'data_out', '10_labels_rfst_count_del_full.rds'))

train <- tbl %>% filter(set == 'train')          # 4,711 expert-labeled + 148,377 unreviewed
unrev <- train %>% filter(label == -1)
pcols <- paste0('label_pseudo_th', c(60, 70, 80, 90), '_fr100')
n_class <- c(sum(train$label == 1), sum(train$label == 0))   # 3,495 and 1,216

# count_* term features (fxns.R): a zero count is each feature's cohort minimum, even if rescaled
cnt_cols <- str_subset(names(feats), '^count_')
mins     <- feats %>% summarize(across(all_of(cnt_cols), ~ min(.x, na.rm = TRUE)))
nz       <- function(df, col) df[[col]] != mins[[col]]
kw_cols  <- str_subset(cnt_cols, '(del|enceph)')     # keyword-count features the random forest saw
any_kw   <- function(df) coalesce(str_detect(df$hpi_hc, regex('deliri|enceph', ignore_case = TRUE)), FALSE) |
  coalesce(reduce(map(kw_cols, ~ nz(df, .x)), `|`), FALSE)
pct <- function(x) 100 * mean(x, na.rm = TRUE)
ci_exact <- function(x, n) if (n > 0) binom.test(x, n)$conf.int else c(NA, NA)

# ===================================================================================================
# 1. Bootstrap 95% CIs and paired differences (testing set, saved per-note predictions)
# ===================================================================================================
B <- 2000; SEED <- 2024

preds <- read_csv(file.path(path, 'from_python', 'heldout_preds_final.csv.gz'), show_col_types = FALSE) %>%
  mutate(fkw = as.integer(str_match(run, 'fkw(\\d+)')[, 2]),
         th  = as.integer(str_match(run, '_th(\\d+)')[, 2]),
         fr  = as.integer(str_match(run, '_fr(\\d+)')[, 2]),
         pl  = as.integer(str_match(run, '_pl(\\d+)')[, 2]),
         cw  = as.integer(str_match(run, '_cw(\\d+)')[, 2]),
         lab = str_match(run, '_lab(\\w+)$')[, 2]) %>%
  filter(fkw == 1, cw == 5)                                    # configurations reported in the manuscript
count(preds, run) %>% print(n = Inf)                            # each run should show 589

mets <- function(x) {
  truth <- factor(x$labels, levels = c(1, 0))                  # 1 = delirium = event
  pred  <- factor(x$pred,   levels = c(1, 0))
  c(bacc = bal_accuracy_vec(truth, pred), f1 = f_meas_vec(truth, pred),
    sens = sens_vec(truth, pred), spec = spec_vec(truth, pred),
    auc = roc_auc_vec(truth, x$p1), brier = mean((x$p1 - x$labels)^2))
}
strat_idx <- function(labels) {                                # resample within each class
  idx <- split(seq_along(labels), labels)
  unlist(lapply(idx, \(j) j[sample.int(length(j), replace = TRUE)]))
}
boot_ci_df <- function(d) {
  set.seed(SEED)
  est <- mets(d)
  boots <- replicate(B, mets(d[strat_idx(d$labels), ]))
  tibble(metric = names(est), estimate = est,
         lo = apply(boots, 1, quantile, 0.025), hi = apply(boots, 1, quantile, 0.975))
}
ci <- preds %>%
  group_by(run, lab, th, fr, pl) %>%
  group_modify(~ boot_ci_df(.x)) %>%
  ungroup() %>%
  mutate(txt = if_else(metric == 'brier',
                       sprintf('%.3f (95%% CI, %.3f to %.3f)', estimate, lo, hi),
                       sprintf('%.2f (95%% CI, %.2f to %.2f)', estimate, lo, hi)))
write_rds(ci, file.path(path, 'data_out', 'ci_test.rds'))

# headline model: pseudo-labels, 90% threshold, all expert labels, finetuning only
ci %>% filter(lab == 'pseudo', th == 90, fr == 100, pl == 1) %>% select(metric, txt) %>% print()

# point estimates should match the results file to two decimals
read_csv(file.path(path, 'from_python', 'run_cw_final_results.csv.gz'), show_col_types = FALSE) %>%
  filter(set == 'expert', fkw == 1, cw == 5) %>%
  mutate(across(c(th, fr, pl), as.integer)) %>%
  select(lab, th, fr, pl, rep_bacc = b_accuracy, rep_f1 = f1, rep_auc = auc) %>%
  right_join(ci %>% filter(metric %in% c('bacc', 'f1', 'auc')) %>%
               select(lab, th, fr, pl, metric, estimate) %>%
               pivot_wider(names_from = metric, values_from = estimate),
             by = c('lab', 'th', 'fr', 'pl')) %>%
  mutate(d_bacc = bacc - rep_bacc, d_f1 = f1 - rep_f1, d_auc = auc - rep_auc) %>%
  print(n = Inf)

pick <- function(lab_, pl_ = 1, fr_ = 100, th_ = 90) {
  out <- preds %>% filter(lab == lab_, pl == pl_, fr == fr_, lab_ != 'pseudo' | th == th_) %>% distinct(run) %>% pull(run)
  if (length(out) != 1) stop('matched ', length(out), ' runs: ', paste(out, collapse = ', '))
  out
}
paired_diff <- function(run_a, run_b) {                        # same resampled notes for both models
  a <- preds %>% filter(run == run_a) %>% arrange(idx)
  b <- preds %>% filter(run == run_b) %>% arrange(idx)
  stopifnot(identical(a$labels, b$labels))
  set.seed(SEED)
  est <- mets(a) - mets(b)
  boots <- replicate(B, { i <- strat_idx(a$labels); mets(a[i, ]) - mets(b[i, ]) })
  tibble(metric = names(est), diff = est,
         lo = apply(boots, 1, quantile, 0.025), hi = apply(boots, 1, quantile, 0.975))
}
paired <- bind_rows(
  paired_diff(pick('pseudo'), pick('only'))           %>% mutate(comparison = 'pseudo vs strict expert'),
  paired_diff(pick('pseudo'), pick('full'))           %>% mutate(comparison = 'pseudo vs liberal expert'),
  paired_diff(pick('pseudo', pl_ = 2), pick('pseudo')) %>% mutate(comparison = 'domain pretraining vs finetuning only'),
  crossing(lab = c('pseudo', 'full'), fr = c(75, 50, 35)) %>%
    mutate(res = map2(lab, fr, ~ paired_diff(pick(.x, fr_ = .y), pick(.x)))) %>%
    unnest(res) %>%
    mutate(comparison = as.character(glue('{lab}: {fr}% vs 100% of expert labels'))) %>%
    select(-lab, -fr))
print(paired, n = Inf)
write_csv(paired, file.path(path, 'data_out', 'ci_paired.csv'))

# fraction runs: point estimates with CIs
ci %>%
  filter(lab %in% c('pseudo', 'full'), pl == 1, fr %in% c(100, 75, 50, 35), lab == 'full' | th == 90,
         metric %in% c('bacc', 'f1', 'sens')) %>%
  select(lab, fr, metric, txt) %>% arrange(lab, desc(fr), metric) %>% print(n = Inf)

# ===================================================================================================
# 2. Table 2: pseudo-labels and estimated incidence by label set
# ===================================================================================================
n_exp   <- sum(train$label != -1)
n_exp_1 <- sum(train$label == 1)
t2_pseudo <- unrev %>%
  select(all_of(pcols)) %>%
  pivot_longer(everything(), values_to = 'lab') %>%
  mutate(th = parse_number(str_extract(name, 'th[0-9]+'))) %>%
  count(th, lab) %>%
  pivot_wider(names_from = lab, values_from = n, values_fill = 0) %>%
  transmute(th, unl = `-1`, n0 = `0`, n1 = `1`, inc = 100 * (n1 + n_exp_1) / (n0 + n1 + n_exp)) %>%
  arrange(desc(th)) %>%
  mutate(set = glue('Pseudo-labels, {th}% threshold'))
t2_icd <- train %>%                                            # ICD-based labels for every training summary
  summarize(unl = sum(label == -1 & label_icd == -1), n0 = sum(label == -1 & label_icd == 0),
            n1 = sum(label == -1 & label_icd == 1), inc = 100 * sum(label_icd == 1) / sum(label_icd != -1)) %>%
  mutate(set = 'ICD-based labels')
tbl2 <- bind_rows(t2_pseudo, t2_icd) %>%
  transmute(`Label set` = set, `Unlabeled, n` = scales::comma(unl), `No delirium (0), n` = scales::comma(n0),
            `Delirium (1), n` = scales::comma(n1), `Delirium incidence, %` = sprintf('%.1f', inc))
print(tbl2)   # 90% row: 29,380 / 118,874 / 123 / 2.9; ICD row incidence 7.8
tbl2 %>% flextable() %>% autofit() %>%
  flextable::align(j = 2:5, align = 'center', part = 'all') %>% bold(part = 'header') %>%
  fontsize(size = 9, part = 'body') %>% fontsize(size = 10, part = 'header') %>%
  set_table_properties(layout = 'autofit') %>%
  save_as_docx(path = file.path(path, 'tbls', 'tbl2_labelsets.docx'))

# ===================================================================================================
# 3. Table 3: labels assigned to the training expert labels when self-training used a fraction of them
# ===================================================================================================
exp_train <- train %>%
  filter(label != -1) %>%
  select(id, label, matches('^label_fullexpert_fr[0-9]+$'), matches('^label_pseudo_th90_fr[0-9]+$'))
tbl3 <- exp_train %>%
  pivot_longer(-c(id, label), values_to = 'lab') %>%
  mutate(fr  = parse_number(str_extract(name, 'fr[0-9]+')),
         src = if_else(str_detect(name, 'fullexpert'), 'liberal', 'pseudo')) %>%
  group_by(fr) %>%
  summarize(n_kept = sum(src == 'liberal' & lab != -1),
            lib_0 = sum(src == 'liberal' & lab == 0), lib_1 = sum(src == 'liberal' & lab == 1),
            ps_0 = sum(src == 'pseudo' & lab == 0), ps_1 = sum(src == 'pseudo' & lab == 1),
            ps_unl = sum(src == 'pseudo' & lab == -1),
            err_01 = sum(src == 'pseudo' & label == 0 & lab == 1),   # expert 0, pseudo 1
            err_10 = sum(src == 'pseudo' & label == 1 & lab == 0),   # expert 1, pseudo 0
            .groups = 'drop') %>%
  arrange(desc(fr))
stopifnot(all(tbl3$ps_0 + tbl3$ps_1 + tbl3$ps_unl == nrow(exp_train)))
print(tbl3)   # 35%: 73 and 91; 20%: 499
lab1 <- 'Expert labels retained, % (n)'
tbl3 %>%
  transmute(!!lab1 := glue('{fr} ({scales::comma(n_kept)})'), across(lib_0:err_10, scales::comma)) %>%
  flextable() %>%
  set_header_labels(lib_0 = '0', lib_1 = '1', ps_0 = '0', ps_1 = '1', ps_unl = 'Unlabeled',
                    err_01 = 'Expert 0, pseudo 1', err_10 = 'Expert 1, pseudo 0') %>%
  add_header_row(top = TRUE, values = c(lab1, 'Liberal expert labels', 'Pseudo-labels, 90% threshold', 'Disagreement with expert label'),
                 colwidths = c(1, 2, 3, 2)) %>%
  merge_v(j = 1, part = 'header') %>%
  flextable::align(align = 'center', part = 'all') %>% flextable::align(j = 1, align = 'left', part = 'all') %>%
  bold(part = 'header') %>% fontsize(size = 9, part = 'body') %>% fontsize(size = 10, part = 'header') %>%
  autofit() %>% set_table_properties(layout = 'autofit') %>%
  save_as_docx(path = file.path(path, 'tbls', 'tbl3_fractions.docx'))

# ===================================================================================================
# 4. Hidden expert labels with and without the screening terms (Results, Appendix Table 4)
#    Set TH_HIDDEN <- 70 to repeat the check at the 70% threshold (fraction runs exist at 70% and 90%).
# ===================================================================================================
TH_HIDDEN <- 90
hid_cols <- paste0('label_pseudo_th', TH_HIDDEN, '_fr', c(75, 50, 35, 20))
ext <- train %>%
  filter(label != -1) %>%
  select(id, label, hpi_hc, all_of(hid_cols)) %>%
  left_join(feats %>% select(id, all_of(kw_cols)), by = 'id')
ext$kw <- if_else(any_kw(ext), 'keyword', 'no keyword')
count(ext, kw, label) %>% print()

# each self-training output starts with the retained expert labels, so the first k rows are the kept set
runs <- pseud$combs %>%
  mutate(idx = row_number()) %>%
  filter(thresholds == TH_HIDDEN / 100, fracs < 1) %>%
  mutate(fr = fracs * 100, k = map_int(fracs, ~ sum(round(.x * n_class))))
kept_all <- pmap_dfr(runs, function(idx, fr, k, seeds, ...) pseud$out[[idx]] %>% slice_head(n = k) %>% transmute(id, fr = fr, seed = seeds))
kept_all %>%                                                   # checks: all expert, same for every seed
  left_join(select(ext, id, label), by = 'id') %>%
  group_by(fr) %>%
  summarize(all_expert = all(!is.na(label)), same_across_seeds = n_distinct(id) == n() / n_distinct(seed)) %>% print()
kept <- kept_all %>% distinct(fr, id) %>% mutate(kept = TRUE)

long <- ext %>%
  select(id, label, kw, all_of(hid_cols)) %>%
  pivot_longer(all_of(hid_cols), values_to = 'pseudo') %>%
  mutate(fr = parse_number(str_extract(name, 'fr[0-9]+'))) %>%
  left_join(kept, by = c('fr', 'id')) %>%
  mutate(omitted = is.na(kept))
match_chk <- long %>% filter(!omitted) %>% group_by(fr) %>% summarize(match = mean(pseudo == label))
print(match_chk); stopifnot(all(match_chk$match == 1))      # kept labels must pass through unchanged

hidden <- long %>%
  filter(omitted) %>%
  group_by(fr, kw) %>%
  summarize(n_omitted = n(), n_del = sum(label == 1), n_nodel = sum(label == 0), unlabeled = sum(pseudo == -1),
            tp = sum(label == 1 & pseudo == 1), fn = sum(label == 1 & pseudo == 0),
            tn = sum(label == 0 & pseudo == 0), fp = sum(label == 0 & pseudo == 1), .groups = 'drop') %>%
  arrange(desc(fr), kw)
print(hidden, width = Inf)   # 90%, 35%, no keyword: 77/117 and 194/195
write_rds(hidden, file.path(path, 'data_out', glue('hidden_label_check_th{TH_HIDDEN}.rds')))

ci_txt <- function(x, n) map2_chr(x, n, \(a, b) { c_ <- ci_exact(a, b); sprintf('%.2f (%.2f to %.2f)', a / b, c_[1], c_[2]) })
tbl4 <- hidden %>%
  transmute(fr = as.character(fr), kw = if_else(kw == 'keyword', 'Present', 'Absent'), n = scales::comma(n_omitted),
            del_n = as.character(glue('{scales::comma(tp)}/{scales::comma(tp + fn)}')), sens = ci_txt(tp, tp + fn),
            nodel_n = as.character(glue('{scales::comma(tn)}/{scales::comma(tn + fp)}')), spec = ci_txt(tn, tn + fp))
tbl4 %>%
  flextable() %>%
  set_header_labels(fr = 'Expert labels, %', kw = 'Screening terms', n = 'Hidden, n', del_n = 'Recovered, n/N',
                    sens = 'Sensitivity (95% CI)', nodel_n = 'Correct, n/N', spec = 'Specificity (95% CI)') %>%
  add_header_row(top = TRUE, values = c('Expert labels, %', 'Screening terms', 'Hidden, n', 'Delirium', 'No delirium'),
                 colwidths = c(1, 1, 1, 2, 2)) %>%
  merge_v(j = 1:3, part = 'header') %>% merge_v(j = 1, part = 'body') %>%
  flextable::align(align = 'center', part = 'all') %>% valign(j = 1, valign = 'center', part = 'body') %>%
  bold(part = 'header') %>% fontsize(size = 9, part = 'body') %>% fontsize(size = 10, part = 'header') %>%
  hline(i = seq(2, nrow(tbl4) - 2, by = 2), border = officer::fp_border(color = 'grey70', width = 0.5)) %>%
  fix_border_issues() %>% autofit() %>% set_table_properties(layout = 'autofit') %>%
  save_as_docx(path = file.path(path, 'tbls', glue('appx_tbl4_keyword_free_th{TH_HIDDEN}.docx')))

# ===================================================================================================
# 5. ICD-based incidence and agreement between label sets
# ===================================================================================================
cat('\nICD-based incidence (Table 2, Abstract, Results):\n')
train %>% summarize(
  icd_pos = sum(label_icd == 1), icd_denom = sum(label_icd != -1), icd_missing = sum(label_icd == -1),
  icd_pct = pct(label_icd[label_icd != -1] == 1),                                   # 7.8%
  wagner_pct = pct(label_pub_icd == 1),                                             # 2.8%
  icd_pct_labeled_90 = pct(label_icd[label_pseudo_th90_fr100 != -1 & label_icd != -1] == 1)) %>%  # old "5%" (4.8%)
  print(width = Inf)

# agreement on the summaries labeled by every label set (the set the Jaccard figures use)
comps <- train %>%
  select(label_icd, label_pub_icd, label_fullexpert_fr100, all_of(pcols)) %>%
  filter(if_all(everything(), ~ !is.na(.x) & .x != -1))
agreement <- map_dfr(setdiff(names(comps), 'label_icd'), \(s) {
  tibble(set = s, n = nrow(comps), icd_pos = sum(comps$label_icd == 1), set_pos = sum(comps[[s]] == 1),
         both = sum(comps$label_icd == 1 & comps[[s]] == 1)) %>%
    mutate(pct_of_icd = both / icd_pos, pct_of_set = both / set_pos, jaccard = both / (icd_pos + set_pos - both))
})
print(agreement, width = Inf)   # n 117,657; ICD 5,564; 90%: 3,072 (55%), Jaccard 0.51; liberal 53%, 0.49

# ===================================================================================================
# 6. Mentions of the screening terms in the unreviewed summaries (Results, Discussion)
# ===================================================================================================
uf <- unrev %>% select(id, hpi_hc, label_pseudo_th90_fr100) %>% left_join(feats %>% select(id, all_of(kw_cols)), by = 'id')
uf$mention <- any_kw(uf)
uf %>% group_by(mention) %>%
  summarize(n = n(), pos = sum(label_pseudo_th90_fr100 == 1), unlabeled = sum(label_pseudo_th90_fr100 == -1),
            pct_unlabeled = pct(label_pseudo_th90_fr100 == -1), labeled = sum(label_pseudo_th90_fr100 != -1)) %>%
  mutate(pct_of_all = 100 * n / sum(n), pct_of_labels = 100 * labeled / sum(labeled)) %>%
  print(width = Inf)   # mention: 2,252 (1.5%), 94 positives, 64.6% unlabeled; none: 146,125, 29, 19.1%; 99.3% of labels
uf %>% filter(str_detect(hpi_hc, regex('deliri|enceph', ignore_case = TRUE))) %>%
  mutate(w = str_extract_all(str_to_lower(hpi_hc), '\\w*(deliri|enceph)\\w*')) %>%
  unnest(w) %>% count(w, sort = TRUE) %>% print(n = 15)   # most often "encephalopathy", "delirious", "encephalitis"

# ===================================================================================================
# 7. Consensus groups and discordant summaries (Supplementary Findings)
# ===================================================================================================
ICD <- list(hypertension = '^40[1-5]|^i1[0-6]', hyperlipidemia = '^272[0-4]|^e78[0-5]', gerd = '^53081|^k21',
            afib = '^42731|^i48', t2dm = '^250[0-9][02]|^e11', cad = '^4140|^i251')
codes <- icd %>% mutate(cl = map(icd_codes, ~ str_to_lower(str_remove_all(as.character(unlist(.x)), '\\.'))))
for (nm in names(ICD)) codes[[nm]] <- map_lgl(codes$cl, ~ any(str_detect(.x, ICD[[nm]])))
disp <- function(d) case_when(str_detect(d, '^expired') ~ 'expired', str_detect(d, '^extended') ~ 'facility',
                              str_detect(d, '^home with servic') ~ 'home with services', str_detect(d, '^home') ~ 'home',
                              TRUE ~ 'other')
g <- unrev %>%
  select(id, hpi_hc, label_icd, label_pub_icd, all_of(pcols)) %>%
  left_join(feats %>% select(id, all_of(cnt_cols)), by = 'id') %>%
  left_join(master %>% select(id, age, los, discharge_disposition, service, len_pmhx), by = 'id') %>%
  left_join(codes %>% select(id, all_of(names(ICD))), by = 'id') %>%
  mutate(los = as.numeric(los), dd = disp(discharge_disposition),
         group = case_when(if_all(all_of(pcols), ~ .x == 1) ~ 'positive', if_all(all_of(pcols), ~ .x == 0) ~ 'negative',
                           if_all(all_of(pcols), ~ .x == -1) ~ 'unlabeled', TRUE ~ 'mixed'))

grp_summary <- function(d) d %>% summarize(
  n = n(), age = mean(age, na.rm = TRUE), age_sd = sd(age, na.rm = TRUE), los = mean(los, na.rm = TRUE), los_sd = sd(los, na.rm = TRUE),
  icd_broad = pct(label_icd == 1), icd_wagner = pct(label_pub_icd == 1),
  deliri_hc = pct(count_del != mins$count_del), alcohol = pct(count_ciwa != mins$count_ciwa),
  antipsych = pct(count_psych_med != mins$count_psych_med), hepatic = pct(count_hep != mins$count_hep),
  confusion_hc = pct(count_conf_hc != mins$count_conf_hc), confusion_ms = pct(count_conf_ms != mins$count_conf_ms),
  across(all_of(names(ICD)), pct), obgyn = pct(service == 'obstetrics/gynecology'),
  aspiration = pct(str_detect(hpi_hc, regex('aspirat', ignore_case = TRUE))),
  hypotension = pct(str_detect(hpi_hc, regex('hypotens', ignore_case = TRUE))),
  deliri_text_n = sum(str_detect(hpi_hc, regex('deliri', ignore_case = TRUE))),
  pmhx_len = mean(len_pmhx, na.rm = TRUE))

dsc <- g %>% filter(label_pseudo_th80_fr100 != -1, label_pseudo_th90_fr100 != -1,
                    label_pseudo_th80_fr100 != label_pseudo_th90_fr100)
groups <- bind_rows(g %>% filter(group != 'mixed') %>% group_by(group) %>% group_modify(~ grp_summary(.x)) %>% ungroup(),
                    grp_summary(dsc) %>% mutate(group = 'discordant 80% vs 90%'),
                    grp_summary(g) %>% mutate(group = 'all unreviewed (reference)'))
print(groups %>% pivot_longer(-group) %>% pivot_wider(names_from = group, values_from = value), n = Inf, width = Inf)

cat('\nDischarge disposition by group:\n')
g %>% filter(group != 'mixed') %>% count(group, dd) %>% group_by(group) %>% mutate(pct = 100 * n / sum(n)) %>% print(n = Inf)
cat('\n80% vs 90%: all disagreements, opposite labels, and how many were positive at 80%\n')
print(tibble(disagreements = sum(g$label_pseudo_th80_fr100 != g$label_pseudo_th90_fr100),
             opposite = nrow(dsc), positive_at_80 = sum(dsc$label_pseudo_th80_fr100 == 1)))

# ===================================================================================================
# 8. Feature selection (Methods, Results, Supplementary Findings)
# ===================================================================================================
best <- fs$perf %>% filter(rmse < min(rmse) + sd(rmse), n_feats < 200) %>% arrange(rmse) %>% slice_head(n = 1)
print(best)                                                                   # 115 features, RMSE 0.42
print(fs$features %>% arrange(desc(Importance)) %>% slice_head(n = 12))       # Gini 27.7, 20.2, then 13.7 to 9.0
cat(glue('\nRanked features: {nrow(fs$features)} (06_create_tbl_cvrf.R builds 2,288; three are dropped before ranking)\n'))

# ===================================================================================================
# 9. Optional: compare every number with the manuscript text
# ===================================================================================================
verify_script <- file.path(path, 'code', 'verify_all_manuscript_numbers.R')
if (file.exists(verify_script)) source(verify_script)