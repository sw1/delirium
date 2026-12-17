# verify_all_manuscript_numbers.R
# One check for every data-derived number in the manuscript (v14 wording).
# Prints a comparison table (manuscript value vs. recomputed value, with a match flag) and writes
# data_out/verify_all_manuscript_numbers.csv. Section Z at the end reproduces the OLD values
# from the earlier drafts to show where each discrepancy came from.
#
# Inputs (all already in the project folder):
#   to_python/tbl.csv.gz                          labels, sets, pseudo-labels, ICD labels, text
#   data_out/02a_icd_tbl_pub.csv                  Wagner et al. ICD* labels
#   data_out/03_tbl_final.rds                     age, length of stay, discharge disposition, service
#   data_out/05_full_icd_tbl.rds                  ICD codes per admission
#   data_out/08_rf_fs.rds                         feature selection results
#   data_out/09_alldat_preprocessed_for_pred.rds  count_* term features
#   data_out/10_labels_rfst_count_del_full.rds    self-training outputs (for the hidden-label check)
pacman::p_load(tidyverse,glue)

if (dir.exists('D:\\research\\embeddings\\delirium')) {
  path <- 'D:\\research\\embeddings\\delirium'
} else {
  path <- 'C:\\Users\\swolosz1\\research\\embeddings\\delirium'
}

# The keyword counts in Results came from a typo-tolerant pattern. Paste it here to reproduce them
# exactly; with the plain pattern below the B rows differ slightly (4,977 vs 4,997, etc.).
KW_DELIRIUM <- 'deliri'
KW_ENCEPH   <- 'enceph'

# ------------------------------------------------------------------ setup
tbl    <- read_csv(file.path(path, 'to_python', 'tbl.csv.gz'), show_col_types = FALSE) %>%
  left_join(read_csv(file.path(path, 'data_out', '02a_icd_tbl_pub.csv'), show_col_types = FALSE), by = 'id')
master <- read_rds(file.path(path, 'data_out', '03_tbl_final.rds'))
icd    <- read_rds(file.path(path, 'data_out', '05_full_icd_tbl.rds')) %>% select(id, icd_codes)
fs     <- read_rds(file.path(path, 'data_out', '08_rf_fs.rds'))
feats  <- read_rds(file.path(path, 'data_out', '09_alldat_preprocessed_for_pred.rds'))
pseud  <- read_rds(file.path(path, 'data_out', '10_labels_rfst_count_del_full.rds'))

out <- tibble()
chk <- function(section, item, manuscript, value, digits = 0, note = '') {
  v <- round(as.numeric(value), digits)
  out <<- bind_rows(out, tibble(section, item, manuscript = as.numeric(manuscript), value = v,
                                match = isTRUE(all.equal(v, as.numeric(manuscript))), note = note))
}
pct <- function(x) 100 * mean(x, na.rm = TRUE)

# a zero count is each count feature's cohort minimum, even if the features were rescaled
cnt_cols <- str_subset(names(feats), '^count_')
mins <- feats %>% summarize(across(all_of(cnt_cols), ~ min(.x, na.rm = TRUE)))
nz <- function(df, col) df[[col]] != mins[[col]]
kw_cols <- str_subset(cnt_cols, '(del|enceph)')           # keyword-count features the random forest saw

pcols <- paste0('label_pseudo_th', c(60, 70, 80, 90), '_fr100')
tr    <- tbl %>% filter(set == 'train')
unrev <- tr %>% filter(label == -1)
exp   <- tbl %>% filter(label != -1)

# ------------------------------------------------------------------ A. cohort and sets (Abstract, Methods, Results, Figure 1)
chk('A cohort', 'study cohort', 154267, nrow(tbl))
chk('A cohort', 'expert labels', 5890, nrow(exp))
chk('A cohort', 'expert, delirium', 4369, sum(exp$label == 1))
chk('A cohort', 'expert, no delirium', 1521, sum(exp$label == 0))
chk('A cohort', 'training expert', 4711, sum(tr$label != -1))
chk('A cohort', 'training expert, delirium', 3495, sum(tr$label == 1))
chk('A cohort', 'training expert, no delirium', 1216, sum(tr$label == 0))
chk('A cohort', 'validation, delirium', 437, sum(tbl$set == 'val' & tbl$label == 1))
chk('A cohort', 'validation, no delirium', 153, sum(tbl$set == 'val' & tbl$label == 0))
chk('A cohort', 'testing, delirium', 437, sum(tbl$set == 'heldout_expert' & tbl$label == 1))
chk('A cohort', 'testing, no delirium', 152, sum(tbl$set == 'heldout_expert' & tbl$label == 0))
chk('A cohort', 'unreviewed training summaries', 148377, nrow(unrev))
len <- nchar(tbl$hpi_hc)
chk('A cohort', 'mean length, characters', 2673, mean(len, na.rm = TRUE))
chk('A cohort', 'SD length, characters', 1951, sd(len, na.rm = TRUE))

# ------------------------------------------------------------------ B. keywords among expert labels (Results, Figure 1, Discussion)
kd <- str_detect(exp$hpi_hc, regex(KW_DELIRIUM, ignore_case = TRUE))
ke <- str_detect(exp$hpi_hc, regex(KW_ENCEPH, ignore_case = TRUE))
nb <- 'depends on the keyword pattern at the top'
chk('B keywords', 'any screening term', 4997, sum(kd | ke), note = nb)
chk('B keywords', '"delirium"', 4076, sum(kd), note = nb)
chk('B keywords', '"encephalopathy"', 2050, sum(ke), note = nb)
chk('B keywords', 'neither', 893, sum(!kd & !ke), note = nb)
chk('B keywords', 'neither, delirium', 424, sum(!kd & !ke & exp$label == 1), note = nb)
chk('B keywords', 'neither, no delirium', 469, sum(!kd & !ke & exp$label == 0), note = nb)

# ------------------------------------------------------------------ C. Table 2 and incidence (Table 2, Results, Abstract)
T2 <- list(`90` = c(29380, 118874, 123, 2.9), `80` = c(12073, 132993, 3311, 4.8),
           `70` = c(8300, 126112, 13965, 12.1), `60` = c(3864, 123525, 20988, 16.4))
for (th in names(T2)) {
  v <- unrev[[paste0('label_pseudo_th', th, '_fr100')]]
  n0 <- sum(v == 0); n1 <- sum(v == 1)
  chk('C Table 2', glue('{th}%: unlabeled'), T2[[th]][1], sum(v == -1))
  chk('C Table 2', glue('{th}%: no delirium'), T2[[th]][2], n0)
  chk('C Table 2', glue('{th}%: delirium'), T2[[th]][3], n1)
  chk('C Table 2', glue('{th}%: incidence %'), T2[[th]][4],
      100 * (n1 + sum(tr$label == 1)) / (n0 + n1 + sum(tr$label != -1)), 1)
}
chk('C Table 2', 'labeled at 90%', 123708, sum(tr$label_pseudo_th90_fr100 != -1))
chk('C Table 2', 'ICD-based incidence %, training', 7.8, pct(tr$label_icd[tr$label_icd != -1] == 1), 1)
chk('C Table 2', 'ICD-based positives, training', 11822, sum(tr$label_icd == 1))
chk('C Table 2', 'ICD-based denominator, training', 152117, sum(tr$label_icd != -1))
chk('C Table 2', 'Wagner incidence %, training', 2.8, pct(tr$label_pub_icd == 1), 1)
chk('C Table 2', 'training summaries without ICD label', 971, sum(tr$label_icd == -1), note = 'no ICD codes in the repository: pseudo-labeled, but left out of ICD labels and the 152,117 denominator')
# where the 971 went: expert-reviewed or not, and their 90% pseudo-label (-1 = never labeled)
print(tr %>% filter(label_icd == -1) %>% count(expert = label != -1, pseudo90 = label_pseudo_th90_fr100))

# ------------------------------------------------------------------ D. agreement on the common set (Results, Supp: Agreement, Appx Fig 2)
comps <- tr %>%
  select(label_icd, label_pub_icd, label_fullexpert_fr100, all_of(pcols)) %>%
  filter(if_all(everything(), ~ !is.na(.x) & .x != -1))
agree <- function(s) {
  ip <- comps$label_icd == 1; sp <- comps[[s]] == 1
  c(set_pos = sum(sp), both = sum(ip & sp), pct = 100 * sum(ip & sp) / sum(ip),
    jac = sum(ip & sp) / sum(ip | sp))
}
chk('D agreement', 'common set n', 117657, nrow(comps))
chk('D agreement', 'ICD positive in common set', 5564, sum(comps$label_icd == 1))
chk('D agreement', 'ICD %, common set', 4.7, pct(comps$label_icd == 1), 1)
a90 <- agree('label_pseudo_th90_fr100'); a80 <- agree('label_pseudo_th80_fr100')
a70 <- agree('label_pseudo_th70_fr100'); alib <- agree('label_fullexpert_fr100')
chk('D agreement', '90%: ICD and pseudo positive', 3072, a90['both'])
chk('D agreement', '90%: % of ICD positives', 55, a90['pct'])
chk('D agreement', '80%: % of ICD positives', 55, a80['pct'])
chk('D agreement', '70%: % of ICD positives', 58, a70['pct'])
chk('D agreement', 'liberal: % of ICD positives', 53, alib['pct'])
chk('D agreement', '70%: positives in common set', 5674, a70['set_pos'])
chk('D agreement', 'Jaccard, liberal', 0.49, alib['jac'], 2)
chk('D agreement', 'Jaccard, 80%', 0.50, a80['jac'], 2)
chk('D agreement', 'Jaccard, 90%', 0.51, a90['jac'], 2)
wj <- with(comps, sum(label_icd == 1 & label_pub_icd == 1) / sum(label_icd == 1 | label_pub_icd == 1))
chk('D agreement', 'Jaccard, ICD vs Wagner', 0.22, wj, 2, note = 'Supp text says Wagner concordance 18% to 27%')

# ------------------------------------------------------------------ E. Table 3 (Results, Discussion)
nc <- c(sum(tr$label == 1), sum(tr$label == 0))
ex <- tr %>% filter(label != -1)
chk('E Table 3', 'kept at 35%', 1649, sum(round(0.35 * nc)))
chk('E Table 3', 'kept at 20%', 942, sum(round(0.20 * nc)))
chk('E Table 3', '35%: no delirium -> delirium', 73, sum(ex$label == 0 & ex$label_pseudo_th90_fr35 == 1))
chk('E Table 3', '35%: delirium -> no delirium', 91, sum(ex$label == 1 & ex$label_pseudo_th90_fr35 == 0))
chk('E Table 3', '20%: no delirium -> delirium', 499, sum(ex$label == 0 & ex$label_pseudo_th90_fr20 == 1))

# ------------------------------------------------------------------ F. mentions of the screening terms in the unreviewed pool (Results, Discussion)
uf <- unrev %>% select(id, hpi_hc, label_pseudo_th90_fr100) %>% left_join(feats %>% select(id, all_of(kw_cols)), by = 'id')
any_kw <- function(df) coalesce(str_detect(df$hpi_hc, regex('deliri|enceph', ignore_case = TRUE)), FALSE) |
  coalesce(reduce(map(kw_cols, ~ nz(df, .x)), `|`), FALSE)
uf$any_kw <- any_kw(uf)
chk('F unreviewed', 'with any mention', 2252, sum(uf$any_kw))
chk('F unreviewed', '% with any mention', 1.5, pct(uf$any_kw), 1)
chk('F unreviewed', 'mention: positive pseudo-labels', 94, sum(uf$any_kw & uf$label_pseudo_th90_fr100 == 1))
chk('F unreviewed', 'mention: % unlabeled', 64.6, pct(uf$label_pseudo_th90_fr100[uf$any_kw] == -1), 1)
chk('F unreviewed', 'no mention', 146125, sum(!uf$any_kw))
chk('F unreviewed', 'no mention: positive pseudo-labels', 29, sum(!uf$any_kw & uf$label_pseudo_th90_fr100 == 1))
chk('F unreviewed', 'no mention: % unlabeled', 19.1, pct(uf$label_pseudo_th90_fr100[!uf$any_kw] == -1), 1)
lab90 <- uf$label_pseudo_th90_fr100 != -1
chk('F unreviewed', '% of pseudo-labels without mention', 99.3, 100 * sum(!uf$any_kw & lab90) / sum(lab90), 1)

# ------------------------------------------------------------------ G. hidden expert labels without the screening terms (Results, Appendix Table 4)
ext <- tr %>%
  filter(label != -1) %>%
  select(id, label, hpi_hc, matches('^label_pseudo_th90_fr[0-9]+$')) %>%
  left_join(feats %>% select(id, all_of(kw_cols)), by = 'id')
ext$kw <- any_kw(ext)
runs <- pseud$combs %>%
  mutate(idx = row_number()) %>%
  filter(thresholds == 0.9, fracs < 1) %>%
  mutate(fr = fracs * 100, k = map_int(fracs, ~ sum(round(.x * nc))))
kept <- pmap_dfr(runs, function(idx, fr, k, ...) pseud$out[[idx]] %>% slice_head(n = k) %>% transmute(id, fr = fr)) %>%
  distinct()
hid <- ext %>%
  select(id, label, kw, label_pseudo_th90_fr35) %>%
  anti_join(kept %>% filter(fr == 35), by = 'id')
kept_ok <- ext %>% semi_join(kept %>% filter(fr == 35), by = 'id') %>% summarize(all(label_pseudo_th90_fr35 == label)) %>% pull()
chk('G hidden', 'kept labels unchanged (1 = yes)', 1, as.numeric(kept_ok))
h0 <- hid %>% filter(!kw); h1 <- hid %>% filter(kw)
chk('G hidden', '35%, no terms: delirium recovered', 77, sum(h0$label == 1 & h0$label_pseudo_th90_fr35 == 1))
chk('G hidden', '35%, no terms: delirium hidden', 117, sum(h0$label == 1))
chk('G hidden', '35%, no terms: no delirium correct', 194, sum(h0$label == 0 & h0$label_pseudo_th90_fr35 == 0))
chk('G hidden', '35%, no terms: no delirium hidden', 195, sum(h0$label == 0))
chk('G hidden', '35%, terms: delirium recovered', 2104, sum(h1$label == 1 & h1$label_pseudo_th90_fr35 == 1))
chk('G hidden', '35%, terms: delirium hidden', 2155, sum(h1$label == 1))
chk('G hidden', '35%, terms: no delirium correct', 523, sum(h1$label == 0 & h1$label_pseudo_th90_fr35 == 0))
chk('G hidden', '35%, terms: no delirium hidden', 595, sum(h1$label == 0))

# ------------------------------------------------------------------ H. consensus groups (Supp: Characteristics of Consensus Pseudo-Labels)
ICD <- list(hypertension = '^40[1-5]|^i1[0-6]', hyperlipidemia = '^272[0-4]|^e78[0-5]', gerd = '^53081|^k21',
            afib = '^42731|^i48', t2dm = '^250[0-9][02]|^e11', cad = '^4140|^i251')
codes <- icd %>% mutate(cl = map(icd_codes, ~ str_to_lower(str_remove_all(as.character(unlist(.x)), '\\.'))))
for (nm in names(ICD)) codes[[nm]] <- map_lgl(codes$cl, ~ any(str_detect(.x, ICD[[nm]])))
disp <- function(d) case_when(str_detect(d, '^expired') ~ 'expired', str_detect(d, '^extended') ~ 'facility',
                              str_detect(d, '^home with servic') ~ 'home_services', str_detect(d, '^home') ~ 'home',
                              TRUE ~ 'other')
g <- unrev %>%
  select(id, hpi_hc, label_icd, label_pub_icd, all_of(pcols)) %>%
  left_join(feats %>% select(id, all_of(cnt_cols)), by = 'id') %>%
  left_join(master %>% select(id, age, los, discharge_disposition, service, len_pmhx), by = 'id') %>%
  left_join(codes %>% select(id, all_of(names(ICD))), by = 'id') %>%
  mutate(dd = disp(discharge_disposition), los = as.numeric(los))
pos <- g %>% filter(if_all(all_of(pcols), ~ .x == 1))
neg <- g %>% filter(if_all(all_of(pcols), ~ .x == 0))
unl <- g %>% filter(if_all(all_of(pcols), ~ .x == -1))

chk('H positives', 'n', 123, nrow(pos))
chk('H positives', '% "deliri" in hospital course', 59, pct(nz(pos, 'count_del')))
chk('H positives', '% alcohol withdrawal terms', 4, pct(nz(pos, 'count_ciwa')))
chk('H positives', '% antipsychotics', 38, pct(nz(pos, 'count_psych_med')))
chk('H positives', '% ICD-based delirium label', 80, pct(pos$label_icd == 1))
chk('H positives', '% Wagner delirium code', 18, pct(pos$label_pub_icd == 1))
chk('H positives', 'mean LOS', 19.7, mean(pos$los, na.rm = TRUE), 1)
chk('H positives', 'SD LOS', 14.2, sd(pos$los, na.rm = TRUE), 1)
chk('H positives', 'mean age', 69.6, mean(pos$age, na.rm = TRUE), 1)
chk('H positives', 'SD age', 11.5, sd(pos$age, na.rm = TRUE), 1)
chk('H positives', 'facility', 93, sum(pos$dd == 'facility'))
chk('H positives', 'home with services', 21, sum(pos$dd == 'home_services'))
chk('H positives', 'expired', 8, sum(pos$dd == 'expired'))
chk('H positives', 'home', 1, sum(pos$dd == 'home'))
chk('H positives', '% hypertension', 88, pct(pos$hypertension))
chk('H positives', '% atrial fibrillation', 50, pct(pos$afib))
chk('H positives', '% type 2 diabetes', 51, pct(pos$t2dm))
chk('H positives', '% coronary disease', 46, pct(pos$cad))
chk('H positives', '% hyperlipidemia', 68, pct(pos$hyperlipidemia))
chk('H reference', '% hypertension, all unreviewed', 65, pct(g$hypertension))
chk('H reference', '% atrial fibrillation, all unreviewed', 20, pct(g$afib))
chk('H reference', '% type 2 diabetes, all unreviewed', 30, pct(g$t2dm))
chk('H reference', '% coronary disease, all unreviewed', 26, pct(g$cad))
chk('H reference', '% hyperlipidemia, all unreviewed', 56, pct(g$hyperlipidemia))
chk('H reference', '% OB/GYN, all unreviewed', 6, pct(g$service == 'obstetrics/gynecology'))
chk('H negatives', 'n', 109511, nrow(neg))
chk('H negatives', '% home (any)', 88, pct(neg$dd %in% c('home', 'home_services')))
chk('H negatives', '% home without services', 59, pct(neg$dd == 'home'))
chk('H negatives', '% home with services', 29, pct(neg$dd == 'home_services'))
chk('H negatives', '% facility', 11, pct(neg$dd == 'facility'))
chk('H negatives', '% expired', 0.6, pct(neg$dd == 'expired'), 1)
chk('H negatives', '% hypertension', 60, pct(neg$hypertension))
chk('H negatives', '% atrial fibrillation', 14, pct(neg$afib))
chk('H negatives', '% OB/GYN', 8, pct(neg$service == 'obstetrics/gynecology'))
chk('H negatives', 'mean age', 57.7, mean(neg$age, na.rm = TRUE), 1)
chk('H negatives', 'mean LOS', 3.7, mean(neg$los, na.rm = TRUE), 1)
chk('H unlabeled', 'n', 920, nrow(unl))
chk('H unlabeled', 'mean age', 67.5, mean(unl$age, na.rm = TRUE), 1)
chk('H unlabeled', 'mean LOS', 11.1, mean(unl$los, na.rm = TRUE), 1)
chk('H unlabeled', '% ICD-based delirium label', 27, pct(unl$label_icd == 1))
chk('H unlabeled', '% Wagner delirium code', 8, pct(unl$label_pub_icd == 1))
chk('H unlabeled', '% liver disease terms', 17, pct(nz(unl, 'count_hep')))
chk('H unlabeled', '% confusion, hospital course', 20, pct(nz(unl, 'count_conf_hc')))
chk('H unlabeled', '% confusion, discharge mental status', 23, pct(nz(unl, 'count_conf_ms')))
chk('H unlabeled', 'facility', 458, sum(unl$dd == 'facility'))
chk('H unlabeled', '% home with or without services', 43, pct(unl$dd %in% c('home', 'home_services')))
chk('H unlabeled', 'expired', 68, sum(unl$dd == 'expired'))

# ------------------------------------------------------------------ I. 80% vs 90% discordant (Supp: Characteristics of Consensus Pseudo-Labels)
dsc <- g %>% filter(label_pseudo_th80_fr100 != -1, label_pseudo_th90_fr100 != -1,
                    label_pseudo_th80_fr100 != label_pseudo_th90_fr100)
chk('I discordant', '80% vs 90% disagreements', 18759, sum(g$label_pseudo_th80_fr100 != g$label_pseudo_th90_fr100))
chk('I discordant', 'opposite labels', 44, nrow(dsc))
chk('I discordant', 'positive at 80%', 44, sum(dsc$label_pseudo_th80_fr100 == 1))
chk('I discordant', 'mention delirium (text)', 1, sum(str_detect(dsc$hpi_hc, regex('deliri', ignore_case = TRUE))))
chk('I discordant', 'mean age', 79.9, mean(dsc$age, na.rm = TRUE), 1)
chk('I discordant', 'SD age', 9.6, sd(dsc$age, na.rm = TRUE), 1)
chk('I discordant', 'mean past medical history length', 421, mean(dsc$len_pmhx, na.rm = TRUE))
chk('I discordant', 'reference: all unreviewed', 244, mean(g$len_pmhx, na.rm = TRUE))
chk('I discordant', '% atrial fibrillation', 82, pct(dsc$afib))
chk('I discordant', '% hypertension', 93, pct(dsc$hypertension))
chk('I discordant', '% hyperlipidemia', 80, pct(dsc$hyperlipidemia))
chk('I discordant', '% coronary disease', 59, pct(dsc$cad))
chk('I discordant', '% type 2 diabetes', 55, pct(dsc$t2dm))
chk('I discordant', '% aspiration', 16, pct(str_detect(dsc$hpi_hc, regex('aspirat', ignore_case = TRUE))))
chk('I discordant', 'reference: % aspiration', 5, pct(str_detect(g$hpi_hc, regex('aspirat', ignore_case = TRUE))))
chk('I discordant', '% hypotension', 30, pct(str_detect(dsc$hpi_hc, regex('hypotens', ignore_case = TRUE))))
chk('I discordant', 'reference: % hypotension', 8, pct(str_detect(g$hpi_hc, regex('hypotens', ignore_case = TRUE))))

# ------------------------------------------------------------------ J. feature selection (Methods, Results, Supp: Feature Selection)
best <- fs$perf %>% filter(rmse < min(rmse) + sd(rmse), n_feats < 200) %>% arrange(rmse) %>% slice_head(n = 1)
imp  <- fs$features %>% arrange(desc(Importance))
chk('J features', 'selected features', 115, best$n_feats[1])
chk('J features', 'ranked features', 2285, nrow(fs$features), note = 'text says 2,288 built (06_create_tbl_cvrf.R prints ncol - 3)')
chk('J features', 'out-of-bag RMSE', 0.42, best$rmse[1], 2)
chk('J features', 'Gini, "deliri" in hospital course', 27.7, imp$Importance[imp$Variable == 'count_del'], 1)
chk('J features', 'Gini, length of stay', 20.2, imp$Importance[imp$Variable == 'los'], 1)

# ------------------------------------------------------------------ report
cat('\n=== Comparison with the manuscript (v14) ===\n')
print(out, n = Inf, width = Inf)
cat(glue('\n{sum(out$match)} of {nrow(out)} match. Mismatches:\n\n'))
print(filter(out, !match), n = Inf, width = Inf)
write_csv(out, file.path(path, 'data_out', 'verify_all_manuscript_numbers.csv'))

# ------------------------------------------------------------------ Z. where the old draft values came from
# The deleted script note_investigate.R (recover with: git show a7497d1^:code/note_investigate.R)
# summarized groups with summarise_all(mean) over the feature table, which gives MEAN COUNTS for
# count_* features (not the share of summaries with a mention) and ranks codes by how common they are
# (not by how much more common than baseline). These lines test that explanation.
cat('\n=== Z. Reproducing old draft values ===\n')
cat('\nOld 74% / 28% / 25% (unlabeled): mean counts rather than proportions?\n')
print(unl %>% summarize(mean_count_hep = mean(count_hep), mean_count_conf_hc = mean(count_conf_hc), mean_count_conf_ms = mean(count_conf_ms)))
cat('\nOld 45% (positives) and 30% (unlabeled) "delirium ICD code": a single delirium code column?\n')
dcols <- str_subset(names(feats), '^icd_(293|2900|f05)')
print(map_dfr(list(positive = pos, unlabeled = unl),
              ~ feats %>% semi_join(.x, by = 'id') %>% summarize(across(all_of(dcols), ~ mean(.x != min(.x)))), .id = 'group'))
cat('\nOld "36 discharged home" (positives): the count_home feature?\n')
if ('count_home' %in% cnt_cols) print(pos %>% summarize(n_any = sum(nz(pos, 'count_home')), sum_counts = sum(count_home)))
cat('\nOld "none of the 44 mentioned delirium": hospital course only (count_del)?\n')
print(dsc %>% summarize(count_del_any = sum(nz(dsc, 'count_del'))))
cat('\nOld "dominated by hypertension, hyperlipidemia, GERD": the most COMMON codes in each group (not enriched)\n')
icd_cols <- str_subset(names(feats), '^icd_')
top_common <- function(ids) feats %>% semi_join(ids, by = 'id') %>%
  summarize(across(all_of(icd_cols), ~ mean(.x != min(.x)))) %>%
  pivot_longer(everything()) %>% arrange(desc(value)) %>% slice_head(n = 8)
print(list(positive = top_common(pos), negative = top_common(neg)))
cat('\nOld 5% ICD incidence: rate among summaries labeled at the 90% threshold\n')
print(tr %>% filter(label_pseudo_th90_fr100 != -1, label_icd != -1) %>% summarize(icd_pct = pct(label_icd == 1)))