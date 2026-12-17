# Keyword-free recovery check: when expert-labeled notes were hidden from
# self-training (fraction runs, 90% threshold), how often did self-training
# recover their true label, separately for notes with and without the keywords?
# Writes data_out/keyword_free_check.rds, which create_tbls_figs.R reads for the
# keyword-free table (tbls/keyword_free.docx). Run this first.
library(tidyverse)
library(glue)

if (dir.exists('D:\\research\\embeddings\\delirium')) {
  path <- 'D:\\research\\embeddings\\delirium'
} else if (dir.exists('C:\\Users\\swolosz1\\research\\embeddings\\delirium')) {
  path <- 'C:\\Users\\swolosz1\\research\\embeddings\\delirium'
} else if (dir.exists('D:\\Dropbox\\embeddings\\delirium')) {
  path <- 'D:\\Dropbox\\embeddings\\delirium'
} else {
  path <- 'C:\\Users\\swolosz1\\Dropbox\\embeddings\\delirium'
}

# ---- training expert labels with a keyword flag on the text the models see ----
tbl <- read_csv(file.path(path, 'to_python', 'tbl.csv.gz'), show_col_types = FALSE)

kw_re <- regex('deliri|enceph', ignore_case = TRUE)   # swap in your typo-tolerant pattern

exp_train <- tbl %>%
  filter(set == 'train', label != -1) %>%
  mutate(kw = if_else(str_detect(hpi_hc, kw_re), 'keyword', 'no keyword')) %>%
  select(id, label, kw, matches('^label_pseudo_th90_fr[0-9]+$'))

count(exp_train, kw, label)   # expect 868/3,130 with keywords, 348/365 without

# ---- which expert notes self-training actually kept at each fraction ----
# Each self-training output starts with the retained expert notes (pseudo-labeled
# notes are appended after them), so the first k rows are the kept set, where k is
# the stratified sample size for that fraction.
pseudos <- read_rds(file.path(path, 'data_out', '10_labels_rfst_count_del_full.rds'))

n_class <- count(exp_train, label)
k_for   <- function(f) sum(round(f * n_class$n))   # per-class sample_frac sizes

runs <- pseudos$combs %>%
  mutate(idx = row_number()) %>%
  filter(thresholds == 0.9, fracs < 1) %>%
  mutate(fr = fracs * 100, k = map_int(fracs, k_for))

kept_all <- pmap_dfr(runs, function(idx, fr, k, seeds, ...) {
  pseudos$out[[idx]] %>% slice_head(n = k) %>% transmute(id, fr = fr, seed = seeds)
})

# check 1: the leading block is all expert notes, the same notes for every seed,
# and its class sizes match the stratified sample
kept_all %>%
  left_join(select(exp_train, id, label), by = 'id') %>%
  group_by(fr) %>%
  summarize(all_expert        = all(!is.na(label)),
            same_across_seeds = n_distinct(id) == n() / n_distinct(seed),
            n_seeds           = n_distinct(seed),
            kept_0            = sum(label == 0, na.rm = TRUE) / n_distinct(seed),
            kept_1            = sum(label == 1, na.rm = TRUE) / n_distinct(seed),
            .groups = 'drop') %>%
  print()

kept <- kept_all %>% distinct(fr, id) %>% mutate(kept = TRUE)

# ---- one row per expert note x fraction ----
long <- exp_train %>%
  pivot_longer(matches('^label_pseudo_th90_fr'), values_to = 'pseudo') %>%
  mutate(fr = parse_number(str_extract(name, 'fr[0-9]+'))) %>%
  select(-name) %>%
  filter(fr < 100) %>%
  left_join(kept, by = c('fr', 'id')) %>%
  mutate(omitted = is.na(kept))

# check 2: kept expert labels pass through self-training unchanged (must be 1)
match_chk <- long %>%
  filter(!omitted) %>%
  group_by(fr) %>%
  summarize(match = mean(pseudo == label), .groups = 'drop')
print(match_chk)
stopifnot(all(match_chk$match == 1))

# ---- recovery of hidden labels, with and without keywords ----
ci <- function(x, n) if (n > 0) binom.test(x, n)$conf.int else c(NA, NA)
fmt_ci <- function(x, n) map2_chr(x, n, ~ paste(sprintf('%.2f', ci(.x, .y)), collapse = ' to '))

chk <- long %>%
  filter(omitted) %>%
  group_by(fr, kw) %>%
  summarize(n_omitted = n(),
            n_del     = sum(label == 1),
            n_nodel   = sum(label == 0),
            unlabeled = sum(pseudo == -1),
            tp = sum(label == 1 & pseudo == 1),
            fn = sum(label == 1 & pseudo == 0),
            tn = sum(label == 0 & pseudo == 0),
            fp = sum(label == 0 & pseudo == 1),
            .groups = 'drop') %>%
  mutate(sens    = tp / (tp + fn),
         spec    = tn / (tn + fp),
         bacc    = (sens + spec) / 2,
         sens_ci = fmt_ci(tp, tp + fn),
         spec_ci = fmt_ci(tn, tn + fp)) %>%
  arrange(desc(fr), kw)

chk %>% print(width = Inf)

write_rds(chk, file.path(path, 'data_out', 'keyword_free_check.rds'))
