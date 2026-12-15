pacman::p_load((tidyverse)

tbl <- read_csv(file.path(path, 'to_python', 'tbl.csv.gz'), show_col_types = FALSE)

# the 148,377 unreviewed training summaries
unrev <- tbl %>%
  filter(set == 'train', label == -1) %>%
  select(id, hpi_hc)
nrow(unrev)   # should be 148,377

# keyword-count features the random forest could see
feats <- read_rds(file.path(path, 'data_out', '09_alldat_preprocessed_for_pred.rds')) %>%
  select(id, matches('^count_.*(del|enceph)'))
names(feats)

# a zero count is each feature's minimum over the whole cohort, even if features were rescaled
mins <- feats %>% summarize(across(-id, ~ min(.x, na.rm = TRUE)))

dat <- unrev %>% left_join(feats, by = 'id')
sum(is.na(dat[[2]]))   # unreviewed summaries with no feature row; should be 0

# 1. per feature: how many unreviewed summaries have a nonzero count
dat %>%
  summarize(across(starts_with('count_'), ~ sum(.x != mins[[cur_column()]], na.rm = TRUE))) %>%
  pivot_longer(everything(), names_to = 'feature', values_to = 'n_nonzero') %>%
  arrange(desc(n_nonzero))

# 2. overall: any mention in the model text (hpi_hc) or in any keyword feature
kw_re <- regex('deliri|enceph', ignore_case = TRUE)
dat <- dat %>%
  mutate(text_kw = str_detect(hpi_hc, kw_re),
         feat_kw = if_any(starts_with('count_'), ~ .x != mins[[cur_column()]]))
count(dat, text_kw, feat_kw)

# 3. if anything is nonzero, look at what matched
dat %>%
  filter(text_kw) %>%
  slice_sample(n = 15) %>%
  mutate(snippet = str_extract(hpi_hc, regex('.{0,60}(deliri|enceph).{0,60}', ignore_case = TRUE))) %>%
  pull(snippet)