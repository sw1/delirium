# make_main_tables.R
# Regenerates only the main-text Tables 1 to 3 for the Anesthesiology submission, then checks the
# numbers the manuscript (v19) quotes from them. The table code itself lives in create_tbls_figs.R,
# between the ">>> TABLEn START" and "<<< TABLEn END" markers, so there is one copy of it.
#
# Run from anywhere:  Rscript code/make_main_tables.R
# Writes:             tbls/demo_tbl.docx (Table 1), tbls/labelsets.docx (Table 2), tbls/fractions.docx (Table 3)
# Inputs:             data_out/03_tbl_final.rds, to_python/tbl.csv.gz
#
# Unlike create_tbls_figs.R, this does not load icd.data (archived on CRAN) or the plotting packages.
pacman::p_load(tidyverse, glue, gtsummary, flextable, officer, scales)

if (dir.exists('D:\\research\\embeddings\\delirium')) {
  path <- 'D:\\research\\embeddings\\delirium'
} else if (dir.exists('C:\\Users\\swolosz1\\research\\embeddings\\delirium')) {
  path <- 'C:\\Users\\swolosz1\\research\\embeddings\\delirium'
} else {
  stop('Project folder not found: set `path` at the top of make_main_tables.R')
}
dir.create(file.path(path, 'tbls'), showWarnings = FALSE)

src <- readLines(file.path(path, 'code', 'create_tbls_figs.R'), encoding = 'UTF-8')
run_block <- function(tag) {
  a <- grep(glue('^# >>> {tag} START'), src)
  b <- grep(glue('^# <<< {tag} END'), src)
  stopifnot(length(a) == 1, length(b) == 1, a < b)
  cat(glue('\n--- {tag}: create_tbls_figs.R lines {a + 1} to {b - 1}\n\n'))
  eval(parse(text = src[(a + 1):(b - 1)]), envir = globalenv())
}

# ---- Table 1
run_block('TABLE1')
t1_n <- read_rds(file.path(path, 'data_out', '03_tbl_final.rds')) %>%
  summarize(absent = sum(label %in% 0), present = sum(label %in% 1), unlabeled = sum(is.na(label)),
            total = n())
print(t1_n)
stopifnot(t1_n$absent == 1521, t1_n$present == 4369, t1_n$unlabeled == 148377, t1_n$total == 154267)

# ---- Table 2 (prints tbl2; ICD row should read 971 unlabeled and 7.8%)
run_block('TABLE2')
print(tbl2, width = Inf)
icd_row <- filter(tbl2, `Label set` == 'ICD-based labels')
stopifnot(icd_row$`Delirium incidence, %` == '7.8')
expect_t2 <- tribble(
  ~th,  ~unl,  ~n0,     ~n1,   ~inc,
  90,   29380, 118874,  123,   2.9,
  80,   12073, 132993,  3311,  4.8,
  70,    8300, 126112,  13965, 12.1,
  60,    3864, 123525,  20988, 16.4)
chk2 <- pseudo %>% select(th, unl, n0, n1, inc) %>% mutate(inc = round(inc, 1)) %>%
  left_join(expect_t2, by = 'th', suffix = c('', '_ms'))
print(chk2, width = Inf)
stopifnot(with(chk2, all(unl == unl_ms & n0 == n0_ms & n1 == n1_ms & abs(inc - inc_ms) < 0.01)))

# ---- Table 3 (the block stops if any expert summary went unlabeled)
run_block('TABLE3')
t3 <- tbl3 %>% filter(fr %in% c(35, 20)) %>% select(fr, n_kept, err_01, err_10)
print(t3)
stopifnot(t3$n_kept[t3$fr == 35] == 1649, t3$n_kept[t3$fr == 20] == 942,
          t3$err_01[t3$fr == 35] == 73, t3$err_10[t3$fr == 35] == 91, t3$err_01[t3$fr == 20] == 499)

cat('\nAll main-table checks passed. Paste tbls/demo_tbl.docx, labelsets.docx and fractions.docx into the submission files.\n')
