# Exploratory Data Analysis (EDA) Report

**Project:** Student Performance Analysis and Academic Insights Using Data Analytics and Machine Learning  
**Datasets Analyzed Separately:** `student-mat.csv` (Mathematics) and `student-por.csv` (Portuguese)

---

## 1. Dataset Inspection & Data Cleaning Summary

- **Mathematics (`student-mat.csv`):** 395 rows x 33 columns, 0 missing values, 0 exact duplicates, 0 background-profile duplicates.
- **Portuguese (`student-por.csv`):** 649 rows x 33 columns, 0 missing values, 0 exact duplicates, 2 pairs sharing identical 29 non-grade/non-absence attributes (retained as distinct student records).
- **Raw CSV Formatting Anomaly Resolved:** Both raw files have an unquoted `;`-delimited header row followed by outer-double-quoted data rows (`"..."`) with doubled inner quotes (`""...""`). Our parser unwraps lines in memory without altering `data/raw/`.
- **Schema & Domain Validation:** All 17 categorical columns matched expected UCI domains and all 16 integer columns fell within valid UCI ranges (`invalid_categories = {}`, `out_of_range_numeric = {}`).
- **Cleaned Outputs:** Exported to `data/processed/student_mat_clean.csv` (395 rows) and `data/processed/student_por_clean.csv` (649 rows). No genuine observations were deleted.

### Descriptive Statistics (Numeric Columns)

#### Mathematics (`n = 395`)
| column | mean | std | min | 25% | median | 75% | max | skewness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| age | 16.7 | 1.28 | 15.0 | 16.0 | 17.0 | 18.0 | 22.0 | 0.47 |
| Medu | 2.75 | 1.09 | 0.0 | 2.0 | 3.0 | 4.0 | 4.0 | -0.32 |
| Fedu | 2.52 | 1.09 | 0.0 | 2.0 | 2.0 | 3.0 | 4.0 | -0.03 |
| traveltime | 1.45 | 0.7 | 1.0 | 1.0 | 1.0 | 2.0 | 4.0 | 1.61 |
| studytime | 2.04 | 0.84 | 1.0 | 1.0 | 2.0 | 2.0 | 4.0 | 0.63 |
| failures | 0.33 | 0.74 | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 2.39 |
| famrel | 3.94 | 0.9 | 1.0 | 4.0 | 4.0 | 5.0 | 5.0 | -0.95 |
| freetime | 3.24 | 1.0 | 1.0 | 3.0 | 3.0 | 4.0 | 5.0 | -0.16 |
| goout | 3.11 | 1.11 | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 | 0.12 |
| Dalc | 1.48 | 0.89 | 1.0 | 1.0 | 1.0 | 2.0 | 5.0 | 2.19 |
| Walc | 2.29 | 1.29 | 1.0 | 1.0 | 2.0 | 3.0 | 5.0 | 0.61 |
| health | 3.55 | 1.39 | 1.0 | 3.0 | 4.0 | 5.0 | 5.0 | -0.49 |
| absences | 5.71 | 8.0 | 0.0 | 0.0 | 4.0 | 8.0 | 75.0 | 3.67 |
| G1 | 10.91 | 3.32 | 3.0 | 8.0 | 11.0 | 13.0 | 19.0 | 0.24 |
| G2 | 10.71 | 3.76 | 0.0 | 9.0 | 11.0 | 13.0 | 19.0 | -0.43 |
| G3 | 10.42 | 4.58 | 0.0 | 8.0 | 11.0 | 14.0 | 20.0 | -0.73 |

#### Portuguese (`n = 649`)
| column | mean | std | min | 25% | median | 75% | max | skewness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| age | 16.74 | 1.22 | 15.0 | 16.0 | 17.0 | 18.0 | 22.0 | 0.42 |
| Medu | 2.51 | 1.13 | 0.0 | 2.0 | 2.0 | 4.0 | 4.0 | -0.03 |
| Fedu | 2.31 | 1.1 | 0.0 | 1.0 | 2.0 | 3.0 | 4.0 | 0.22 |
| traveltime | 1.57 | 0.75 | 1.0 | 1.0 | 1.0 | 2.0 | 4.0 | 1.25 |
| studytime | 1.93 | 0.83 | 1.0 | 1.0 | 2.0 | 2.0 | 4.0 | 0.7 |
| failures | 0.22 | 0.59 | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 3.09 |
| famrel | 3.93 | 0.96 | 1.0 | 4.0 | 4.0 | 5.0 | 5.0 | -1.11 |
| freetime | 3.18 | 1.05 | 1.0 | 3.0 | 3.0 | 4.0 | 5.0 | -0.18 |
| goout | 3.18 | 1.18 | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 | -0.01 |
| Dalc | 1.5 | 0.92 | 1.0 | 1.0 | 1.0 | 2.0 | 5.0 | 2.14 |
| Walc | 2.28 | 1.28 | 1.0 | 1.0 | 2.0 | 3.0 | 5.0 | 0.64 |
| health | 3.54 | 1.45 | 1.0 | 2.0 | 4.0 | 5.0 | 5.0 | -0.5 |
| absences | 3.66 | 4.64 | 0.0 | 0.0 | 2.0 | 6.0 | 32.0 | 2.02 |
| G1 | 11.4 | 2.75 | 0.0 | 10.0 | 11.0 | 13.0 | 19.0 | -0.0 |
| G2 | 11.57 | 2.91 | 0.0 | 10.0 | 11.0 | 13.0 | 19.0 | -0.36 |
| G3 | 11.91 | 3.23 | 0.0 | 10.0 | 12.0 | 14.0 | 19.0 | -0.91 |

---

## 2. Outlier Analysis (IQR & Z-Score Diagnostics)

Outliers were audited using the `1.5 * IQR` rule and `|Z| > 3` without automatic deletion, because extreme values in educational data (e.g., high absences, prior failures, or `G3 = 0`) represent genuine academic behavior.

#### Mathematics IQR Diagnostics
| column | min | q1 | median | q3 | max | iqr | lower_bound | upper_bound | iqr_low_count | iqr_high_count | iqr_total_count | iqr_outlier_pct | zscore_gt3_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| age | 15 | 16.0 | 17.0 | 18.0 | 22 | 2.0 | 13.0 | 21.0 | 0 | 1 | 1 | 0.25 | 2 |
| Medu | 0 | 2.0 | 3.0 | 4.0 | 4 | 2.0 | -1.0 | 7.0 | 0 | 0 | 0 | 0.0 | 0 |
| Fedu | 0 | 2.0 | 2.0 | 3.0 | 4 | 1.0 | 0.5 | 4.5 | 2 | 0 | 2 | 0.51 | 0 |
| traveltime | 1 | 1.0 | 1.0 | 2.0 | 4 | 1.0 | -0.5 | 3.5 | 0 | 8 | 8 | 2.03 | 8 |
| studytime | 1 | 1.0 | 2.0 | 2.0 | 4 | 1.0 | -0.5 | 3.5 | 0 | 27 | 27 | 6.84 | 0 |
| failures | 0 | 0.0 | 0.0 | 0.0 | 3 | 0.0 | 0.0 | 0.0 | 0 | 83 | 83 | 21.01 | 16 |
| famrel | 1 | 4.0 | 4.0 | 5.0 | 5 | 1.0 | 2.5 | 6.5 | 26 | 0 | 26 | 6.58 | 8 |
| freetime | 1 | 3.0 | 3.0 | 4.0 | 5 | 1.0 | 1.5 | 5.5 | 19 | 0 | 19 | 4.81 | 0 |
| goout | 1 | 2.0 | 3.0 | 4.0 | 5 | 2.0 | -1.0 | 7.0 | 0 | 0 | 0 | 0.0 | 0 |
| Dalc | 1 | 1.0 | 1.0 | 2.0 | 5 | 1.0 | -0.5 | 3.5 | 0 | 18 | 18 | 4.56 | 9 |
| Walc | 1 | 1.0 | 2.0 | 3.0 | 5 | 2.0 | -2.0 | 6.0 | 0 | 0 | 0 | 0.0 | 0 |
| health | 1 | 3.0 | 4.0 | 5.0 | 5 | 2.0 | 0.0 | 8.0 | 0 | 0 | 0 | 0.0 | 0 |
| absences | 0 | 0.0 | 4.0 | 8.0 | 75 | 8.0 | -12.0 | 20.0 | 0 | 15 | 15 | 3.8 | 6 |
| G1 | 3 | 8.0 | 11.0 | 13.0 | 19 | 5.0 | 0.5 | 20.5 | 0 | 0 | 0 | 0.0 | 0 |
| G2 | 0 | 9.0 | 11.0 | 13.0 | 19 | 4.0 | 3.0 | 19.0 | 13 | 0 | 13 | 3.29 | 0 |
| G3 | 0 | 8.0 | 11.0 | 14.0 | 20 | 6.0 | -1.0 | 23.0 | 0 | 0 | 0 | 0.0 | 0 |

#### Portuguese IQR Diagnostics
| column | min | q1 | median | q3 | max | iqr | lower_bound | upper_bound | iqr_low_count | iqr_high_count | iqr_total_count | iqr_outlier_pct | zscore_gt3_count |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| age | 15 | 16.0 | 17.0 | 18.0 | 22 | 2.0 | 13.0 | 21.0 | 0 | 1 | 1 | 0.15 | 3 |
| Medu | 0 | 2.0 | 2.0 | 4.0 | 4 | 2.0 | -1.0 | 7.0 | 0 | 0 | 0 | 0.0 | 0 |
| Fedu | 0 | 1.0 | 2.0 | 3.0 | 4 | 2.0 | -2.0 | 6.0 | 0 | 0 | 0 | 0.0 | 0 |
| traveltime | 1 | 1.0 | 1.0 | 2.0 | 4 | 1.0 | -0.5 | 3.5 | 0 | 16 | 16 | 2.47 | 16 |
| studytime | 1 | 1.0 | 2.0 | 2.0 | 4 | 1.0 | -0.5 | 3.5 | 0 | 35 | 35 | 5.39 | 0 |
| failures | 0 | 0.0 | 0.0 | 0.0 | 3 | 0.0 | 0.0 | 0.0 | 0 | 100 | 100 | 15.41 | 14 |
| famrel | 1 | 4.0 | 4.0 | 5.0 | 5 | 1.0 | 2.5 | 6.5 | 51 | 0 | 51 | 7.86 | 22 |
| freetime | 1 | 3.0 | 3.0 | 4.0 | 5 | 1.0 | 1.5 | 5.5 | 45 | 0 | 45 | 6.93 | 0 |
| goout | 1 | 2.0 | 3.0 | 4.0 | 5 | 2.0 | -1.0 | 7.0 | 0 | 0 | 0 | 0.0 | 0 |
| Dalc | 1 | 1.0 | 1.0 | 2.0 | 5 | 1.0 | -0.5 | 3.5 | 0 | 34 | 34 | 5.24 | 17 |
| Walc | 1 | 1.0 | 2.0 | 3.0 | 5 | 2.0 | -2.0 | 6.0 | 0 | 0 | 0 | 0.0 | 0 |
| health | 1 | 2.0 | 4.0 | 5.0 | 5 | 3.0 | -2.5 | 9.5 | 0 | 0 | 0 | 0.0 | 0 |
| absences | 0 | 0.0 | 2.0 | 6.0 | 32 | 6.0 | -9.0 | 15.0 | 0 | 21 | 21 | 3.24 | 11 |
| G1 | 0 | 10.0 | 11.0 | 13.0 | 19 | 3.0 | 5.5 | 17.5 | 8 | 8 | 16 | 2.47 | 1 |
| G2 | 0 | 10.0 | 11.0 | 13.0 | 19 | 3.0 | 5.5 | 17.5 | 10 | 15 | 25 | 3.85 | 7 |
| G3 | 0 | 10.0 | 12.0 | 14.0 | 19 | 4.0 | 4.0 | 20.0 | 16 | 0 | 16 | 2.47 | 16 |

---

## 3. Exploratory Findings & Visualization Interpretations

### 3.1 Subject-Wise Grade Distributions (`01_grade_distributions.png`)
- **Mathematics (`G3`):** Mean = `10.42`, SD = `4.58`, Median = `11.0`, Pass Rate (`G3 >= 10`) = `67.09%`, Zero grades (`G3 = 0`) = `38` (of which `13` also had `G2 = 0` and `38` scored `G1 > 0`).
- **Portuguese (`G3`):** Mean = `11.91`, SD = `3.23`, Median = `12.0`, Pass Rate (`G3 >= 10`) = `84.59%`, Zero grades (`G3 = 0`) = `15` (of which `7` also had `G2 = 0` and `15` scored `G1 > 0`).
- **Interpretation:** Portuguese exhibits higher average performance and a substantially higher pass rate than Mathematics, whereas Mathematics has wider dispersion and a notable spike at `G3 = 0`.

### 3.2 Gender & Age Distributions (`02_gender_age_distributions.png`)
- **Mathematics — Sex:** `F` (n=208, mean=9.97, median=10.0, pass=63.94%) vs `M` (n=187, mean=10.91, median=11.0, pass=70.59%); Mann-Whitney U p-value = `0.0407`.
- **Mathematics — Age:** Spearman rho = `-0.1734` (p = `0.0005`), Pearson r = `-0.1616` (p = `0.0013`).
- **Portuguese — Sex:** `F` (n=383, mean=12.25, median=12.0, pass=86.95%) vs `M` (n=266, mean=11.41, median=11.0, pass=81.2%); Mann-Whitney U p-value = `0.0006`.
- **Portuguese — Age:** Spearman rho = `-0.0663` (p = `0.0916`), Pearson r = `-0.1065` (p = `0.0066`).
- **Interpretation:** Older students tend to score lower on average, partly reflecting grade retention (prior failures) rather than age itself causing lower achievement.

### 3.3 Study Time vs Final Grades (`03_studytime_vs_grades.png`)
- **Mathematics:** Mean G3 by level: level 1=10.05 (n=105), level 2=10.17 (n=198), level 3=11.4 (n=65), level 4=11.26 (n=27); Spearman rho = `0.1052` (p = `0.0367`), Kruskal-Wallis p = `0.0556`.
- **Portuguese:** Mean G3 by level: level 1=10.84 (n=212), level 2=12.09 (n=305), level 3=13.23 (n=97), level 4=13.06 (n=35); Spearman rho = `0.2747` (p = `0.0000`), Kruskal-Wallis p = `0.0000`.

### 3.4 Absences vs Final Grades (`04_absences_vs_grades.png`)
- **Mathematics:** All rows Spearman rho = `0.0177` (p = `0.7254`), Pearson r = `0.0342`; excluding `G3 = 0`: Spearman rho = `-0.2442` (p = `0.0000`). Mean absences for `G3 = 0` students = `0.0` vs `6.32` for `G3 > 0`.
- **Portuguese:** All rows Spearman rho = `-0.1585` (p = `0.0000`), Pearson r = `-0.0914`; excluding `G3 = 0`: Spearman rho = `-0.2141` (p = `0.0000`). Mean absences for `G3 = 0` students = `0.0` vs `3.75` for `G3 > 0`.
- **Interpretation Note (`G3 = 0`):** All students with `G3 = 0` have `0` recorded absences; the underlying reason for `G3 = 0` with zero recorded absences is **unknown** from the dataset and must not be interpreted as confirmed dropout or non-attendance.

### 3.5 Previous Failures vs Final Grades (`05_failures_vs_grades.png`)
- **Mathematics:** 0 failures: mean=11.25, pass=75.0% (n=312), 1 failures: mean=8.12, pass=48.0% (n=50), 2 failures: mean=6.24, pass=17.65% (n=17), 3 failures: mean=5.69, pass=25.0% (n=16); Spearman rho = `-0.3612` (p = `1.28e-13`).
- **Portuguese:** 0 failures: mean=12.51, pass=90.71% (n=549), 1 failures: mean=8.64, pass=54.29% (n=70), 2 failures: mean=8.81, pass=50.0% (n=16), 3 failures: mean=8.07, pass=35.71% (n=14); Spearman rho = `-0.4484` (p = `2.05e-33`).

### 3.6 Parental Education vs Student Performance (`06_parental_education_vs_grades.png`)
- **Mathematics:** Mother's education (`Medu`) Spearman rho = `0.225` (p = `0.0000`); Father's education (`Fedu`) Spearman rho = `0.17` (p = `0.0007`).
- **Portuguese:** Mother's education (`Medu`) Spearman rho = `0.2839` (p = `0.0000`); Father's education (`Fedu`) Spearman rho = `0.2346` (p = `0.0000`).

### 3.7 Family Support, School Support & Paid Classes (`07_support_and_paid_vs_grades.png`)
- **Mathematics (`schoolsup`):** `no` (n=344, mean=10.56) vs `yes` (n=51, mean=9.43), Mann-Whitney p = `0.0028`.
- **Mathematics (`famsup`):** `no` (n=153, mean=10.64) vs `yes` (n=242, mean=10.27), Mann-Whitney p = `0.3165`.
- **Mathematics (`paid`):** `no` (n=214, mean=9.99) vs `yes` (n=181, mean=10.92), Mann-Whitney p = `0.2267`.
- **Portuguese (`schoolsup`):** `no` (n=581, mean=11.98) vs `yes` (n=68, mean=11.28), Mann-Whitney p = `0.0261`.
- **Portuguese (`famsup`):** `no` (n=251, mean=11.67) vs `yes` (n=398, mean=12.06), Mann-Whitney p = `0.4549`.
- **Portuguese (`paid`):** `no` (n=610, mean=11.95) vs `yes` (n=39, mean=11.21), Mann-Whitney p = `0.1494`.
- **Correlation vs Causation Note:** Receiving `schoolsup` is associated with *lower* mean grades in both subjects, which reflects **selection / intervention bias** (academically struggling students are more likely to be enrolled in extra school support), not a harmful effect of support.

### 3.8 Internet Access & Extracurricular Activities (`08_internet_activities_vs_grades.png`)
- **Mathematics (`internet`):** `no` (n=66, mean=9.41) vs `yes` (n=329, mean=10.62), Mann-Whitney p = `0.0324`.
- **Mathematics (`activities`):** `no` (n=194, mean=10.34) vs `yes` (n=201, mean=10.49), Mann-Whitney p = `0.6049`.
- **Portuguese (`internet`):** `no` (n=151, mean=11.03) vs `yes` (n=498, mean=12.17), Mann-Whitney p = `0.0001`.
- **Portuguese (`activities`):** `no` (n=334, mean=11.72) vs `yes` (n=315, mean=12.1), Mann-Whitney p = `0.0369`.

### 3.9 Alcohol Consumption vs Academic Performance (`09_alcohol_vs_grades.png`)
- **Mathematics:** `Dalc` Spearman rho = `-0.1209` (p = `0.0162`); `Walc` Spearman rho = `-0.1045` (p = `0.0380`).
- **Portuguese:** `Dalc` Spearman rho = `-0.2084` (p = `0.0000`); `Walc` Spearman rho = `-0.1709` (p = `0.0000`).

### 3.10 Correlation Structure & G1/G2 Influence (`10_correlation_heatmaps.png`, `11_independent_feature_correlations.png`)
- **Mathematics Prior-Grade Dominance:** `G2` vs `G3` Pearson r = `0.9049` (Spearman rho = `0.9571`); `G1` vs `G3` Pearson r = `0.8015` (Spearman rho = `0.878`).
- **Portuguese Prior-Grade Dominance:** `G2` vs `G3` Pearson r = `0.9185` (Spearman rho = `0.9445`); `G1` vs `G3` Pearson r = `0.8264` (Spearman rho = `0.8833`).
- **Why G1 and G2 Are Separated:** Because `G1` and `G2` are earlier term grades from the same school year, they dominate variance in `G3`. Chart 11 isolates the remaining 13 independent numeric features so behavioral, family, and demographic relationships can be evaluated transparently without being masked by prior term grades.

#### Top Independent Numeric Correlations with G3 (Excluding G1 & G2)

##### Mathematics
| feature | pearson_r | pearson_p | spearman_rho | spearman_p |
| --- | --- | --- | --- | --- |
| failures | -0.3604 | 1.4656628247881525e-13 | -0.3612 | 1.2818799782347247e-13 |
| Medu | 0.2171 | 1.3361073236910275e-05 | 0.225 | 6.290448010609438e-06 |
| age | -0.1616 | 0.0012714385457178116 | -0.1734 | 0.0005354721839153024 |
| Fedu | 0.1525 | 0.0023799726323398716 | 0.17 | 0.0006895636032614361 |
| goout | -0.1328 | 0.008229000450140299 | -0.1661 | 0.0009192641404671142 |
| Dalc | -0.0547 | 0.27849147835985993 | -0.1209 | 0.0161751002102809 |

##### Portuguese
| feature | pearson_r | pearson_p | spearman_rho | spearman_p |
| --- | --- | --- | --- | --- |
| failures | -0.3933 | 1.9341532697780614e-25 | -0.4484 | 2.0474600172120225e-33 |
| Medu | 0.2402 | 5.752228899275312e-10 | 0.2839 | 1.6882115741599869e-13 |
| studytime | 0.2498 | 1.0908085906064388e-10 | 0.2747 | 1.060624038270125e-12 |
| Fedu | 0.2118 | 5.116520322561891e-08 | 0.2346 | 1.443697180189801e-09 |
| Dalc | -0.2047 | 1.4320359116837812e-07 | -0.2084 | 8.431899905202901e-08 |
| Walc | -0.1766 | 5.999493279858832e-06 | -0.1709 | 1.2005527057374415e-05 |

---

## 4. Analytical Limitations
- **Observational Cross-Sectional Data:** Correlations and group differences identify associations, not causal effects (e.g., `schoolsup` intervention bias).
- **Self-Reported Lifestyle Metrics:** Variables such as `studytime`, `Dalc`, `Walc`, `famrel`, and `health` are self-reported ordinal scales and may contain social-desirability bias.
- **Sample Scope & Size:** Data come from two Portuguese secondary schools (`GP` and `MS`), with `n = 395` (Math) and `n = 649` (Portuguese), and small cell sizes at extreme levels (e.g., `Medu = 0`, `failures = 3`, `Dalc = 5`).
- **Overlap Between Courses:** While the UCI dataset includes students enrolled in both courses, datasets are analyzed separately here to avoid blind merging and duplicate-student inflation.
