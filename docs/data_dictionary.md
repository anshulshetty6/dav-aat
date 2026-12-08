# Data Dictionary — UCI Student Performance Dataset

This dictionary documents all **33 attributes** present in both `student-mat.csv` (Mathematics, 395 rows) and `student-por.csv` (Portuguese, 649 rows).

> **Source:** P. Cortez and A. Silva, *Using Data Mining to Predict Secondary School Student Performance*, UCI Machine Learning Repository.

---

## Attribute Reference (All 33 Parameters)

| # | Column | Data Type | Category | Description | Valid Values / Scale |
| ---: | :--- | :--- | :--- | :--- | :--- |
| 1 | `school` | `string` (nominal) | Demographic | Student's school | `GP` = Gabriel Pereira, `MS` = Mousinho da Silveira |
| 2 | `sex` | `string` (binary) | Demographic | Student's sex | `F` = female, `M` = male |
| 3 | `age` | `int64` (numeric) | Demographic | Student's age in years | Integer from `15` to `22` |
| 4 | `address` | `string` (binary) | Demographic | Student's home address type | `U` = urban, `R` = rural |
| 5 | `famsize` | `string` (binary) | Family | Family size | `LE3` = less or equal to 3, `GT3` = greater than 3 |
| 6 | `Pstatus` | `string` (binary) | Family | Parent's cohabitation status | `T` = living together, `A` = apart |
| 7 | `Medu` | `int64` (ordinal) | Family | Mother's education level | `0` = none, `1` = primary (4th grade), `2` = 5th–9th grade, `3` = secondary education, `4` = higher education |
| 8 | `Fedu` | `int64` (ordinal) | Family | Father's education level | `0` = none, `1` = primary (4th grade), `2` = 5th–9th grade, `3` = secondary education, `4` = higher education |
| 9 | `Mjob` | `string` (nominal) | Family | Mother's job | `teacher`, `health` (healthcare related), `services` (civil services e.g. admin/police), `at_home`, `other` |
| 10 | `Fjob` | `string` (nominal) | Family | Father's job | `teacher`, `health`, `services`, `at_home`, `other` |
| 11 | `reason` | `string` (nominal) | Academic | Reason to choose this school | `home` (close to home), `reputation` (school reputation), `course` (course preference), `other` |
| 12 | `guardian` | `string` (nominal) | Family | Student's primary guardian | `mother`, `father`, `other` |
| 13 | `traveltime` | `int64` (ordinal) | Lifestyle | Home-to-school travel time | `1` = < 15 min, `2` = 15–30 min, `3` = 30 min–1 hr, `4` = > 1 hour |
| 14 | `studytime` | `int64` (ordinal) | Academic | Weekly study time | `1` = < 2 hours, `2` = 2–5 hours, `3` = 5–10 hours, `4` = > 10 hours |
| 15 | `failures` | `int64` (numeric) | Academic | Number of past class failures | `n` if `1 <= n < 3`, else `4` (observed `0`–`3` in both files) |
| 16 | `schoolsup` | `string` (binary) | Support | Extra educational support from school | `yes`, `no` |
| 17 | `famsup` | `string` (binary) | Support | Family educational support | `yes`, `no` |
| 18 | `paid` | `string` (binary) | Support | Extra paid classes within the course subject | `yes`, `no` |
| 19 | `activities` | `string` (binary) | Lifestyle | Extra-curricular activities | `yes`, `no` |
| 20 | `nursery` | `string` (binary) | Demographic | Attended nursery school | `yes`, `no` |
| 21 | `higher` | `string` (binary) | Academic | Wants to take higher education | `yes`, `no` |
| 22 | `internet` | `string` (binary) | Lifestyle | Internet access at home | `yes`, `no` |
| 23 | `romantic` | `string` (binary) | Lifestyle | In a romantic relationship | `yes`, `no` |
| 24 | `famrel` | `int64` (ordinal) | Family | Quality of family relationships | `1` = very bad to `5` = excellent |
| 25 | `freetime` | `int64` (ordinal) | Lifestyle | Free time after school | `1` = very low to `5` = very high |
| 26 | `goout` | `int64` (ordinal) | Lifestyle | Going out with friends | `1` = very low to `5` = very high |
| 27 | `Dalc` | `int64` (ordinal) | Lifestyle | Workday alcohol consumption | `1` = very low to `5` = very high |
| 28 | `Walc` | `int64` (ordinal) | Lifestyle | Weekend alcohol consumption | `1` = very low to `5` = very high |
| 29 | `health` | `int64` (ordinal) | Lifestyle | Current health status | `1` = very bad to `5` = very good |
| 30 | `absences` | `int64` (numeric) | Academic | Number of school absences | Integer from `0` to `93` (observed max `75` Math, `32` Portuguese) |
| 31 | `G1` | `int64` (numeric) | Grade | First period grade | Integer from `0` to `20` |
| 32 | `G2` | `int64` (numeric) | Grade | Second period grade | Integer from `0` to `20` |
| 33 | `G3` | `int64` (numeric) | Grade (Target) | Final grade | Integer from `0` to `20` (`>= 10` indicates passing) |

---

## Analytical Notes

- **Target Variable (`G3`):** In the Portuguese secondary grading system (0–20 scale), scores of `10` or above represent a passing grade (`Pass`), while `< 10` represents `Fail`.
- **Prior Period Grades (`G1`, `G2`):** `G1` and `G2` are strongly autocorrelated with `G3` because they measure earlier terms of the same academic year. When investigating independent demographic, family, and lifestyle relationships with final performance, `G1` and `G2` must be evaluated separately or excluded so they do not mask the underlying behavioral factors.
- **Zero Final Grades (`G3 = 0`):** All records with `G3 = 0` (`38` in Mathematics, `15` in Portuguese) also have `0` recorded absences and `G1 > 0`. The reason for `G3 = 0` with zero recorded absences is **unknown** in the dataset and must not be assumed to represent confirmed dropout or non-attendance.
