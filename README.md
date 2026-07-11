# Predicting Depression from Linguistic Features

An R analysis that predicts whether a text post comes from someone in the
**Depression** vs. **Normal** group, using only *linguistic style* features —
pronoun usage, sentiment word rates, lexical diversity, and post length — rather
than the raw words themselves.

The project cleans a large corpus of social-media posts, engineers interpretable
features, compares the two groups, and fits two classifiers (plain logistic
regression and a Lasso-regularized logistic regression) with full evaluation
(accuracy, ROC AUC, confusion matrix).

## Features engineered

Each post is reduced to a small set of interpretable features:

| Feature | Definition |
| --- | --- |
| `word_count` | Total number of words in the post |
| `first_person_rate` | First-person pronouns (`i, me, my, ...`) ÷ total words |
| `second_person_rate` | Second-person pronouns (`you, your, ...`) ÷ total words |
| `negative_rate` | Negative sentiment words ÷ total words (Bing lexicon) |
| `positive_rate` | Positive sentiment words ÷ total words (Bing lexicon) |
| `lexical_diversity` | Unique words ÷ total words |
| `avg_word_length` | Average characters per word |

## Repository layout

```
.
├── R/
│   ├── 01_analysis.R          # Core pipeline: clean → features → logistic + Lasso, with plots
│   ├── 02_generate_outputs.R  # Regenerates every table/figure for the write-up (uses gt)
│   └── 03_dashboard.R         # Small Shiny app: interactive word-count explorer
├── data/
│   └── README.md              # How to obtain dataset.csv (data itself is not committed)
├── figures/                   # Selected output figures (for this README)
├── .gitignore
└── README.md
```

`data/dataset.csv` is **not** included — see [`data/README.md`](data/README.md).

## Getting started

**1. Install R (≥ 4.1) and the required packages:**

```r
install.packages(c(
  "tidyverse", "tidytext", "tidymodels", "glmnet",
  "broom", "gt", "webshot2", "shiny"
))
```

**2. Add the dataset** at `data/dataset.csv` (see [`data/README.md`](data/README.md)).

**3. Run from the repository root** (scripts use paths relative to it):

```bash
Rscript R/01_analysis.R          # core analysis + model, writes plots/tables
Rscript R/02_generate_outputs.R  # full set of tables & figures for the report
Rscript -e 'shiny::runApp("R/03_dashboard.R")'   # launch the dashboard
```

Generated `.png` / `.csv` outputs are written to the working directory and are
git-ignored.

## Method

1. **Filter** to the `combined_data` source and the `Depression` / `Normal`
   labels; drop empty and duplicate posts.
2. **Clean** text: lowercase, strip URLs/mentions/punctuation, collapse
   whitespace.
3. **Tokenize** and build the linguistic features above.
4. **Split** 80/20, stratified by class (`set.seed(123)`).
5. **Model:**
   - Logistic regression on all seven features → odds ratios + significance.
   - Lasso logistic regression (`glmnet`, 5-fold CV over 20 penalties) to check
     which features survive regularization.
6. **Evaluate:** accuracy, ROC AUC, confusion matrix, and Type I / Type II error
   breakdown.

## Selected figures

| Class balance | First-person pronoun rate | Negative word rate |
| --- | --- | --- |
| ![Class counts](figures/class_counts.png) | ![First-person rate](figures/first_person_rate_boxplot.png) | ![Negative rate](figures/negative_rate_boxplot.png) |

## Ethical note

This project analyzes posts about mental health. The underlying dataset is not
redistributed here, results are aggregate/statistical, and nothing in this repo
is a diagnostic tool — it is an educational modeling exercise only.
