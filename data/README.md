# Data

The analysis expects a single file here:

```
data/dataset.csv
```

It is **not** committed to this repository — it is a large corpus of scraped
social-media (Reddit) posts about mental health, so it is excluded to avoid
redistributing personal text and to keep the repo small.

## Expected schema

The scripts read a CSV with these columns (only a few are used):

| Column | Used? | Notes |
| --- | --- | --- |
| `source` | ✅ | Filtered to `combined_data` |
| `combined_status` | ✅ | Class label: `Depression` or `Normal` |
| `text` | ✅ | The post body |
| `label_task`, `title`, `reddit_severity`, `reddit_severity_ordinal`, `cleansed_target_code`, `cleansed_condition`, `binary_depression_vs_normal`, `binary_depression_vs_other_conditions` | ❌ | Present in the source file but unused |

## How to obtain it

Place your copy of the dataset at `data/dataset.csv`. It originates from a public
Reddit depression dataset (search Kaggle for "reddit depression dataset"). Any
CSV matching the schema above — with `source == "combined_data"` rows labeled
`Depression` / `Normal` — will work.
