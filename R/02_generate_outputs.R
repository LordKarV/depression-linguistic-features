############################################################
# FINAL PROJECT: Generate All Tables, Figures, and Model Outputs
# Project: Predicting Depression from Linguistic Features
############################################################

############################################################
# 0. Install packages if needed
############################################################

packages <- c(
  "tidyverse",
  "tidytext",
  "tidymodels",
  "broom",
  "gt",
  "webshot2"
)

installed_packages <- rownames(installed.packages())

for (pkg in packages) {
  if (!(pkg %in% installed_packages)) {
    install.packages(pkg)
  }
}

############################################################
# 1. Load packages
############################################################

library(tidyverse)
library(tidytext)
library(tidymodels)
library(broom)
library(gt)
library(webshot2)

############################################################
# 2. Load dataset
############################################################

df <- read_csv("data/dataset.csv")

############################################################
# 3. Clean dataset
############################################################

clean_df <- df %>%
  filter(
    source == "combined_data",
    combined_status %in% c("Depression", "Normal"),
    !is.na(text)
  ) %>%
  mutate(
    group = combined_status,
    depression_numeric = if_else(combined_status == "Depression", 1, 0),
    text_clean = text %>%
      str_to_lower() %>%
      str_replace_all("http\\S+|www\\S+", " ") %>%
      str_replace_all("@\\w+", " ") %>%
      str_replace_all("[^a-z\\s']", " ") %>%
      str_squish()
  ) %>%
  filter(text_clean != "") %>%
  distinct(text_clean, .keep_all = TRUE) %>%
  mutate(row_id = row_number())

############################################################
# 4. Dataset balance table and figure
############################################################

balance_table <- clean_df %>%
  count(group) %>%
  mutate(
    percent = round(100 * n / sum(n), 2)
  )

write_csv(balance_table, "Table1_dataset_balance.csv")

balance_table %>%
  gt() %>%
  tab_header(
    title = "Table 1. Final Dataset Class Balance"
  ) %>%
  cols_label(
    group = "Group",
    n = "Number of Posts",
    percent = "Percent"
  ) %>%
  fmt_number(
    columns = percent,
    decimals = 2
  ) %>%
  gtsave("Table1_dataset_balance.png")

fig1 <- ggplot(balance_table, aes(x = group, y = percent, fill = group)) +
  geom_col() +
  geom_text(aes(label = paste0(percent, "%")), vjust = -0.5) +
  labs(
    title = "Final Dataset Class Balance",
    x = "Group",
    y = "Percent of Dataset"
  ) +
  theme_minimal()

ggsave("Figure1_dataset_balance.png", fig1, width = 7, height = 5)

############################################################
# 5. Tokenize text
############################################################

tokens <- clean_df %>%
  select(row_id, group, depression_numeric, text_clean) %>%
  unnest_tokens(word, text_clean)

############################################################
# 6. Feature definitions table
############################################################

feature_definitions <- tibble(
  feature = c(
    "word_count",
    "first_person_rate",
    "second_person_rate",
    "negative_rate",
    "positive_rate",
    "lexical_diversity",
    "avg_word_length"
  ),
  definition = c(
    "Total number of words in the post",
    "First-person pronouns divided by total words",
    "Second-person pronouns divided by total words",
    "Negative sentiment words divided by total words",
    "Positive sentiment words divided by total words",
    "Unique words divided by total words",
    "Average number of characters per word"
  )
)

write_csv(feature_definitions, "Table2_feature_definitions.csv")

feature_definitions %>%
  gt() %>%
  tab_header(
    title = "Table 2. Linguistic Features Used in the Model"
  ) %>%
  cols_label(
    feature = "Feature",
    definition = "Definition"
  ) %>%
  gtsave("Table2_feature_definitions.png")

############################################################
# 7. Create linguistic features
############################################################

word_counts <- tokens %>%
  count(row_id, name = "word_count")

first_person_words <- c("i", "me", "my", "mine", "myself")

second_person_words <- c("you", "your", "yours", "yourself", "yourselves")

first_person <- tokens %>%
  filter(word %in% first_person_words) %>%
  count(row_id, name = "first_person_count")

second_person <- tokens %>%
  filter(word %in% second_person_words) %>%
  count(row_id, name = "second_person_count")

bing <- get_sentiments("bing")

sentiment_counts <- tokens %>%
  inner_join(bing, by = "word", relationship = "many-to-many") %>%
  count(row_id, sentiment) %>%
  pivot_wider(
    names_from = sentiment,
    values_from = n,
    values_fill = 0
  )

diversity <- tokens %>%
  group_by(row_id) %>%
  summarise(
    unique_words = n_distinct(word),
    avg_word_length = mean(nchar(word)),
    .groups = "drop"
  )

features <- word_counts %>%
  left_join(first_person, by = "row_id") %>%
  left_join(second_person, by = "row_id") %>%
  left_join(sentiment_counts, by = "row_id") %>%
  left_join(diversity, by = "row_id") %>%
  mutate(
    first_person_count = replace_na(first_person_count, 0),
    second_person_count = replace_na(second_person_count, 0),
    negative = replace_na(negative, 0),
    positive = replace_na(positive, 0),
    first_person_rate = first_person_count / word_count,
    second_person_rate = second_person_count / word_count,
    negative_rate = negative / word_count,
    positive_rate = positive / word_count,
    lexical_diversity = unique_words / word_count
  )

############################################################
# 8. Final modeling dataset
############################################################

model_df <- clean_df %>%
  select(row_id, group, depression_numeric) %>%
  left_join(features, by = "row_id") %>%
  mutate(
    depression = factor(
      depression_numeric,
      levels = c(0, 1),
      labels = c("normal", "depression")
    )
  ) %>%
  select(
    group,
    depression,
    word_count,
    lexical_diversity,
    avg_word_length,
    first_person_rate,
    second_person_rate,
    negative_rate,
    positive_rate
  ) %>%
  drop_na()

write_csv(model_df, "clean_modeling_dataset.csv")

############################################################
# 9. Correlation: word count and lexical diversity
############################################################

cor_word_lex <- cor(
  model_df$word_count,
  model_df$lexical_diversity,
  use = "complete.obs"
)

cor_table <- tibble(
  variable_1 = "word_count",
  variable_2 = "lexical_diversity",
  correlation = round(cor_word_lex, 4)
)

write_csv(cor_table, "Table3_word_count_lexical_diversity_correlation.csv")

cor_table %>%
  gt() %>%
  tab_header(
    title = "Table 3. Correlation Between Word Count and Lexical Diversity"
  ) %>%
  cols_label(
    variable_1 = "Variable 1",
    variable_2 = "Variable 2",
    correlation = "Correlation"
  ) %>%
  fmt_number(
    columns = correlation,
    decimals = 4
  ) %>%
  gtsave("Table3_word_count_lexical_diversity_correlation.png")

fig2 <- ggplot(
  model_df,
  aes(x = word_count, y = lexical_diversity, color = group)
) +
  geom_point(alpha = 0.15) +
  geom_smooth(method = "lm", se = TRUE) +
  scale_x_log10() +
  labs(
    title = "Relationship Between Word Count and Lexical Diversity",
    subtitle = paste("Correlation =", round(cor_word_lex, 3)),
    x = "Word Count (log scale)",
    y = "Lexical Diversity"
  ) +
  theme_minimal()

ggsave("Figure2_word_count_vs_lexical_diversity.png", fig2, width = 7, height = 5)

############################################################
# 10. Summary statistics by group
############################################################

summary_table <- model_df %>%
  group_by(group) %>%
  summarise(
    n = n(),
    mean_word_count = round(mean(word_count), 3),
    mean_first_person_rate = round(mean(first_person_rate), 4),
    mean_second_person_rate = round(mean(second_person_rate), 4),
    mean_negative_rate = round(mean(negative_rate), 4),
    mean_positive_rate = round(mean(positive_rate), 4),
    mean_lexical_diversity = round(mean(lexical_diversity), 4),
    mean_avg_word_length = round(mean(avg_word_length), 4),
    .groups = "drop"
  )

write_csv(summary_table, "Table4_summary_statistics_by_group.csv")

summary_table %>%
  gt() %>%
  tab_header(
    title = "Table 4. Summary Statistics by Group"
  ) %>%
  cols_label(
    group = "Group",
    n = "N",
    mean_word_count = "Mean Word Count",
    mean_first_person_rate = "First-Person Rate",
    mean_second_person_rate = "Second-Person Rate",
    mean_negative_rate = "Negative Word Rate",
    mean_positive_rate = "Positive Word Rate",
    mean_lexical_diversity = "Lexical Diversity",
    mean_avg_word_length = "Avg. Word Length"
  ) %>%
  fmt_number(
    columns = where(is.numeric),
    decimals = 3
  ) %>%
  gtsave("Table4_summary_statistics_by_group.png")

############################################################
# 11. Boxplots for key features
############################################################

fig3 <- ggplot(
  model_df,
  aes(x = group, y = first_person_rate, fill = group)
) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 0.20)) +
  labs(
    title = "First-Person Pronoun Rate by Depression Status",
    x = "Group",
    y = "First-Person Pronoun Rate"
  ) +
  theme_minimal()

ggsave("Figure3_first_person_rate_boxplot.png", fig3, width = 7, height = 5)

fig4 <- ggplot(
  model_df,
  aes(x = group, y = negative_rate, fill = group)
) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 0.20)) +
  labs(
    title = "Negative Word Rate by Depression Status",
    x = "Group",
    y = "Negative Word Rate"
  ) +
  theme_minimal()

ggsave("Figure4_negative_rate_boxplot.png", fig4, width = 7, height = 5)

fig5 <- ggplot(
  model_df,
  aes(x = group, y = lexical_diversity, fill = group)
) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 1)) +
  labs(
    title = "Lexical Diversity by Depression Status",
    x = "Group",
    y = "Lexical Diversity"
  ) +
  theme_minimal()

ggsave("Figure5_lexical_diversity_boxplot.png", fig5, width = 7, height = 5)

fig6 <- ggplot(
  model_df,
  aes(x = group, y = word_count, fill = group)
) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 250)) +
  labs(
    title = "Word Count by Depression Status",
    x = "Group",
    y = "Word Count"
  ) +
  theme_minimal()

ggsave("Figure6_word_count_boxplot.png", fig6, width = 7, height = 5)

############################################################
# 12. Optional: Direct mental-health keyword rates
############################################################

risk_words <- c(
  "depressed",
  "depression",
  "suicide",
  "suicidal",
  "kill",
  "hopeless",
  "worthless"
)

keyword_table <- tokens %>%
  mutate(is_risk_word = word %in% risk_words) %>%
  group_by(group) %>%
  summarise(
    total_words = n(),
    risk_word_count = sum(is_risk_word),
    risk_word_rate = round(risk_word_count / total_words, 5),
    .groups = "drop"
  )

write_csv(keyword_table, "Optional_risk_keyword_rates.csv")

keyword_table %>%
  gt() %>%
  tab_header(
    title = "Optional Table. Direct Mental-Health Keyword Rates"
  ) %>%
  cols_label(
    group = "Group",
    total_words = "Total Words",
    risk_word_count = "Risk Keyword Count",
    risk_word_rate = "Risk Keyword Rate"
  ) %>%
  gtsave("Optional_risk_keyword_rates.png")

fig_keyword <- ggplot(
  keyword_table,
  aes(x = group, y = risk_word_rate, fill = group)
) +
  geom_col() +
  labs(
    title = "Rate of Direct Mental Health Keywords by Group",
    x = "Group",
    y = "Risk Keyword Rate"
  ) +
  theme_minimal()

ggsave("Optional_risk_keyword_rate.png", fig_keyword, width = 7, height = 5)

############################################################
# 13. Train/test split
############################################################

set.seed(123)

split <- initial_split(model_df, prop = 0.80, strata = depression)

train <- training(split)
test <- testing(split)

############################################################
# 14. Logistic regression model
############################################################

log_model <- glm(
  depression ~ word_count +
    lexical_diversity +
    avg_word_length +
    first_person_rate +
    second_person_rate +
    negative_rate +
    positive_rate,
  data = train,
  family = binomial
)

############################################################
# 15. Logistic regression results table
############################################################

regression_table <- tidy(log_model) %>%
  mutate(
    odds_ratio = exp(estimate),
    coefficient = round(estimate, 4),
    odds_ratio = round(odds_ratio, 4),
    p_value = round(p.value, 5),
    significant = case_when(
      p.value < 0.001 ~ "***",
      p.value < 0.01 ~ "**",
      p.value < 0.05 ~ "*",
      p.value < 0.10 ~ ".",
      TRUE ~ ""
    )
  ) %>%
  select(
    predictor = term,
    coefficient,
    odds_ratio,
    p_value,
    significant
  ) %>%
  mutate(
    predictor = recode(
      predictor,
      "(Intercept)" = "Intercept",
      "word_count" = "Word count",
      "lexical_diversity" = "Lexical diversity",
      "avg_word_length" = "Average word length",
      "first_person_rate" = "First-person pronoun rate",
      "second_person_rate" = "Second-person pronoun rate",
      "negative_rate" = "Negative word rate",
      "positive_rate" = "Positive word rate"
    )
  )

write_csv(regression_table, "Table5_logistic_regression_results.csv")

regression_table %>%
  gt() %>%
  tab_header(
    title = "Table 5. Logistic Regression Results"
  ) %>%
  cols_label(
    predictor = "Predictor",
    coefficient = "Coefficient",
    odds_ratio = "Odds Ratio",
    p_value = "p-value",
    significant = "Sig."
  ) %>%
  fmt_number(
    columns = c(coefficient, odds_ratio, p_value),
    decimals = 4
  ) %>%
  gtsave("Table5_logistic_regression_results.png")

############################################################
# 16. Predictions and model performance
############################################################

log_preds <- test %>%
  mutate(
    prob_depression = predict(log_model, newdata = test, type = "response"),
    predicted_class = if_else(prob_depression >= 0.5, "depression", "normal"),
    predicted_class = factor(
      predicted_class,
      levels = c("normal", "depression")
    )
  )

log_accuracy <- accuracy(
  log_preds,
  truth = depression,
  estimate = predicted_class
)

log_auc <- roc_auc(
  log_preds,
  truth = depression,
  prob_depression,
  event_level = "second"
)

log_confusion <- conf_mat(
  log_preds,
  truth = depression,
  estimate = predicted_class
)

performance_table <- tibble(
  metric = c("Accuracy", "ROC AUC"),
  value = c(
    round(log_accuracy$.estimate, 3),
    round(log_auc$.estimate, 3)
  )
)

write_csv(performance_table, "Table6_model_performance.csv")

performance_table %>%
  gt() %>%
  tab_header(
    title = "Table 6. Model Performance"
  ) %>%
  cols_label(
    metric = "Metric",
    value = "Value"
  ) %>%
  fmt_number(
    columns = value,
    decimals = 3
  ) %>%
  gtsave("Table6_model_performance.png")

############################################################
# 17. Confusion matrix and error types
############################################################

confusion_matrix_clean <- tibble(
  Prediction = c("Normal", "Depression"),
  `True Normal` = c(
    log_confusion$table["normal", "normal"],
    log_confusion$table["depression", "normal"]
  ),
  `True Depression` = c(
    log_confusion$table["normal", "depression"],
    log_confusion$table["depression", "depression"]
  )
)

write_csv(confusion_matrix_clean, "Table7_confusion_matrix.csv")

confusion_matrix_clean %>%
  gt() %>%
  tab_header(
    title = "Table 7. Confusion Matrix"
  ) %>%
  gtsave("Table7_confusion_matrix.png")

false_positive <- log_confusion$table["depression", "normal"]
false_negative <- log_confusion$table["normal", "depression"]

error_table <- tibble(
  error_type = c(
    "Type I Error / False Positive",
    "Type II Error / False Negative"
  ),
  meaning = c(
    "Normal post predicted as Depression",
    "Depression post predicted as Normal"
  ),
  count = c(false_positive, false_negative)
)

write_csv(error_table, "Table8_type1_type2_errors.csv")

error_table %>%
  gt() %>%
  tab_header(
    title = "Table 8. Type I and Type II Errors"
  ) %>%
  cols_label(
    error_type = "Error Type",
    meaning = "Meaning",
    count = "Count"
  ) %>%
  gtsave("Table8_type1_type2_errors.png")

############################################################
# 18. Optional ROC curve and confusion heatmap
############################################################

roc_plot <- roc_curve(
  log_preds,
  truth = depression,
  prob_depression,
  event_level = "second"
) %>%
  autoplot() +
  labs(
    title = "ROC Curve: Logistic Regression"
  ) +
  theme_minimal()

ggsave("Optional_ROC_curve.png", roc_plot, width = 7, height = 5)

confusion_heatmap <- autoplot(log_confusion, type = "heatmap") +
  labs(
    title = "Confusion Matrix Heatmap"
  ) +
  theme_minimal()

ggsave("Optional_confusion_matrix_heatmap.png", confusion_heatmap, width = 7, height = 5)

############################################################
# 19. Print final message
############################################################

cat("\nAll outputs generated successfully!\n")
cat("Check your folder for PNG table images, PNG figures, and CSV backups.\n")