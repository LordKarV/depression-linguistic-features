############################################################
# Depression Language Project: Full Analysis + Visual Outputs
############################################################

library(tidyverse)
library(tidytext)
library(tidymodels)
library(glmnet)
library(broom)

############################################################
# 1. Load dataset
############################################################

df <- read_csv("data/dataset.csv")

############################################################
# 2. Clean dataset  
############################################################

clean_df <- df %>%
  filter(
    source == "combined_data",
    combined_status %in% c("Depression", "Normal"),
    !is.na(text)
  ) %>%
  mutate(
    group = combined_status,
    depression = if_else(combined_status == "Depression", 1, 0),
    text_clean = text %>%
      str_to_lower() %>%
      str_replace_all("http\\S+|www\\S+", " ") %>%
      str_replace_all("@\\w+", " ") %>%
      str_replace_all("[^a-z\\s']", " ") %>%
      str_squish(),
    row_id = row_number()
  ) %>%
  filter(text_clean != "") %>%
  distinct(text_clean, .keep_all = TRUE)

############################################################
# 3. Basic data summary
############################################################

class_counts <- clean_df %>%
  count(group)

print(class_counts)

ggplot(class_counts, aes(x = group, y = n, fill = group)) +
  geom_col() +
  labs(
    title = "Class Counts in Final Dataset",
    x = "Group",
    y = "Number of Text Samples"
  ) +
  theme_minimal()

############################################################
# 4. Tokenize text
############################################################

tokens <- clean_df %>%
  select(row_id, group, depression, text_clean) %>%
  unnest_tokens(word, text_clean)

############################################################
# 5. Build linguistic features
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
  inner_join(bing, by = "word") %>%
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

model_df <- clean_df %>%
  select(row_id, group, depression) %>%
  left_join(features, by = "row_id") %>%
  mutate(
    depression = factor(
      depression,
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

############################################################
# 6. Summary statistics table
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
    mean_avg_word_length = round(mean(avg_word_length), 4)
  )

print(summary_table)

############################################################
# 7. Visualizations for presentation
############################################################

# Word count
ggplot(model_df, aes(x = group, y = word_count, fill = group)) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 250)) +
  labs(
    title = "Word Count by Depression Status",
    x = "Group",
    y = "Word Count"
  ) +
  theme_minimal()

# First-person pronoun rate
ggplot(model_df, aes(x = group, y = first_person_rate, fill = group)) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 0.20)) +
  labs(
    title = "First-Person Pronoun Rate by Depression Status",
    x = "Group",
    y = "First-Person Pronoun Rate"
  ) +
  theme_minimal()

# Negative word rate
ggplot(model_df, aes(x = group, y = negative_rate, fill = group)) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 0.20)) +
  labs(
    title = "Negative Word Rate by Depression Status",
    x = "Group",
    y = "Negative Word Rate"
  ) +
  theme_minimal()

# Positive word rate
ggplot(model_df, aes(x = group, y = positive_rate, fill = group)) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 0.20)) +
  labs(
    title = "Positive Word Rate by Depression Status",
    x = "Group",
    y = "Positive Word Rate"
  ) +
  theme_minimal()

# Lexical diversity
ggplot(model_df, aes(x = group, y = lexical_diversity, fill = group)) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 1)) +
  labs(
    title = "Lexical Diversity by Depression Status",
    x = "Group",
    y = "Lexical Diversity"
  ) +
  theme_minimal()

############################################################
# 8. Train/test split
############################################################

set.seed(123)

split <- initial_split(model_df, prop = 0.80, strata = depression)

train <- training(split)
test <- testing(split)

############################################################
# 9. Logistic regression model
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

summary(log_model)

############################################################
# 10. Coefficient / odds ratio table
############################################################

odds_table <- tidy(log_model, exponentiate = TRUE, conf.int = TRUE) %>%
  mutate(
    estimate = round(estimate, 4),
    conf.low = round(conf.low, 4),
    conf.high = round(conf.high, 4),
    p.value = round(p.value, 5)
  )

print(odds_table)

############################################################
# 11. Logistic regression predictions
############################################################

log_preds <- test %>%
  mutate(
    prob_depression = predict(log_model, newdata = test, type = "response"),
    predicted_class = if_else(prob_depression >= 0.5, "depression", "normal"),
    predicted_class = factor(predicted_class, levels = c("normal", "depression"))
  )

############################################################
# 12. Model evaluation
############################################################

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

print(log_accuracy)
print(log_auc)
print(log_confusion)

############################################################
# 13. Confusion matrix visualization
############################################################

autoplot(log_confusion, type = "heatmap") +
  labs(
    title = "Confusion Matrix: Logistic Regression"
  ) +
  theme_minimal()

############################################################
# 14. ROC curve visualization
############################################################

roc_curve(log_preds, truth = depression, prob_depression, event_level = "second") %>%
  autoplot() +
  labs(
    title = "ROC Curve: Logistic Regression"
  ) +
  theme_minimal()

############################################################
# 15. Lasso logistic regression
############################################################

set.seed(123)

folds <- vfold_cv(train, v = 5, strata = depression)

recipe_lasso <- recipe(depression ~ ., data = train) %>%
  update_role(group, new_role = "id") %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())

lasso_spec <- logistic_reg(
  penalty = tune(),
  mixture = 1
) %>%
  set_engine("glmnet") %>%
  set_mode("classification")

lasso_workflow <- workflow() %>%
  add_recipe(recipe_lasso) %>%
  add_model(lasso_spec)

penalty_grid <- grid_regular(
  penalty(),
  levels = 20
)

set.seed(123)

lasso_tuned <- tune_grid(
  lasso_workflow,
  resamples = folds,
  grid = penalty_grid,
  metrics = metric_set(accuracy, roc_auc)
)

lasso_metrics <- collect_metrics(lasso_tuned)

print(lasso_metrics)

############################################################
# 16. Tune plot for lasso
############################################################

lasso_metrics %>%
  filter(.metric == "roc_auc") %>%
  ggplot(aes(x = penalty, y = mean)) +
  geom_line() +
  geom_point() +
  scale_x_log10() +
  labs(
    title = "Lasso Tuning: Penalty vs ROC AUC",
    x = "Penalty",
    y = "Mean ROC AUC"
  ) +
  theme_minimal()

############################################################
# 17. Final lasso model
############################################################

best_lasso <- select_best(lasso_tuned, metric = "roc_auc")

final_lasso_workflow <- finalize_workflow(
  lasso_workflow,
  best_lasso
)

final_lasso_fit <- fit(
  final_lasso_workflow,
  data = train
)

lasso_preds <- predict(final_lasso_fit, test, type = "prob") %>%
  bind_cols(predict(final_lasso_fit, test)) %>%
  bind_cols(test %>% select(depression))

lasso_accuracy <- accuracy(
  lasso_preds,
  truth = depression,
  estimate = .pred_class
)

lasso_auc <- roc_auc(
  lasso_preds,
  truth = depression,
  .pred_depression
)

lasso_confusion <- conf_mat(
  lasso_preds,
  truth = depression,
  estimate = .pred_class
)

print(lasso_accuracy)
print(lasso_auc)
print(lasso_confusion)

############################################################
# 18. Save important tables
############################################################

write_csv(summary_table, "summary_table.csv")
write_csv(odds_table, "logistic_odds_ratios.csv")

############################################################
# 19. Save plots as image files
############################################################

ggsave("class_counts.png", width = 7, height = 5)

ggplot(model_df, aes(x = group, y = negative_rate, fill = group)) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 0.20)) +
  labs(
    title = "Negative Word Rate by Depression Status",
    x = "Group",
    y = "Negative Word Rate"
  ) +
  theme_minimal()

ggsave("negative_rate_boxplot.png", width = 7, height = 5)

ggplot(model_df, aes(x = group, y = first_person_rate, fill = group)) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 0.20)) +
  labs(
    title = "First-Person Pronoun Rate by Depression Status",
    x = "Group",
    y = "First-Person Pronoun Rate"
  ) +
  theme_minimal()

ggsave("first_person_rate_boxplot.png", width = 7, height = 5)

ggplot(model_df, aes(x = group, y = lexical_diversity, fill = group)) +
  geom_boxplot(outlier.alpha = 0.2) +
  coord_cartesian(ylim = c(0, 1)) +
  labs(
    title = "Lexical Diversity by Depression Status",
    x = "Group",
    y = "Lexical Diversity"
  ) +
  theme_minimal()

ggsave("lexical_diversity_boxplot.png", width = 7, height = 5)

############################################################
# End of script
############################################################