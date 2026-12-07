# ============================================================
#   Choose Your Own: The Missing Bicycle Problem
#   
#   Name: Jonathan D. Lumé
#   HarvardX
#   PH125.8x: Data Science: Capstone
#   Professor Rafael Irizarry
#   
#   Date: December 7, 2026
#   Predict whether an hour has unusually high bicycle-sharing
#   demand using public hourly bike-sharing data.
#
#   | Section	|                   Content
#   | 0			| Reproducibility and package setup
#   | 1			| Create folders and download public data automatically
#   | 2			| Inspect the raw data
#   | 3			| Clean data and create useful variables
#   | 4			| Descriptive statistics and exploratory data analysis
#   | 5			| Aggregate data and estimate a difference between groups
#   | 6			| Central Limit Theorem demonstration
#   | 7			| Create the prediction target and chronological split
#   | 8			| Specify predictors and avoid target leakage
#   | 9			| Time-aware cross-validation
#   | 10      	| Fit the baseline logistic regression model
#   | 11      	| Fit a random forest comparison model
#   | 12      	| Predict on the untouched chronological test period
#   | 13      	| Evaluate model performance
#   | 14      	| Examine random forest variable importance
#   | 15      	| Save test-period predictions and fitted models
#   | 16      	| Final console summary
#   
# ============================================================

# ============================================================
#   BEGIN
# ============================================================

# ------------------------------------------------------------
# 0. Reproducibility and package setup
# ------------------------------------------------------------

set.seed(2026)                 # Reproducibility. Fixes the random-number sequence for simulations and model fitting.

required_packages <- c(       # Vectors. Creates a character vector containing package names.
  "tidyverse",                # Data wrangling and visualization tools, including dplyr, tidyr, readr, and ggplot2.
  "lubridate",                # Tools for working with dates and times.
  "caret",                    # Machine-learning training, tuning, and cross-validation.
  "pROC",                     # ROC curves and area-under-the-curve evaluation.
  "randomForest"              # Random forest classification.
)

missing_packages <- required_packages[  # Indexing and logical subsetting. Keeps only packages that are not installed.
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE) # Applies a test to each vector element and returns TRUE when a package is missing.
]

if (length(missing_packages) > 0) {     # Conditional logic and vector length.
  install.packages(                     # Installing R packages needed to run the analysis.
    missing_packages,                   # Passes the vector of missing package names to install.packages().
    repos = "https://cloud.r-project.org" # Specifies the CRAN package repository.
  )
}

suppressPackageStartupMessages({        # Keeps console output readable by hiding package startup messages.
  library(tidyverse)                    # Loads data wrangling, importing, and plotting tools.
  library(lubridate)                    # Loads date/time functions such as hours().
  library(caret)                        # Loads model training and cross-validation functions.
  library(pROC)                         # Loads ROC/AUC calculations.
  library(randomForest)                 # Loads the random forest algorithm.
})


# ------------------------------------------------------------
# 1. Create folders and download public data automatically
# ------------------------------------------------------------

dir.create("data", showWarnings = FALSE) # File and folder handling; creates a local data directory if needed.
dir.create("results", showWarnings = FALSE) # Creates a folder for analysis outputs.
dir.create("results/figures", recursive = TRUE, showWarnings = FALSE) # Creates a nested folder for ggplot2 images.
dir.create("results/tables", recursive = TRUE, showWarnings = FALSE) # Creates a nested folder for result tables.

zip_url <- paste0(                       # String processing; joins URL fragments into one character string.
  "https://archive.ics.uci.edu/static/public/275/",
  "bike+sharing+dataset.zip"
)

zip_path <- file.path(                   # File paths; creates a platform-independent path to the downloaded ZIP file.
  "data",
  "bike_sharing_dataset.zip"
)

if (!file.exists(zip_path)) {            # Conditional logic; avoids downloading the file again if it already exists.
  message("Downloading the UCI Bike Sharing Dataset...") # Prints a progress message to the R console.
  download.file(                         # Automatic data acquisition from a public web URL.
    url = zip_url,                       # Uses the public UCI dataset URL defined above.
    destfile = zip_path,                 # Saves the downloaded ZIP file in the data folder.
    mode = "wb",                         # Binary mode is appropriate for ZIP archives.
    quiet = FALSE                        # Displays download progress.
  )
}

hour_csv <- unz(                         # Importing data from a compressed file without manually extracting it.
  zip_path,                              # Specifies the downloaded ZIP archive.
  "hour.csv"                             # Specifies the hourly observations file inside the archive.
)

bike_raw <- readr::read_csv(             # Importing a CSV file into R using readr.
  hour_csv,                              # Reads hour.csv directly from the ZIP archive.
  show_col_types = FALSE                 # Suppresses the column-type message to keep output concise.
)


# ------------------------------------------------------------
# 2. Inspect the raw data
# ------------------------------------------------------------

print(dim(bike_raw))                     # Data dimensions; returns the number of rows and columns.
print(names(bike_raw))                   # Character vectors; displays column names.
print(head(bike_raw))                    # Indexing/inspection; displays the first six rows.
str(bike_raw)                            # Data types; inspects each variable's structure and class.
summary(bike_raw)                        # Descriptive statistics; summarizes numeric and categorical variables.


# ------------------------------------------------------------
# 3. Clean data and create useful variables
# ------------------------------------------------------------

bike <- bike_raw %>%                     # Tidyverse pipe; sends the raw data frame through a sequence of transformations.
  mutate(                                # dplyr data wrangling; creates and modifies columns.
    date = as.Date(dteday),              # Date handling; converts the date text into an R Date object.
    timestamp = as.POSIXct(date, tz = "UTC") + lubridate::hours(hr), # Date/time handling; combines date and hour into a timestamp.
    season = factor(                     # Categorical data types; converts numeric season codes into labeled factors.
      season,                            # Uses the original season code.
      levels = 1:4,                      # Integer vector defining the possible category codes.
      labels = c("Winter", "Spring", "Summer", "Fall") # Character vector assigning readable category labels.
    ),
    year = factor(                       # Categorical data types; treats year as a category rather than a continuous number.
      yr,                                # Uses the original year indicator.
      levels = 0:1,                      # Defines the two year codes.
      labels = c("2011", "2012")         # Gives the codes meaningful labels.
    ),
    month = factor(                      # Factor conversion; makes month a categorical predictor.
      mnth,                              # Uses the numeric month.
      levels = 1:12,                     # Defines the twelve month codes.
      labels = month.abb                 # Uses R's built-in month abbreviations.
    ),
    hour = factor(                       # Factor conversion; treats hour-of-day as a category so the model need not assume a straight-line effect.
      hr,                                # Uses the original hour variable.
      levels = 0:23                      # Defines all 24 possible hours.
    ),
    weekday = factor(                    # Factor conversion; makes day of week a categorical variable.
      weekday,                           # Uses the original weekday code.
      levels = 0:6,                      # Defines Sunday through Saturday codes.
      labels = c("Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday") # Labels each weekday.
    ),
    holiday = factor(                    # Converts a binary indicator into a labeled categorical variable.
      holiday,                           # Uses the original holiday flag.
      levels = 0:1,                      # Defines no/yes codes.
      labels = c("No", "Yes")            # Adds readable labels.
    ),
    workingday = factor(                 # Converts working-day indicator into a categorical predictor.
      workingday,                        # Uses the original working-day flag.
      levels = 0:1,                      # Defines non-working/working codes.
      labels = c("Non-working day", "Working day") # Adds readable labels.
    ),
    weather = factor(                    # Factor conversion; weather conditions are categories, not numeric measurements.
      weathersit,                        # Uses the original weather situation code.
      levels = 1:4,                      # Defines the weather categories.
      labels = c("Clear", "Mist/cloudy", "Light rain/snow", "Heavy rain/snow") # Gives each weather code a label.
    ),
    temperature_c = temp * 47 - 8,       # Vector arithmetic; approximately converts normalized temperature to degrees Celsius.
    humidity_pct = hum * 100,            # Vector arithmetic; converts normalized humidity to percentage.
    windspeed_kmh = windspeed * 67       # Vector arithmetic; approximately converts normalized wind speed to km/h.
  ) %>%
  arrange(timestamp) %>%                  # Sorting data; sorts observations in chronological order.
  select(                                # dplyr selection; keeps useful variables and renames the target.
    date, timestamp, season, year, month, hour, weekday,
    holiday, workingday, weather, temperature_c,
    humidity_pct, windspeed_kmh,
    rentals = cnt                        # Renaming; cnt becomes the more descriptive rentals variable.
  ) %>%
  drop_na()                              # Missing-data handling; removes rows with missing values in selected columns.

stopifnot(nrow(bike) > 1000)              # Data validation; stops the script if the imported dataset is unexpectedly small.
stopifnot(all(bike$rentals >= 0))         # Logical vectors; checks that all rental counts are nonnegative.
stopifnot(!anyDuplicated(bike$timestamp)) # Data validation; checks that hourly timestamps are unique.

readr::write_csv(                        # Exporting data; saves the cleaned data as a CSV file.
  bike,
  "results/cleaned_hourly_bike_data.csv"
)


# ------------------------------------------------------------
# 4. Descriptive statistics and exploratory data analysis
# ------------------------------------------------------------

descriptive_summary <- bike %>%          # Starts a dplyr summary pipeline.
  summarise(                             # Aggregates many observations into descriptive statistics.
    observations = n(),                  # Counts the number of hourly observations.
    first_date = min(date),              # Finds the earliest date.
    last_date = max(date),               # Finds the latest date.
    mean_rentals = mean(rentals),        # Estimates the sample mean; this is an estimate of average hourly rentals in the observed period.
    median_rentals = median(rentals),    # Calculates the median as a robust measure of central tendency.
    sd_rentals = sd(rentals),            # Calculates the sample standard deviation, describing variation among hours.
    se_mean_rentals = sd(rentals) / sqrt(n()) # Standard error of the sample mean under an independent-observation approximation.
  )

print(descriptive_summary)               # Displays the estimated descriptive statistics.
readr::write_csv(descriptive_summary, "results/tables/descriptive_summary.csv") # Saves the summary table.

hourly_summary <- bike %>%               # Starts an hourly aggregation pipeline.
  group_by(hour) %>%                     # Groups observations by hour of day.
  summarise(                             # Calculates group-level statistics.
    n_hours = n(),                       # Counts observations in each hour category.
    mean_rentals = mean(rentals),        # Estimates expected rentals conditional on hour category.
    sd_rentals = sd(rentals),            # Measures variability within each hour category.
    standard_error = sd_rentals / sqrt(n_hours), # Calculates the standard error for each hourly mean.
    lower_95 = mean_rentals - 1.96 * standard_error, # Approximate lower 95% confidence limit using a normal critical value.
    upper_95 = mean_rentals + 1.96 * standard_error, # Approximate upper 95% confidence limit.
    .groups = "drop"                     # Removes grouping after summarising.
  )

hourly_plot <- ggplot(                  # ggplot2 visualization of estimated average demand.
  hourly_summary,                        # Uses the grouped summary table.
  aes(x = as.integer(as.character(hour)), y = mean_rentals) # Maps hour to x and estimated mean rentals to y.
) +
  geom_line(linewidth = 0.8, colour = "#236B8E") + # Draws a line to show the hourly pattern.
  geom_ribbon(                           # Adds a shaded confidence-interval band.
    aes(ymin = lower_95, ymax = upper_95), # Defines the lower and upper confidence limits.
    alpha = 0.18,                        # Makes the confidence band partially transparent.
    fill = "#236B8E"                     # Sets the band fill color.
  ) +
  labs(                                  # Adds plot title and axis labels.
    title = "Average hourly bicycle rentals",
    subtitle = "Shaded band: approximate 95% confidence interval",
    x = "Hour of day",
    y = "Mean rentals per hour"
  ) +
  theme_minimal(base_size = 12)          # Applies a clean ggplot2 theme.

print(hourly_plot)                       # Displays the plot in the R plotting pane.
ggsave(                                  # Exports the plot as an image file.
  "results/figures/mean_rentals_by_hour.png",
  plot = hourly_plot,
  width = 8,
  height = 5,
  dpi = 300
)

weather_plot <- ggplot(                  # Creates a second ggplot2 visualization.
  bike,
  aes(x = weather, y = rentals, fill = weather) # Maps weather category and rental count to plot aesthetics.
) +
  geom_boxplot(show.legend = FALSE, outlier.alpha = 0.15) + # Compares distributions across weather groups.
  labs(
    title = "Hourly rentals across weather conditions",
    x = "Weather situation",
    y = "Hourly rentals"
  ) +
  theme_minimal(base_size = 12) +        # Applies a minimal theme.
  theme(axis.text.x = element_text(angle = 20, hjust = 1)) # Rotates labels for readability.

print(weather_plot)                     # Displays the weather comparison plot.
ggsave(                                  # Saves the weather plot.
  "results/figures/rentals_by_weather.png",
  plot = weather_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# ------------------------------------------------------------
# 5. Aggregate data and estimate a difference between groups
# ------------------------------------------------------------

daily_means <- bike %>%                  # Starts an aggregation pipeline from hourly records.
  group_by(date, workingday) %>%         # Groups hourly rows into one group per date and working-day status.
  summarise(                             # Aggregates hourly data into a daily average.
    daily_mean_rentals = mean(rentals),  # Calculates average hourly rentals for each date.
    .groups = "drop"                     # Removes grouping from the output.
  )

working_values <- daily_means %>%        # Creates a data subset for working days.
  filter(workingday == "Working day") %>% # dplyr filtering; selects working-day records.
  pull(daily_mean_rentals)               # Extracts the numeric vector of daily means.

nonworking_values <- daily_means %>%     # Creates a data subset for non-working days.
  filter(workingday == "Non-working day") %>% # Selects non-working-day records.
  pull(daily_mean_rentals)               # Extracts the numeric vector of daily means.

observed_difference <- mean(working_values) - mean(nonworking_values) # Estimates the difference between two group means.

working_se <- sd(working_values) / sqrt(length(working_values)) # Calculates the standard error of the working-day mean.
nonworking_se <- sd(nonworking_values) / sqrt(length(nonworking_values)) # Calculates the standard error of the non-working-day mean.

set.seed(2026)                           # Makes the Monte Carlo bootstrap reproducible.
B <- 2000                                # Defines the number of bootstrap simulations.
bootstrap_differences <- replicate(      # Monte Carlo simulation; repeats a resampling calculation B times.
  B,                                     # Number of repetitions.
  mean(sample(working_values, length(working_values), replace = TRUE)) - # Bootstrap resample of working-day means with replacement.
    mean(sample(nonworking_values, length(nonworking_values), replace = TRUE)) # Bootstrap resample of non-working-day means with replacement.
)

bootstrap_standard_error <- sd(bootstrap_differences) # Uses the simulated bootstrap distribution to estimate standard error.
bootstrap_interval <- quantile(         # Estimates a percentile confidence interval from bootstrap results.
  bootstrap_differences,
  probs = c(0.025, 0.975)                # Selects the 2.5th and 97.5th percentiles for a 95% interval.
)

bootstrap_results <- tibble(            # Creates a tidy results table.
  contrast = "Working-day minus non-working-day daily mean rentals",
  estimate = observed_difference,       # Stores the observed point estimate.
  working_day_standard_error = working_se, # Stores the standard error for working-day mean.
  nonworking_day_standard_error = nonworking_se, # Stores the standard error for non-working-day mean.
  bootstrap_standard_error = bootstrap_standard_error, # Stores the bootstrap standard error of the difference.
  lower_95 = bootstrap_interval[[1]],    # Uses vector indexing to extract the lower confidence limit.
  upper_95 = bootstrap_interval[[2]],    # Uses vector indexing to extract the upper confidence limit.
  simulations = B                       # Records the number of Monte Carlo repetitions.
)

print(bootstrap_results)                # Displays the inferential result.
readr::write_csv(bootstrap_results, "results/tables/bootstrap_inference.csv") # Saves the inference table.


# ------------------------------------------------------------
# 6. Central Limit Theorem demonstration
# ------------------------------------------------------------

set.seed(2026)                           # Fixes the random seed for reproducible simulation.
number_of_simulations <- 5000            # Sets the number of Monte Carlo samples.
sample_size <- 30                         # Sets the number of daily observations in each sample.

clt_sample_means <- replicate(           # Monte Carlo simulation of the sampling distribution of a sample mean.
  number_of_simulations,                 # Repeats the simulation 5,000 times.
  mean(sample(                            # Calculates the mean of one simulated sample.
    daily_means$daily_mean_rentals,      # Uses observed daily averages as the empirical population distribution.
    size = sample_size,                  # Draws 30 days per simulation.
    replace = TRUE                       # Samples with replacement for bootstrap-style sampling.
  ))
)

clt_plot <- tibble(                      # Converts simulated results into a tidy data frame.
  sample_mean = clt_sample_means         # Stores the vector of 5,000 simulated sample means.
) %>%
  ggplot(aes(x = sample_mean)) +         # Maps simulated sample means to a histogram's x-axis.
  geom_histogram(                        # Visualizes the empirical sampling distribution.
    bins = 40,                           # Sets the number of histogram bins.
    fill = "#4B8F8C",
    colour = "white"
  ) +
  labs(
    title = "Monte Carlo sampling distribution of the mean",
    subtitle = "5,000 samples of 30 daily averages",
    x = "Sample mean of daily average rentals",
    y = "Frequency"
  ) +
  theme_minimal(base_size = 12)          # Applies a clean plot theme.

print(clt_plot)                          # Displays the CLT simulation.
ggsave(                                  # Saves the CLT histogram.
  "results/figures/clt_sampling_distribution.png",
  plot = clt_plot,
  width = 8,
  height = 5,
  dpi = 300
)


# ------------------------------------------------------------
# 7. Create the prediction target and chronological split
# ------------------------------------------------------------

split_row <- floor(0.80 * nrow(bike))    # Arithmetic and indexing; computes the row boundary for an 80/20 chronological split.

train_base <- bike[seq_len(split_row), ] # Indexing; selects the first 80% of chronologically sorted rows for training.
test_base <- bike[(split_row + 1):nrow(bike), ] # Indexing; selects the later 20% for final testing.

high_demand_cutoff <- as.numeric(       # Converts the estimated quantile to a numeric threshold.
  quantile(                              # Quantile estimation; defines a high-demand cutoff from training observations only.
    train_base$rentals,                  # Uses training-period rental counts, not test-period values.
    probs = 0.75,                        # Selects the 75th percentile.
    na.rm = TRUE                         # Ignores missing values if any remain.
  )
)

make_outcome <- function(data, cutoff) { # Defines a reusable function for creating the classification outcome.
  data %>%                               # Begins a tidyverse transformation.
    mutate(                              # Adds the model outcome column.
      demand_class = factor(             # Creates a categorical binary response variable.
        if_else(rentals > cutoff, "High", "Typical"), # Classifies each hour using the training-derived cutoff.
        levels = c("High", "Typical")    # Sets class order; caret's twoClassSummary treats the first level as the event.
      )
    )
}

train_data <- make_outcome(train_base, high_demand_cutoff) # Applies the fixed cutoff to training observations.
test_data <- make_outcome(test_base, high_demand_cutoff)   # Applies the same cutoff to the later test observations.

table(train_data$demand_class)           # Frequency table; counts high and typical training cases.
table(test_data$demand_class)            # Frequency table; counts high and typical test cases.

# NOTE ON THE RESEARCH QUESTION:
# This is a system-wide high-demand classifier. The dataset does not
# contain station inventory, so it cannot directly identify a specific
# station that is about to run out of bicycles.


# ------------------------------------------------------------
# 8. Specify predictors and avoid target leakage
# ------------------------------------------------------------

model_formula <- demand_class ~          # Model formula; demand_class is the outcome to predict.
  season + year + month + hour + weekday + # Calendar predictors represented as categorical factors.
  holiday + workingday + weather +       # Calendar and weather predictors.
  temperature_c + humidity_pct + windspeed_kmh # Numeric weather predictors.

# IMPORTANT:
# Do not include casual or registered as predictors.
# Those two columns add up to cnt (the rentals target), which would
# leak the answer into the predictors and create misleadingly high scores.
#
# atemp is also omitted because it is strongly related to temperature;
# this keeps the initial model simpler and reduces redundant predictors.


# ------------------------------------------------------------
# 9. Time-aware cross-validation
# ------------------------------------------------------------

number_training_rows <- nrow(train_data) # Counts training observations.
initial_window <- floor(0.60 * number_training_rows) # Arithmetic; chooses the initial training window for time-series resampling.
horizon <- min(168, floor(0.10 * number_training_rows)) # Sets the validation horizon, capped at one week (168 hours).
skip_n <- max(0, floor((number_training_rows - initial_window - horizon) / 4)) # Computes the spacing between rolling validation windows.

time_slices <- caret::createTimeSlices( # Creates rolling-origin resampling indices to preserve chronological order.
  y = seq_len(number_training_rows),     # Supplies an ordered integer index for training rows.
  initialWindow = initial_window,       # Sets the first training-window size.
  horizon = horizon,                    # Sets the number of future rows assessed in each validation window.
  fixedWindow = TRUE,                   # Keeps the training window length fixed as the origin moves forward.
  skip = skip_n                          # Skips some origins to reduce the number of resampling fits.
)

control <- caret::trainControl(         # Defines how caret should resample and evaluate models.
  method = "cv",                        # Uses the supplied time-slice indices as cross-validation folds.
  index = time_slices$train,            # Training indices for each rolling-origin fold.
  indexOut = time_slices$test,          # Correct held-out indices for each rolling-origin fold.
  classProbs = TRUE,                    # Requests predicted class probabilities for ROC/AUC.
  summaryFunction = caret::twoClassSummary, # Calculates ROC, sensitivity, and specificity during resampling.
  savePredictions = "final",            # Saves predictions from the selected tuning configuration.
  allowParallel = TRUE                  # Allows parallel processing if a parallel backend is registered.
)


# ------------------------------------------------------------
# 10. Fit the baseline logistic regression model
# ------------------------------------------------------------

set.seed(2026)                           # Makes model fitting reproducible.
logistic_fit <- caret::train(           # Trains and cross-validates a predictive classification model.
  model_formula,                         # Uses the outcome/predictor formula defined above.
  data = train_data,                     # Fits the model using training data only.
  method = "glm",                        # Uses generalized linear modeling.
  family = binomial(),                   # Specifies logistic regression for a binary outcome.
  metric = "ROC",                        # Selects the model configuration using cross-validated ROC AUC.
  trControl = control                    # Applies rolling-origin cross-validation.
)

print(logistic_fit)                      # Displays model fit and cross-validation results.
print(coef(logistic_fit$finalModel))     # Displays estimated logistic regression coefficients.


# ------------------------------------------------------------
# 11. Fit a random forest comparison model
# ------------------------------------------------------------

set.seed(2026)                           # Fixes the random seed for reproducible random forest fitting.
random_forest_fit <- caret::train(       # Trains a nonlinear ensemble classifier.
  model_formula,                         # Uses the same prediction formula as logistic regression.
  data = train_data,                     # Uses training data only.
  method = "rf",                         # Selects the random forest algorithm.
  metric = "ROC",                        # Uses cross-validated ROC AUC to select tuning settings.
  trControl = control,                   # Uses the same rolling-origin validation design.
  tuneLength = 3,                        # Tests a small set of mtry tuning values.
  ntree = 300,                           # Builds 300 trees in each random forest fit.
  importance = TRUE                      # Requests variable-importance calculations.
)

print(random_forest_fit)                 # Displays random forest tuning and cross-validation results.


# ------------------------------------------------------------
# 12. Predict on the untouched chronological test period
# ------------------------------------------------------------

logistic_probabilities <- predict(      # Generates predicted probabilities from the fitted logistic regression.
  logistic_fit,
  newdata = test_data,                   # Predicts only for later test-period observations.
  type = "prob"                          # Requests probabilities rather than only class labels.
)[, "High"]                              # Matrix indexing; extracts probability of the High class.

forest_probabilities <- predict(        # Generates random forest predicted probabilities.
  random_forest_fit,
  newdata = test_data,
  type = "prob"
)[, "High"]                              # Extracts the probability assigned to the High class.

classification_threshold <- 0.50         # Defines the probability cutoff used to convert probabilities into class predictions.

logistic_predictions <- factor(         # Converts predicted probabilities into a categorical prediction.
  if_else(logistic_probabilities >= classification_threshold, "High", "Typical"), # Applies the 0.50 classification threshold.
  levels = c("High", "Typical")         # Ensures class order matches the model's outcome levels.
)

forest_predictions <- factor(           # Converts random forest probabilities into predicted classes.
  if_else(forest_probabilities >= classification_threshold, "High", "Typical"), # Applies the same threshold for a fair comparison.
  levels = c("High", "Typical")         # Keeps the same class order.
)


# ------------------------------------------------------------
# 13. Evaluate model performance
# ------------------------------------------------------------

calculate_metrics <- function(model_name, truth, predicted, probabilities) { # Defines a reusable function to evaluate classifiers.
  confusion_matrix <- caret::confusionMatrix( # Creates the confusion matrix and calculates classification metrics.
    data = predicted,                    # Supplies predicted class labels.
    reference = truth,                   # Supplies observed test labels.
    positive = "High"                    # Defines high demand as the positive class.
  )
  
  roc_object <- pROC::roc(              # Calculates the receiver operating characteristic curve.
    response = truth,                    # Supplies actual test outcomes.
    predictor = probabilities,           # Supplies predicted probabilities.
    levels = c("Typical", "High"),       # Defines the negative and positive classes.
    direction = "<",                     # Specifies that larger probabilities indicate the positive class.
    quiet = TRUE                         # Suppresses informational output.
  )
  
  tibble(                                # Returns one tidy row of evaluation metrics.
    model = model_name,                  # Names the model.
    accuracy = unname(confusion_matrix$overall["Accuracy"]), # Fraction of all test cases classified correctly.
    sensitivity = unname(confusion_matrix$byClass["Sensitivity"]), # Fraction of high-demand cases correctly identified.
    specificity = unname(confusion_matrix$byClass["Specificity"]), # Fraction of typical-demand cases correctly identified.
    precision = unname(confusion_matrix$byClass["Pos Pred Value"]), # Fraction of predicted high-demand cases that were truly high.
    F1 = unname(confusion_matrix$byClass["F1"]), # Harmonic mean of precision and sensitivity.
    ROC_AUC = as.numeric(pROC::auc(roc_object)) # Measures ranking/discrimination across classification thresholds.
  )
}

model_comparison <- bind_rows(           # Combines metric rows from multiple models into one comparison table.
  calculate_metrics(                    # Evaluates logistic regression.
    "Logistic regression",
    test_data$demand_class,
    logistic_predictions,
    logistic_probabilities
  ),
  calculate_metrics(                    # Evaluates random forest.
    "Random forest",
    test_data$demand_class,
    forest_predictions,
    forest_probabilities
  )
)

print(model_comparison)                  # Displays the final test-set model comparison.
readr::write_csv(                        # Exports model comparison results as a CSV file.
  model_comparison,
  "results/tables/test_model_comparison.csv"
)



# ------------------------------------------------------------
# 14. Examine random forest variable importance
# ------------------------------------------------------------

# Extract variable importance from the fitted random forest.
importance_raw <- caret::varImp(
  random_forest_fit
)$importance

# Convert row names into a regular predictor column.
importance_table <- importance_raw %>%
  tibble::rownames_to_column("predictor")

# Identify the importance measure available in the table.
importance_column <- if ("Overall" %in% names(importance_table)) {
  "Overall"
} else if ("MeanDecreaseGini" %in% names(importance_table)) {
  "MeanDecreaseGini"
} else {
  names(importance_table)[2]
}

# Sort predictors from highest to lowest importance.
importance_table <- importance_table %>%
  arrange(desc(.data[[importance_column]]))

# Display the importance table.
print(importance_table)

# Plot the 12 most important predictors.
importance_table %>%
  slice_max(
    order_by = .data[[importance_column]],
    n = 12
  ) %>%
  ggplot(aes(
    x = reorder(predictor, .data[[importance_column]]),
    y = .data[[importance_column]]
  )) +
  geom_col(fill = "steelblue") +
  coord_flip() +
  labs(
    title = "Random Forest Variable Importance",
    x = "Predictor",
    y = "Importance"
  ) +
  theme_minimal()



# ------------------------------------------------------------
# 15. Save test-period predictions and fitted models
# ------------------------------------------------------------

test_predictions <- test_data %>%        # Starts a tidy pipeline for storing actual and predicted outcomes.
  transmute(                             # Keeps only selected columns and creates a compact results table.
    timestamp,                           # Stores the date/time for each held-out prediction.
    actual_rentals = rentals,            # Stores the observed hourly rental count.
    actual_class = demand_class,         # Stores the observed high/typical category.
    logistic_probability = logistic_probabilities, # Stores logistic regression probability estimates.
    forest_probability = forest_probabilities, # Stores random forest probability estimates.
    logistic_prediction = logistic_predictions, # Stores logistic class predictions.
    forest_prediction = forest_predictions  # Stores random forest class predictions.
  )

readr::write_csv(                        # Exports the prediction-level results for further inspection.
  test_predictions,
  "results/test_period_predictions.csv"
)

saveRDS(                                 # Saves the fitted logistic regression model in R's native object format.
  logistic_fit,
  "results/logistic_regression_model.rds"
)

saveRDS(                                 # Saves the fitted random forest model.
  random_forest_fit,
  "results/random_forest_model.rds"
)

writeLines(                              # Writes software and package version details to a text file.
  capture.output(sessionInfo()),         # Captures R version and package information for reproducibility.
  "results/session_info.txt"
)


# ------------------------------------------------------------
# 16. Final console summary
# ------------------------------------------------------------

cat("\nANALYSIS COMPLETE\n")              # Prints a clear completion message.
cat("Training-period high-demand cutoff:", round(high_demand_cutoff, 1), "rentals/hour\n") # Reports the estimated target threshold.
cat("Training observations:", nrow(train_data), "\n") # Reports training sample size.
cat("Test observations:", nrow(test_data), "\n") # Reports test sample size.
cat("\nTest-period model comparison:\n")  # Prints a heading for the final metrics.
print(model_comparison)                  # Displays the final evaluation table.
cat("\nSee the results/ folder for tables, figures, predictions, and models.\n") # Points to saved project outputs.


# ============================================================
# END
# ============================================================
