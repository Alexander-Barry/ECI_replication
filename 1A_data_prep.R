# 1A_data_prep.R
# Prepare ECI data: load benchmark CSVs, filter to models in ECI list, save as triplets
# Aggregates by base model (like Epoch) - takes max performance per benchmark per base model

library(tidyverse)

# Set working directory
setwd("C:/Users/Alexander_Framework/Documents/Bayesian ECI replication")

# -----------------------------------------------------------------------------
# 1. Read benchmark list from eci_benchmark_difficulties_and_slopes.csv
# -----------------------------------------------------------------------------
benchmark_info <- read_csv("raw_data/benchmark_data/additional_eci_data/eci_benchmark_difficulties_and_slopes.csv",
                           show_col_types = FALSE)

cat("Found", nrow(benchmark_info), "benchmarks in difficulty file:\n")
print(benchmark_info$benchmark_name)

# -----------------------------------------------------------------------------
# 2. Create mapping from benchmark names to CSV filenames
# -----------------------------------------------------------------------------
# Mapping from Epoch's benchmark names to our CSV files and score columns
# Note: scale = multiplier to convert to 0-1 range

benchmark_to_csv <- tribble(
  ~benchmark_name, ~csv_file, ~score_col, ~scale,
  # These names must match exactly what's in eci_benchmark_difficulties_and_slopes.csv
  "LAMBADA", "lambada_external.csv", "Score", 1,
  "TriviaQA", "trivia_qa_external.csv", "EM", 1,
  "PIQA", "piqa_external.csv", "Score", 1,
  "HellaSwag", "hella_swag_external.csv", "Overall accuracy", 1,
  "OpenBookQA", "open_book_qa_external.csv", "Accuracy", 1,
  "ARC AI2", "arc_ai2_external.csv", "Challenge score", 1,
  "GSM8K", "gsm8k_external.csv", "EM", 1,
  "VideoMME", "video_mme_external.csv", "Overall (no subtitles)", 1,
  "Lech Mazur Writing", "lech_mazur_writing_external.csv", "Mean score", 0.1,
  "Winogrande", "wino_grande_external.csv", "Accuracy", 1,
  "MMLU", "mmlu_external.csv", "EM", 1,
  "ScienceQA", "science_qa_external.csv", "Score", 1,
  "BBH", "bbh_external.csv", "Average", 1,
  "GeoBench", "geobench_external.csv", "ACW Country %", 1,
  "MATH level 5", "math_level_5.csv", "mean_score", 1,
  "ANLI", "adversarial_nli_external.csv", "Score", 1,
  "Fiction.LiveBench", "fictionlivebench_external.csv", "16k token score", 1,
  "GPQA diamond", "gpqa_diamond.csv", "mean_score", 1,
  "OTIS Mock AIME 2024-2025", "otis_mock_aime_2024_2025.csv", "mean_score", 1,
  "Aider polyglot", "aider_polyglot_external.csv", "Percent correct", 0.01,
  "CadEval", "cad_eval_external.csv", "Overall pass (%)", 1,
  "SWE-Bench Verified (Bash Only)", "swe_bench_bash.csv", "% Resolved", 1,
  "WeirdML", "weirdml_external.csv", "Accuracy", 1,
  "VPCT", "vpct_external.csv", "Correct", 1,
  "ARC-AGI", "arc_agi_external.csv", "Score", 1,
  "OSWorld", "os_world_external.csv", "Score", 0.01,
  "The Agent Company", "the_agent_company_external.csv", "% Resolved", 1,
  "Cybench", "cybench_external.csv", "Unguided % Solved", 1,
  "DeepResearch Bench", "deepresearchbench_external.csv", "Average score", 1,
  "SimpleBench", "simplebench_external.csv", "Score (AVG@5)", 1,
  "SimpleQA Verified", "simpleqa_verified.csv", "mean_score", 1,
  "Terminal Bench", "terminalbench_external.csv", "Accuracy mean", 1,
  "FrontierMath-2025-02-28-Private", "frontiermath.csv", "mean_score", 1,
  "Chess Puzzles", "chess_puzzles.csv", "mean_score", 1,
  "Balrog", "balrog_external.csv", "Average progress", 1,
  "FrontierMath-Tier-4-2025-07-01-Private", "frontiermath_tier_4.csv", "mean_score", 1,
  "GSO-Bench", "gso_external.csv", "Score OPT@1", 1
)

# -----------------------------------------------------------------------------
# 3. Load model list and base model mapping from Epoch's data
# -----------------------------------------------------------------------------
eci_models <- read_csv("raw_data/benchmark_data/epoch_capabilities_index.csv", show_col_types = FALSE)

# Parse release date and apply filtering criteria:
# - Released 2023 onwards
# - If unverified, must be released after Oct 2024
eci_models <- eci_models %>%
  mutate(release_date = as.Date(`Release date`))

model_list <- eci_models %>%
  filter(
    !is.na(`ECI Score`),
    release_date >= as.Date("2023-01-01"),
    !(Confidence == "Unverified" & release_date < as.Date("2024-10-01"))
  ) %>%
  pull(`Model version`) %>%
  unique()

cat("\nModels passing date/confidence filter:", length(model_list), "\n")

# Load Epoch's benchmarked_models.csv to get variant -> base model mapping
epoch_models <- read_csv("raw_data/benchmarked_models.csv", show_col_types = FALSE)
variant_to_base <- epoch_models %>%
  select(variant = id_model_version, base_model = Model) %>%
  distinct()

cat("Loaded variant->base model mapping:", nrow(variant_to_base), "mappings\n")
cat("Unique base models:", n_distinct(variant_to_base$base_model), "\n")

# Minimum benchmarks required per model (after base model aggregation)
min_benchmarks <- 4

# -----------------------------------------------------------------------------
# 4. Load each benchmark CSV and extract scores
# -----------------------------------------------------------------------------
load_benchmark <- function(benchmark_name, csv_file, score_col, scale) {
  file_path <- file.path("raw_data/benchmark_data", csv_file)

  if (!file.exists(file_path)) {
    warning(paste("File not found:", file_path))
    return(NULL)
  }

  df <- read_csv(file_path, show_col_types = FALSE)

  # Check if score column exists
  if (!score_col %in% names(df)) {
    warning(paste("Score column", score_col, "not found in", csv_file))
    warning(paste("Available columns:", paste(names(df), collapse = ", ")))
    return(NULL)
  }

  # Extract model version and score
  result <- df %>%
    select(model = `Model version`, score = all_of(score_col)) %>%
    filter(!is.na(model), !is.na(score), model != "") %>%
    filter(model %in% model_list) %>%
    mutate(
      benchmark = benchmark_name,
      score = as.numeric(score) * scale  # Apply scale to convert to 0-1
    ) %>%
    filter(!is.na(score), score >= 0, score <= 1)

  cat(sprintf("  %s: %d observations\n", benchmark_name, nrow(result)))
  return(result)
}

cat("\nLoading benchmark data:\n")
all_data <- benchmark_to_csv %>%
  pmap(load_benchmark) %>%
  compact() %>%
  bind_rows()

cat("\nTotal observations (before dedup):", nrow(all_data), "\n")

# -----------------------------------------------------------------------------
# 4b. Apply guessing correction for multiple-choice benchmarks
# -----------------------------------------------------------------------------
# Load chance levels
chance_levels <- read_csv("raw_data/chance_levels.csv", show_col_types = FALSE)
cat("\nApplying guessing correction to", nrow(chance_levels), "multiple-choice benchmarks:\n")
print(chance_levels %>% select(benchmark, chance, n_choices))

# Apply correction: adjusted = (raw - chance) / (1 - chance)
# This transforms chance-level performance to 0
all_data <- all_data %>%
  left_join(chance_levels %>% select(benchmark, chance), by = "benchmark") %>%
  mutate(
    score_raw = score,
    score = if_else(!is.na(chance) & chance > 0,
                    (score - chance) / (1 - chance),
                    score),
    score = pmax(0, score)  # Floor at 0 (can't be negative)
  ) %>%
  select(-chance)

cat("\nAfter guessing correction:\n")
cat("  Score range:", round(min(all_data$score), 3), "-", round(max(all_data$score), 3), "\n")
cat("Unique models with data:", n_distinct(all_data$model), "\n")
cat("Unique benchmarks with data:", n_distinct(all_data$benchmark), "\n")

# -----------------------------------------------------------------------------
# 5. Aggregate by BASE MODEL (like Epoch): take max score per base_model-benchmark
# -----------------------------------------------------------------------------
# First, map variants to base models
all_data <- all_data %>%
  left_join(variant_to_base, by = c("model" = "variant"))

# Check how many matched
matched <- sum(!is.na(all_data$base_model))
cat("\nVariants matched to base models:", matched, "/", nrow(all_data), "\n")

# For any unmatched, use the variant name as base model (shouldn't happen if data is consistent)
all_data <- all_data %>%
  mutate(base_model = coalesce(base_model, model))

# Aggregate by base model + benchmark, taking max score (Epoch's approach)
all_data <- all_data %>%
  group_by(base_model, benchmark) %>%
  summarise(score = max(score), .groups = "drop") %>%
  rename(model = base_model)

cat("After aggregation to base models:", nrow(all_data), "observations\n")
cat("Unique base models:", n_distinct(all_data$model), "\n")

# -----------------------------------------------------------------------------
# 6. Filter to models with min_benchmarks and create indices
# -----------------------------------------------------------------------------
# Count benchmarks per model
benchmark_counts <- all_data %>%
  group_by(model) %>%
  summarise(n_benchmarks = n_distinct(benchmark), .groups = "drop")

models_with_enough <- benchmark_counts %>%
  filter(n_benchmarks >= min_benchmarks) %>%
  pull(model)

cat("\nFiltering to models with >=", min_benchmarks, "benchmarks:\n")
cat("  Before:", n_distinct(all_data$model), "models\n")
cat("  After:", length(models_with_enough), "models\n")

# Filter data
all_data <- all_data %>% filter(model %in% models_with_enough)

cat("  Observations:", nrow(all_data), "\n")

# Get unique models and benchmarks
models_with_data <- sort(unique(all_data$model))
benchmarks_with_data <- sort(unique(all_data$benchmark))

model_lookup <- tibble(
  model = models_with_data,
  model_idx = seq_along(models_with_data)
)

benchmark_lookup <- tibble(
  benchmark = benchmarks_with_data,
  benchmark_idx = seq_along(benchmarks_with_data)
)

# Add indices to data
eci_data <- all_data %>%
  left_join(model_lookup, by = "model") %>%
  left_join(benchmark_lookup, by = "benchmark") %>%
  select(model, benchmark, score, model_idx, benchmark_idx)

# -----------------------------------------------------------------------------
# 6. Save outputs
# -----------------------------------------------------------------------------
dir.create("processed_data", showWarnings = FALSE)
write_csv(eci_data, "processed_data/eci_data.csv")
write_csv(model_lookup, "processed_data/model_lookup.csv")
write_csv(benchmark_lookup, "processed_data/benchmark_lookup.csv")

cat("\nSaved files:\n")
cat("  processed_data/eci_data.csv -", nrow(eci_data), "rows\n")
cat("  processed_data/model_lookup.csv -", nrow(model_lookup), "models\n")
cat("  processed_data/benchmark_lookup.csv -", nrow(benchmark_lookup), "benchmarks\n")

# Summary statistics
cat("\nData summary:\n")
cat("  N observations:", nrow(eci_data), "\n")
cat("  M models:", nrow(model_lookup), "\n")
cat("  B benchmarks:", nrow(benchmark_lookup), "\n")
cat("  Score range:", round(min(eci_data$score), 3), "-", round(max(eci_data$score), 3), "\n")
cat("  Mean score:", round(mean(eci_data$score), 3), "\n")

# Check anchor models exist (using base model names now)
cat("\nAnchor model check (base model names):\n")
cat("  Claude 3.5 Sonnet:", ifelse("Claude 3.5 Sonnet" %in% model_lookup$model, "FOUND", "MISSING"), "\n")
cat("  GPT-5:", ifelse("GPT-5" %in% model_lookup$model, "FOUND", "MISSING"), "\n")

# -----------------------------------------------------------------------------
# 7. Create summary tables for blog post appendix
# -----------------------------------------------------------------------------
cat("\nCreating summary tables for appendix...\n")
dir.create("outputs/1", showWarnings = FALSE, recursive = TRUE)

# Benchmark summary table
benchmark_summary <- benchmark_to_csv %>%
  left_join(chance_levels %>% select(benchmark = benchmark, chance, n_choices),
            by = c("benchmark_name" = "benchmark")) %>%
  mutate(
    guessing_adjusted = !is.na(chance) & chance > 0,
    chance = if_else(is.na(chance), 0, chance)
  ) %>%
  select(
    benchmark = benchmark_name,
    csv_file,
    score_column = score_col,
    scale_factor = scale,
    guessing_prob = chance,
    n_choices,
    guessing_adjusted
  ) %>%
  # Add observation count per benchmark
  left_join(
    eci_data %>% count(benchmark, name = "n_observations"),
    by = "benchmark"
  ) %>%
  arrange(benchmark)

write_csv(benchmark_summary, "outputs/1/benchmark_summary.csv")
cat("Saved outputs/1/benchmark_summary.csv\n")

# LLM summary table with release dates and benchmark coverage
llm_summary <- eci_data %>%
  group_by(model) %>%
  summarise(
    n_benchmarks = n_distinct(benchmark),
    benchmarks = paste(sort(unique(benchmark)), collapse = ", "),
    .groups = "drop"
  ) %>%
  left_join(
    epoch_models %>%
      select(model = Model, release_date = `Version release date`) %>%
      mutate(release_date = as.Date(release_date)) %>%
      group_by(model) %>%
      summarise(release_date = min(release_date, na.rm = TRUE), .groups = "drop"),
    by = "model"
  ) %>%
  select(model, release_date, n_benchmarks, benchmarks) %>%
  arrange(release_date, model)

write_csv(llm_summary, "outputs/1/llm_summary.csv")
cat("Saved outputs/1/llm_summary.csv\n")

cat("\nData preparation complete!\n")
