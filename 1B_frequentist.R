# 1B_frequentist.R
# frequentist ECI estimation

library(tidyverse)
library(Rcpp)
setwd("C:/Users/Alexander_Framework/Documents/Bayesian ECI replication")

# Compile C++ loss function (for speed when bootstrapping)
cat("Compiling C++ loss function...\n")
sourceCpp("loss_cpp.cpp")
cat("C++ compiled.\n")

# Create output directory
dir.create("outputs/1", showWarnings = FALSE, recursive = TRUE)

# Load data
eci_data <- read_csv("processed_data/eci_data.csv", show_col_types = FALSE)
model_lookup <- read_csv("processed_data/model_lookup.csv", show_col_types = FALSE)
benchmark_lookup <- read_csv("processed_data/benchmark_lookup.csv", show_col_types = FALSE)

N <- nrow(eci_data)
M <- nrow(model_lookup)
B <- nrow(benchmark_lookup)

# Data vectors
model_idx <- eci_data$model_idx
bench_idx <- eci_data$benchmark_idx
scores <- eci_data$score

# Anchor: Winogrande with alpha = 1, D shifted to 0 post-hoc
anchor_idx <- benchmark_lookup$benchmark_idx[benchmark_lookup$benchmark == "Winogrande"]
anchor_alpha <- 1.0

# Regularization (normalized by number of free parameters)
reg_strength <- 0.1
n_params <- M + B + (B - 1)

cat("Data: N =", N, ", M =", M, ", B =", B, "\n")
cat("Anchor: Winogrande (idx =", anchor_idx, "), alpha =", anchor_alpha, "\n")

# Loss function using C++
loss_fn <- function(params) {
  loss_cpp(params, model_idx, bench_idx, scores, M, B, anchor_idx,
           anchor_alpha, reg_strength, n_params)
}

# Gradient function using C++
grad_fn <- function(params) {
  grad_cpp(params, model_idx, bench_idx, scores, M, B, anchor_idx,
           anchor_alpha, reg_strength, n_params)
}

# Initialize (C, D random normal, alpha all 1s)
set.seed(42)
init <- c(rnorm(M, 0, 0.1), rnorm(B, 0, 0.1), rep(1.0, B - 1))

# Bounds
lower <- c(rep(-10, M), rep(-10, B), rep(0.1, B - 1))
upper <- c(rep(10, M), rep(10, B), rep(10, B - 1))

# Optimize with C++ loss and gradient
cat("Optimizing", length(init), "parameters...\n")
fit <- optim(init, loss_fn, grad_fn, method = "L-BFGS-B", lower = lower, upper = upper,
             control = list(maxit = 1000000, factr = 1e5))

cat("Converged:", fit$convergence == 0, "| Loss:", round(fit$value, 10), "\n")

# Extract parameters
C <- fit$par[1:M]
D <- fit$par[(M+1):(M+B)]
alpha_free <- fit$par[(M+B+1):length(fit$par)]
alpha <- numeric(B)
alpha[-anchor_idx] <- alpha_free
alpha[anchor_idx] <- anchor_alpha

# Shift so D_Winogrande = 0
shift <- D[anchor_idx]
C <- C - shift
D <- D - shift

cat("C range:", round(range(C), 3), "| D range:", round(range(D), 3), "\n")

# Save as CSVs
freq_models <- model_lookup %>% mutate(C = C)
freq_benchmarks <- benchmark_lookup %>% mutate(D = D, alpha = alpha)

write_csv(freq_models, "outputs/1/freq_models.csv")
write_csv(freq_benchmarks, "outputs/1/freq_benchmarks.csv")
cat("Saved outputs/1/freq_models.csv, outputs/1/freq_benchmarks.csv\n")

# -----------------------------------------------------------------------------
# Bootstrap for uncertainty quantification
# -----------------------------------------------------------------------------
library(parallel)

n_boot <- 10000
n_cores <- detectCores() - 1
cat("\nRunning", n_boot, "bootstrap iterations on", n_cores, "cores...\n")

# Store original fit as warm start
original_params <- fit$par

# Bootstrap function for a single iteration (uses C++ loss)
run_bootstrap <- function(b, model_idx, bench_idx, scores, N, M, B,
                          anchor_idx, anchor_alpha, reg_strength, n_params,
                          original_params, lower, upper) {
  # Resample observations with replacement
  boot_idx <- sample(1:N, N, replace = TRUE)
  boot_model_idx <- model_idx[boot_idx]
  boot_bench_idx <- bench_idx[boot_idx]
  boot_scores <- scores[boot_idx]

  # Loss and gradient using C++
  boot_loss <- function(params) {
    loss_cpp(params, boot_model_idx, boot_bench_idx, boot_scores, M, B, anchor_idx,
             anchor_alpha, reg_strength, n_params)
  }

  boot_grad <- function(params) {
    grad_cpp(params, boot_model_idx, boot_bench_idx, boot_scores, M, B, anchor_idx,
             anchor_alpha, reg_strength, n_params)
  }

  # Optimize with warm start and gradient
  boot_fit <- optim(original_params, boot_loss, boot_grad, method = "L-BFGS-B",
                    lower = lower, upper = upper,
                    control = list(maxit = 1000000, factr = 1e5))

  # Extract and shift parameters
  C_boot <- boot_fit$par[1:M]
  D_boot <- boot_fit$par[(M+1):(M+B)]
  alpha_free_boot <- boot_fit$par[(M+B+1):length(boot_fit$par)]

  alpha_boot <- numeric(B)
  alpha_boot[-anchor_idx] <- alpha_free_boot
  alpha_boot[anchor_idx] <- anchor_alpha

  shift <- D_boot[anchor_idx]
  C_boot <- C_boot - shift
  D_boot <- D_boot - shift

  list(C = C_boot, D = D_boot, alpha = alpha_boot)
}

# Run bootstrap in parallel using PSOCK cluster (Windows-compatible)
cat("Setting up parallel cluster with", n_cores, "workers...\n")
cl <- makeCluster(n_cores)

# Each worker needs to compile the C++ code and have access to data
cpp_file <- normalizePath("loss_cpp.cpp")
clusterExport(cl, c("cpp_file", "run_bootstrap",
                     "model_idx", "bench_idx", "scores", "N", "M", "B",
                     "anchor_idx", "anchor_alpha", "reg_strength", "n_params",
                     "original_params", "lower", "upper"),
              envir = environment())
clusterEvalQ(cl, {
  library(Rcpp)
  sourceCpp(cpp_file)
})
cat("Workers ready.\n")

start_time <- Sys.time()

boot_results <- parLapply(cl, 1:n_boot, function(b) {
  run_bootstrap(b, model_idx, bench_idx, scores, N, M, B,
                anchor_idx, anchor_alpha, reg_strength, n_params,
                original_params, lower, upper)
})

elapsed <- difftime(Sys.time(), start_time, units = "secs")
cat("Standard bootstrap completed in", round(as.numeric(elapsed), 1), "seconds on", n_cores, "cores\n")

# Extract bootstrap samples into matrices
C_boot_mat <- matrix(NA, n_boot, M)
D_boot_mat <- matrix(NA, n_boot, B)
alpha_boot_mat <- matrix(NA, n_boot, B)

for (b in 1:n_boot) {
  C_boot_mat[b, ] <- boot_results[[b]]$C
  D_boot_mat[b, ] <- boot_results[[b]]$D
  alpha_boot_mat[b, ] <- boot_results[[b]]$alpha
}

# Compute 90% percentile CIs (5th and 95th percentiles)
C_ci_low <- apply(C_boot_mat, 2, quantile, probs = 0.05)
C_ci_high <- apply(C_boot_mat, 2, quantile, probs = 0.95)
D_ci_low <- apply(D_boot_mat, 2, quantile, probs = 0.05)
D_ci_high <- apply(D_boot_mat, 2, quantile, probs = 0.95)
alpha_ci_low <- apply(alpha_boot_mat, 2, quantile, probs = 0.05)
alpha_ci_high <- apply(alpha_boot_mat, 2, quantile, probs = 0.95)

cat("C 90% CI width range:", round(range(C_ci_high - C_ci_low), 4), "\n")
cat("D 90% CI width range:", round(range(D_ci_high - D_ci_low), 4), "\n")
cat("alpha 90% CI width range:", round(range(alpha_ci_high - alpha_ci_low), 4), "\n")

# -----------------------------------------------------------------------------
# Compute ECI per bootstrap sample (anchors fixed at 130/150)
# -----------------------------------------------------------------------------
cat("\nComputing ECI with per-sample transformation...\n")

# Find anchor model indices
claude_idx <- which(model_lookup$model == "Claude 3.5 Sonnet")
gpt5_idx <- which(model_lookup$model == "GPT-5")

cat("ECI anchors: Claude 3.5 Sonnet (idx =", claude_idx, ") = 130, GPT-5 (idx =", gpt5_idx, ") = 150\n")

# Compute ECI, D_ECI, alpha_ECI for each bootstrap sample
# For each sample, compute a_i and b_i from that sample's anchor C values
# ECI_i = a_i + b_i * C_i where anchors are always exactly 130 and 150
ECI_boot_mat <- matrix(NA, n_boot, M)
D_ECI_boot_mat <- matrix(NA, n_boot, B)
alpha_ECI_boot_mat <- matrix(NA, n_boot, B)

for (b in 1:n_boot) {
  C_claude_b <- C_boot_mat[b, claude_idx]
  C_gpt5_b <- C_boot_mat[b, gpt5_idx]

  b_eci <- 20 / (C_gpt5_b - C_claude_b)
  a_eci <- 130 - b_eci * C_claude_b

  ECI_boot_mat[b, ] <- a_eci + b_eci * C_boot_mat[b, ]
  D_ECI_boot_mat[b, ] <- a_eci + b_eci * D_boot_mat[b, ]
  alpha_ECI_boot_mat[b, ] <- alpha_boot_mat[b, ] / b_eci
}

# Point estimate ECI (from main fit)
C_claude <- C[claude_idx]
C_gpt5 <- C[gpt5_idx]
b_eci_main <- 20 / (C_gpt5 - C_claude)
a_eci_main <- 130 - b_eci_main * C_claude
ECI <- a_eci_main + b_eci_main * C

# ECI CIs from bootstrap samples
ECI_ci_low <- apply(ECI_boot_mat, 2, quantile, probs = 0.05)
ECI_ci_high <- apply(ECI_boot_mat, 2, quantile, probs = 0.95)

cat("ECI transformation: a =", round(a_eci_main, 4), ", b =", round(b_eci_main, 4), "\n")
cat("Winogrande shift (D_Winogrande raw):", round(shift, 4), "\n")
cat("L2 regularization center (raw C=0) corresponds to ECI =", round(a_eci_main + b_eci_main * (-shift), 2), "\n")
cat("ECI range:", round(range(ECI), 2), "\n")
cat("ECI 90% CI width range:", round(range(ECI_ci_high - ECI_ci_low), 2), "\n")

# Verify anchors have zero CI width
cat("Anchor CI widths: Claude 3.5 Sonnet =", round(ECI_ci_high[claude_idx] - ECI_ci_low[claude_idx], 6),
    ", GPT-5 =", round(ECI_ci_high[gpt5_idx] - ECI_ci_low[gpt5_idx], 6), "\n")

# Update saved CSVs with percentile CIs (both C and ECI)
freq_models <- model_lookup %>%
  mutate(C = C, C_ci_low = C_ci_low, C_ci_high = C_ci_high,
         ECI = ECI, ECI_ci_low = ECI_ci_low, ECI_ci_high = ECI_ci_high)
# Per-sample transformed D and alpha CIs
D_ECI_point <- a_eci_main + b_eci_main * D
D_ECI_ci_low <- apply(D_ECI_boot_mat, 2, quantile, probs = 0.05)
D_ECI_ci_high <- apply(D_ECI_boot_mat, 2, quantile, probs = 0.95)
alpha_ECI_point <- alpha / b_eci_main
alpha_ECI_ci_low <- apply(alpha_ECI_boot_mat, 2, quantile, probs = 0.05)
alpha_ECI_ci_high <- apply(alpha_ECI_boot_mat, 2, quantile, probs = 0.95)

freq_benchmarks <- benchmark_lookup %>%
  mutate(D = D, D_ci_low = D_ci_low, D_ci_high = D_ci_high,
         D_ECI = D_ECI_point, D_ECI_ci_low = D_ECI_ci_low, D_ECI_ci_high = D_ECI_ci_high,
         alpha = alpha, alpha_ci_low = alpha_ci_low, alpha_ci_high = alpha_ci_high,
         alpha_ECI = alpha_ECI_point, alpha_ECI_ci_low = alpha_ECI_ci_low, alpha_ECI_ci_high = alpha_ECI_ci_high)

write_csv(freq_models, "outputs/1/freq_models.csv")
write_csv(freq_benchmarks, "outputs/1/freq_benchmarks.csv")
cat("Updated outputs/1/freq_models.csv, outputs/1/freq_benchmarks.csv with bootstrap percentile CIs\n")

# Save ECI bootstrap samples for trend uncertainty analysis
# Rows = bootstrap samples, Columns = models (in model_lookup order)
colnames(ECI_boot_mat) <- model_lookup$model
saveRDS(ECI_boot_mat, "outputs/1/freq_ECI_samples.rds")
cat("Saved outputs/1/freq_ECI_samples.rds (", nrow(ECI_boot_mat), "x", ncol(ECI_boot_mat), " matrix)\n")

# -----------------------------------------------------------------------------
# Hierarchical bootstrap (resample benchmarks within each LLM)
# Each LLM always appears, but its benchmark scores are resampled
# -----------------------------------------------------------------------------
cat("\nRunning hierarchical bootstrap (", n_boot, "iterations)...\n")

# Pre-compute observation indices per LLM
obs_by_model <- lapply(1:M, function(m) which(model_idx == m))

# Hierarchical bootstrap function
run_hierarchical_bootstrap <- function(b, model_idx, bench_idx, scores, N, M, B,
                                        anchor_idx, anchor_alpha, reg_strength, n_params,
                                        original_params, lower, upper, obs_by_model) {
  # For each LLM, resample its observations with replacement
  boot_idx <- unlist(lapply(obs_by_model, function(idx) {
    sample(idx, length(idx), replace = TRUE)
  }))

  boot_model_idx <- model_idx[boot_idx]
  boot_bench_idx <- bench_idx[boot_idx]
  boot_scores <- scores[boot_idx]

  boot_loss <- function(params) {
    loss_cpp(params, boot_model_idx, boot_bench_idx, boot_scores, M, B, anchor_idx,
             anchor_alpha, reg_strength, n_params)
  }

  boot_grad <- function(params) {
    grad_cpp(params, boot_model_idx, boot_bench_idx, boot_scores, M, B, anchor_idx,
             anchor_alpha, reg_strength, n_params)
  }

  boot_fit <- optim(original_params, boot_loss, boot_grad, method = "L-BFGS-B",
                    lower = lower, upper = upper,
                    control = list(maxit = 1000000, factr = 1e5))

  C_boot <- boot_fit$par[1:M]
  D_boot <- boot_fit$par[(M+1):(M+B)]
  alpha_free_boot <- boot_fit$par[(M+B+1):length(boot_fit$par)]

  alpha_boot <- numeric(B)
  alpha_boot[-anchor_idx] <- alpha_free_boot
  alpha_boot[anchor_idx] <- anchor_alpha

  shift <- D_boot[anchor_idx]
  C_boot <- C_boot - shift
  D_boot <- D_boot - shift

  list(C = C_boot, D = D_boot, alpha = alpha_boot)
}

# Export hierarchical-specific variables to existing cluster
clusterExport(cl, c("run_hierarchical_bootstrap", "obs_by_model"),
              envir = environment())

start_time_h <- Sys.time()

hboot_results <- parLapply(cl, 1:n_boot, function(b) {
  run_hierarchical_bootstrap(b, model_idx, bench_idx, scores, N, M, B,
                             anchor_idx, anchor_alpha, reg_strength, n_params,
                             original_params, lower, upper, obs_by_model)
})

elapsed_h <- difftime(Sys.time(), start_time_h, units = "secs")
cat("Hierarchical bootstrap completed in", round(as.numeric(elapsed_h), 1), "seconds on", n_cores, "cores\n")

# Extract hierarchical bootstrap samples
C_hboot_mat <- matrix(NA, n_boot, M)
for (b in 1:n_boot) {
  C_hboot_mat[b, ] <- hboot_results[[b]]$C
}

# Compute hierarchical ECI per sample
ECI_hboot_mat <- matrix(NA, n_boot, M)
for (b in 1:n_boot) {
  C_claude_b <- C_hboot_mat[b, claude_idx]
  C_gpt5_b <- C_hboot_mat[b, gpt5_idx]
  b_eci <- 20 / (C_gpt5_b - C_claude_b)
  a_eci <- 130 - b_eci * C_claude_b
  ECI_hboot_mat[b, ] <- a_eci + b_eci * C_hboot_mat[b, ]
}

colnames(ECI_hboot_mat) <- model_lookup$model

# Compute hierarchical 90% CIs
ECI_hci_low <- apply(ECI_hboot_mat, 2, quantile, probs = 0.05)
ECI_hci_high <- apply(ECI_hboot_mat, 2, quantile, probs = 0.95)

cat("Hierarchical ECI 90% CI width range:", round(range(ECI_hci_high - ECI_hci_low), 2), "\n")
cat("Anchor CI widths (hierarchical): Claude 3.5 Sonnet =",
    round(ECI_hci_high[claude_idx] - ECI_hci_low[claude_idx], 6),
    ", GPT-5 =", round(ECI_hci_high[gpt5_idx] - ECI_hci_low[gpt5_idx], 6), "\n")

# Save hierarchical ECI samples
saveRDS(ECI_hboot_mat, "outputs/1/freq_ECI_samples_hierarchical.rds")
cat("Saved outputs/1/freq_ECI_samples_hierarchical.rds\n")

# Compare CI widths between standard and hierarchical bootstrap
cat("\n--- Bootstrap CI Width Comparison ---\n")
std_widths <- ECI_ci_high - ECI_ci_low
hier_widths <- ECI_hci_high - ECI_hci_low
cat("Standard bootstrap mean CI width:", round(mean(std_widths), 2), "\n")
cat("Hierarchical bootstrap mean CI width:", round(mean(hier_widths), 2), "\n")
cat("Ratio (hierarchical / standard):", round(mean(hier_widths) / mean(std_widths), 3), "\n")

# Stop the parallel cluster
stopCluster(cl)
cat("Parallel cluster stopped.\n")

# -----------------------------------------------------------------------------
# Compare to Epoch's estimates
# -----------------------------------------------------------------------------
cat("\n", paste(rep("=", 60), collapse = ""), "\n")
cat("Comparing frequentist estimates to Epoch\n")
cat(paste(rep("=", 60), collapse = ""), "\n")

library(patchwork)

# Load Epoch data
epoch_models <- read_csv("raw_data/benchmarked_models.csv", show_col_types = FALSE)
epoch_benchmarks <- read_csv("raw_data/benchmark_data/additional_eci_data/eci_benchmark_difficulties_and_slopes.csv",
                              show_col_types = FALSE)

# Match models by name (Epoch uses base model names, we do too)
epoch_eci <- epoch_models %>%
  select(model = Model, epoch_ECI = eci,
         epoch_ECI_ci_low = eci_ci_low, epoch_ECI_ci_high = eci_ci_high) %>%
  filter(!is.na(epoch_ECI)) %>%
  distinct(model, .keep_all = TRUE)

comparison_models <- freq_models %>%
  inner_join(epoch_eci, by = "model")

cat("Matched", nrow(comparison_models), "models between Frequentist and Epoch\n")

# ECI comparison
eci_cor <- cor(comparison_models$ECI, comparison_models$epoch_ECI)
eci_rmse <- sqrt(mean((comparison_models$ECI - comparison_models$epoch_ECI)^2))
cat("ECI correlation:", round(eci_cor, 4), "\n")
cat("ECI RMSE:", round(eci_rmse, 4), "\n")

# Match benchmarks
epoch_bench <- epoch_benchmarks %>%
  select(benchmark = benchmark_name, epoch_D = edi, epoch_alpha = estimated_slope_scaled) %>%
  filter(!is.na(epoch_D))

comparison_bench <- freq_benchmarks %>%
  inner_join(epoch_bench, by = "benchmark")

cat("Matched", nrow(comparison_bench), "benchmarks between Frequentist and Epoch\n")

# Benchmark parameter correlations
d_cor <- cor(comparison_bench$D, comparison_bench$epoch_D)
alpha_cor <- cor(comparison_bench$alpha, comparison_bench$epoch_alpha)
cat("D (difficulty) correlation:", round(d_cor, 4), "\n")
cat("Alpha (discrimination) correlation:", round(alpha_cor, 4), "\n")

# Create comparison plots
dir.create("outputs/1/plots", showWarnings = FALSE, recursive = TRUE)

# D_ECI and alpha_ECI are already in freq_benchmarks (per-sample transformed)
# Just use them directly from the join

# Benchmark parameter correlations on ECI scale
d_cor <- cor(comparison_bench$D_ECI, comparison_bench$epoch_D)
alpha_cor <- cor(comparison_bench$alpha_ECI, comparison_bench$epoch_alpha)
cat("D (difficulty, ECI scale) correlation:", round(d_cor, 4), "\n")
cat("Alpha (discrimination, ECI scale) correlation:", round(alpha_cor, 4), "\n")

# ECI scatterplot (LLM-level)
p_eci <- ggplot(comparison_models, aes(x = epoch_ECI, y = ECI)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
  geom_point(alpha = 0.6) +
  labs(title = "LLM Capability (ECI)",
       subtitle = sprintf("Correlation = %.3f", eci_cor),
       x = "Epoch ECI", y = "Replication ECI") +
  scale_x_continuous(limits = c(50, NA), expand = expansion(mult = c(0, 0.05))) +
  scale_y_continuous(limits = c(50, NA), expand = expansion(mult = c(0, 0.05))) +
  theme_light(base_size = 20) +
  theme(plot.title = element_text(size = 18), plot.subtitle = element_text(size = 16), axis.title = element_text(size = 16))

# D scatterplot (benchmark-level)
p_d <- ggplot(comparison_bench, aes(x = epoch_D, y = D_ECI)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
  geom_point(alpha = 0.6) +
  labs(title = "Benchmark Difficulty",
       subtitle = sprintf("Correlation = %.3f", d_cor),
       x = "Epoch Difficulty (D)", y = "Replication Difficulty (D)") +
  theme_light(base_size = 20) +
  theme(plot.title = element_text(size = 18), plot.subtitle = element_text(size = 16), axis.title = element_text(size = 16))

# Alpha scatterplot (benchmark-level)
p_alpha <- ggplot(comparison_bench, aes(x = epoch_alpha, y = alpha_ECI)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray50") +
  geom_point(alpha = 0.6) +
  labs(title = "Benchmark Discrimination",
       subtitle = sprintf("Correlation = %.3f", alpha_cor),
       x = "Epoch Discrimination (Alpha)", y = "Replication Discrimination (Alpha)") +
  scale_x_continuous(limits = c(0, 0.25), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 0.25), expand = c(0, 0)) +
  theme_light(base_size = 20) +
  theme(plot.title = element_text(size = 18), plot.subtitle = element_text(size = 16), axis.title = element_text(size = 16))

p_comparison <- p_eci + p_d + p_alpha +
  plot_annotation(title = "Replication vs Epoch Parameter Estimates",
                  theme = theme(plot.title = element_text(size = 24)))
ggsave("outputs/1/plots/freq_vs_epoch_params.png", p_comparison, width = 14, height = 5, dpi = 150)
cat("Saved outputs/1/plots/freq_vs_epoch_params.png\n")

# -----------------------------------------------------------------------------
# SOTA Forest Plot (Frequentist vs Epoch only)
# Matches the design from 2B_combine_results.R forest plots
# -----------------------------------------------------------------------------
cat("\nCreating SOTA forest plot...\n")

# Load Epoch CI data
epoch_results <- epoch_models %>%
  select(model = Model, epoch_ECI = eci,
         epoch_ci_low = eci_ci_low, epoch_ci_high = eci_ci_high) %>%
  distinct()

# Get release dates
model_meta <- epoch_models %>%
  select(model = Model, release_date = `Version release date`) %>%
  mutate(release_date = as.Date(release_date)) %>%
  group_by(model) %>%
  summarise(release_date = min(release_date, na.rm = TRUE), .groups = "drop")

# Merge epoch CIs into comparison_models
comparison_models_full <- comparison_models %>%
  left_join(epoch_results %>% select(model, epoch_ci_low, epoch_ci_high), by = "model")

# Identify SOTA models (models that were best at time of release)
sota_data <- comparison_models_full %>%
  left_join(model_meta, by = "model") %>%
  filter(!is.na(release_date)) %>%
  arrange(release_date, desc(epoch_ECI)) %>%
  mutate(
    freq_sota = ECI > lag(cummax(ECI),default = 120),
    epoch_sota = epoch_ECI > lag(cummax(epoch_ECI),default = 120)
  ) %>%
  filter(epoch_sota)

cat("Found", nrow(sota_data), "SOTA models\n")

# Define methods and colors
methods_to_plot <- c("Replication (Simple Bootstrap)", "Replication (Hierarchical Bootstrap)", "Epoch Results")
method_colors <- c("Replication (Simple Bootstrap)" = "#3498DB",
                   "Replication (Hierarchical Bootstrap)" = "#F39C12",
                   "Epoch Results" = "#E74C3C")

# Build long-format data for each method
sota_long_list <- list()

# Replication (standard bootstrap)
sota_long_list[["Replication (simple bootstrap)"]] <- sota_data %>%
  select(model, release_date,
         eci = ECI, ci_low = ECI_ci_low, ci_high = ECI_ci_high) %>%
  mutate(method = "Replication (Simple Bootstrap)")

# Replication (hierarchical bootstrap) — same point estimate, different CIs
sota_long_list[["Replication (Hierarchical Bootstrap)"]] <- sota_data %>%
  mutate(hci_low = ECI_hci_low[model_idx],
         hci_high = ECI_hci_high[model_idx]) %>%
  select(model, release_date,
         eci = ECI, ci_low = hci_low, ci_high = hci_high) %>%
  mutate(method = "Replication (Hierarchical Bootstrap)")

# Epoch (with CIs)
sota_long_list[["Epoch Results"]] <- sota_data %>%
  select(model, release_date,
         eci = epoch_ECI, ci_low = epoch_ci_low, ci_high = epoch_ci_high) %>%
  mutate(method = "Epoch Results")

sota_plot_data <- bind_rows(sota_long_list)
sota_plot_data$method <- factor(sota_plot_data$method, levels = methods_to_plot)

# Create model labels with date
sota_plot_data <- sota_plot_data %>%
  mutate(model_label = paste0(substr(model, 1, 30), " (", format(release_date, "%Y-%m-%d"), ")"))

# Order by release date (oldest at bottom, newest at top)
model_order <- sota_data %>%
  arrange(release_date) %>%
  mutate(model_label = paste0(substr(model, 1, 30), " (", format(release_date, "%Y-%m-%d"), ")")) %>%
  pull(model_label)
sota_plot_data$model_label <- factor(sota_plot_data$model_label, levels = model_order)

# Y-offsets for dodging — tight spacing so bars for same LLM are close together
n_methods <- length(methods_to_plot)
y_offsets <- seq(-0.2, 0.2, length.out = n_methods)
names(y_offsets) <- methods_to_plot

sota_plot_data <- sota_plot_data %>%
  mutate(y_offset = y_offsets[as.character(method)])

p_sota <- ggplot(sota_plot_data, aes(y = model_label, color = method)) +
  geom_errorbarh(aes(xmin = ci_low, xmax = ci_high),
                 height = 0.15, linewidth = 0.7,
                 position = position_nudge(y = sota_plot_data$y_offset), na.rm = TRUE) +
  geom_point(aes(x = eci), size = 2,
             position = position_nudge(y = sota_plot_data$y_offset), na.rm = TRUE) +
  scale_color_manual(values = method_colors) +
  labs(title = "SOTA Model ECI Results",
       subtitle = "Showing 90% bootstrap CIs",
       x = "ECI Score", y = "") +
  theme_light(base_size = 20) +
  theme(axis.text.y = element_text(size = 16),
        legend.position = c(0.99, 0.01),
        legend.justification = c(1, 0),
        legend.background = element_rect(fill = alpha("white", 0.9), color = "grey50"),
        legend.title = element_blank(),
        legend.text = element_text(size = 15)) +
  guides(color = guide_legend(ncol = 1))

ggsave("outputs/1/plots/sota_forest_freq_epoch.png", p_sota,
       width = 12, height = max(8, nrow(sota_data) * 0.4), dpi = 150)
cat("Saved outputs/1/plots/sota_forest_freq_epoch.png\n")

# Save comparison data (transformed scale only, with Epoch CIs)
comparison_models_out <- comparison_models %>%
  select(model, model_idx,
         ECI, ECI_ci_low, ECI_ci_high,
         epoch_ECI, epoch_ECI_ci_low, epoch_ECI_ci_high)
write_csv(comparison_models_out, "outputs/1/freq_vs_epoch_models.csv")

comparison_bench_out <- comparison_bench %>%
  select(benchmark, benchmark_idx,
         D_ECI, D_ECI_ci_low, D_ECI_ci_high,
         alpha_ECI, alpha_ECI_ci_low, alpha_ECI_ci_high,
         epoch_D, epoch_alpha)
write_csv(comparison_bench_out, "outputs/1/freq_vs_epoch_benchmarks.csv")
cat("Saved comparison CSVs to outputs/1/ (transformed scale only)\n")
