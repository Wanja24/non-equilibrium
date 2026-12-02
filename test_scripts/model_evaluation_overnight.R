# Model evaluation on train and test sets ----
# Evaluates one or more fitted sdmTMB models on any number of datasets
# (train and test sets) and returns one row of metrics per model x dataset.

# Libraries ----
library(sdmTMB)
library(arrow)    # read_parquet()
library(tweedie)  # dtweedie(), tweedie.dev()

setwd("/Users/Wanja/Documents/non-equilibrium_data")

# 1. Settings ----
response   <- "Npp" # or RUE
chunk      <- 5e5   # rows per predict() call (limits memory use)
ll_n       <- 2e5   # rows used for the Tweedie log-likelihood (dtweedie is slow); Inf = all

# 2. Load data ----
# Add or remove names here; everything below adapts.
dir_tab   <- "tables_wgs84_allyears"
set_names <- c("train", "test1", "test2", "test3")

read_set <- function(name) {
  f <- sprintf("table_wgs84_2002-2023_%s_50000px_seed42.parquet", name)
  as.data.frame(read_parquet(file.path(dir_tab, f)))
}

# Only needed if the parquet files were NOT already scaled in the other script
# scaling_params <- read.csv(file.path(dir_tab, "scaling_params_train_100000px_seed42.csv"))

# 3. Load models ----

output_folder <- "output/output_overnight_v2"
mod_names <- c("vegmod7_wiggly_withoutSpace_small_20261114")
models <- setNames(
  lapply(mod_names, function(m) readRDS(file.path(output_folder, paste0(m, ".rds")))),
  mod_names
)

# `datasets` is shared by all models. If models were trained on different train
# sets, make it a list of lists instead, keyed by model name:
# datasets <- list(mod2 = list(train = ..., test1 = ...), mod3 = list(train = ..., test1 = ...))

# 4. Helper functions ----
predict_chunked <- function(fit, newdata, chunk) {
  idx <- split(seq_len(nrow(newdata)), ceiling(seq_len(nrow(newdata)) / chunk))
  unlist(lapply(idx, function(i) {
    predict(fit, newdata = newdata[i, , drop = FALSE], type = "response")$est
  }), use.names = FALSE)
}

evaluate <- function(fit, d, response = "Npp") {
  mu <- predict_chunked(fit, d, chunk)
  y  <- d[[response]]
  ok <- is.finite(mu) & is.finite(y)
  
  # keep the full prediction vector, row-aligned with `d` (NA where not finite)
  preds <- data.frame(
    row_id      = seq_len(nrow(d)),
    location_id = d$location_id,
    year        = d$year,
    obs         = y,
    pred        = mu
  )
  
  y <- y[ok]; mu <- mu[ok]
  
  rp  <- tidy(fit, "ran_pars")
  phi <- rp$estimate[rp$term == "phi"]
  p   <- rp$estimate[rp$term == "tweedie_p"]
  i   <- if (length(y) > ll_n) sample.int(length(y), ll_n) else seq_along(y)
  
  metrics <- data.frame(
    loglik = mean(log(dtweedie(y[i], mu = mu[i], phi = phi, power = p)), na.rm = TRUE),
    rmse   = sqrt(mean((y - mu)^2)),
    mae    = mean(abs(y - mu))
  )
  list(metrics = metrics, preds = preds)
}

# 5. Run evaluation, saving after every model x dataset ----
set.seed(1)
stamp <- format(Sys.Date(), "%Y%m%d")

diag_folders <- setNames(file.path(output_folder, paste0(mod_names, "_diagnostics")), mod_names)
for (f in diag_folders) dir.create(f, showWarnings = FALSE, recursive = TRUE)

results_list <- list()

for (s in set_names) {
  d <- read_set(s)                       # only this dataset is in memory
  
  for (mod_name in mod_names) {
    message(format(Sys.time(), "%H:%M:%S"), "  ", mod_name, " on ", s)
    r <- evaluate(models[[mod_name]], d, response)
    
    metrics <- cbind(model = mod_name, dataset = s, r$metrics)
    preds   <- cbind(model = mod_name, dataset = s, r$preds)
    
    # predictions: one file per model x dataset, written immediately
    write_parquet(preds,
                  file.path(diag_folders[[mod_name]],
                            sprintf("model_evaluation_predictions_%s_%s_%s.parquet", mod_name, s, stamp)))
    
    # metrics: cumulative csv per model, rewritten after each dataset
    results_list[[paste(mod_name, s)]] <- metrics
    res_mod <- do.call(rbind, results_list[startsWith(names(results_list), paste0(mod_name, " "))])
    write.csv(res_mod,
              file.path(diag_folders[[mod_name]], sprintf("model_evaluation_%s_%s.csv", mod_name, stamp)),
              row.names = FALSE)
    
    rm(r, preds, metrics); gc()
  }
  
  rm(d); gc()                            # free the dataset before loading the next
}

# 6. Combined output across models ----
results <- do.call(rbind, results_list)
rownames(results) <- NULL
print(results, digits = 4)

write.csv(results,
          file.path(output_folder, sprintf("model_evaluation_all_models_%s.csv", stamp)),
          row.names = FALSE)
