# ---- Extract residuals for restrend analysis ----

# Choose model
setwd("/Users/Wanja/Documents/non-equilibrium_data")
folder <- "output/output_overnight_v2"
mod_name <- "vegmod8_wiggly_withoutYear_withoutSpace_small_20261126"

# Load model
mod_path <- file.path(folder, paste0(mod_name, ".rds"))
mod <- readRDS(mod_path)

# Load dharma residuals
r2_path <- file.path(folder, paste0(mod_name, "_diagnostics/r2_dharma_residuals.rds"))
r2 <- readRDS(r2_path)

# Convert dharma residuals to normally distributed residuals
n <- 500
u <- pmin(pmax(r2$scaledResiduals, 1 / (2 * n)), 1 - 1 / (2 * n))  # avoid +-Inf
r2_norm <- qnorm(u)
hist(r2_norm)

# Save data and residuals in a dataframe
out <- mod$data
out$resid <- r2_norm

# Save as csv
write.csv(out[, c("location_id", "year", "resid")],
          file.path(folder, paste0(mod_name, "_diagnostics/residuals.csv")), row.names = FALSE)
