# Correlogram 

# ---- Load data ----

# Load libraries
library(stats)
library(geosphere)
library(vegan)

# Set the working directory and import the data.
setwd("/Users/Wanja/Documents/non-equilibrium_data")

# File paths
output_folder <- "output/output_overnight_v2"
mod_name <- "vegmod7_wiggly_withoutSpace_small_20261114"
diag_folder <- file.path(output_folder, paste0(mod_name, "_diagnostics"))

# Read model
mod <- readRDS(file.path(output_folder, paste0(mod_name, ".rds")))
#mod$data

# Read dharma residuals
r2 <- readRDS(file.path(diag_folder, "r2_dharma_residuals.rds"))
#hist(r2$scaledResiduals)


# ---- Combine data ----

# Check that order of model data and residuals is the same
# Observed response stored in the DHARMa object should equal the response column in the data
resp_name <- all.vars(formula(mod))[1]
all.equal(as.numeric(r2$observedResponse), as.numeric(mod$data[[resp_name]]))

# Combine data and residuals (after the alignment checks)
dat <- mod$data
dat$res <- r2$scaledResiduals


# ---- Take sample ----

# Years
years <- sort(unique(dat$year))

# Sample locations once
set.seed(42)
all_locs <- unique(dat$location_id)
locs <- sample(all_locs, min(1000, length(all_locs)))

dat_s <- dat[dat$location_id %in% locs, ]
dat_s <- dat_s[order(dat_s$year, dat_s$location_id), ]


# ---- Calculate geographic distance matrix and choose distance classes

# Geographic distance matrix, computed once
loc_coords <- dat_s[dat_s$year == years[1], c("location_id", "longitude", "latitude")]
geo_dist <- distm(loc_coords[, c("longitude", "latitude")], fun = distHaversine) / 1000  # km
dimnames(geo_dist) <- list(loc_coords$location_id, loc_coords$location_id)
geo_dist[1:5, 1:5]  # preview

# Long format: lower triangle only (no self-pairs, no duplicates)
lt <- which(lower.tri(geo_dist), arr.ind = TRUE)
dist_long <- data.frame(
  location_1  = rownames(geo_dist)[lt[, 1]],
  location_2  = colnames(geo_dist)[lt[, 2]],
  distance_km = geo_dist[lt]
)
head(dist_long)
summary(dist_long$distance_km)

# Distribution of distances: up to 20000 km apart
hist(dist_long$distance_km, breaks = 30, col = "grey70", border = "white",
     main = "Distribution of pairwise distances between sampled locations",
     xlab = "Distance (km)")

# Set common distance classes for correlogram
breaks <- seq(0, 15000, by = 2500)   # kilometres; adjust to your study extent; look at near dists: seq(0, 4000, by = 1000)
table(cut(dist_long$distance_km, breaks = breaks))


# ---- Calculate residual distance matrix and mantel correlogram for each year ----

# Mantel correlogram per year
# Computes distances of residuals for each year and a mantel correlogram based 
# on the residual distances and geographic distances
corr_list <- lapply(years, function(y) {
  d <- dat_s[dat_s$year == y, ]
  stopifnot(identical(d$location_id, loc_coords$location_id))  # same order as geo_dist
  mantel.correlog(dist(d$res), geo_dist,
                  break.pts = breaks, cutoff = FALSE, nperm = 999)
})

# Summarise across years
r_mat <- sapply(corr_list, function(m) m$mantel.res[, "Mantel.cor"])
p_mat <- sapply(corr_list, function(m) m$mantel.res[, "Pr(corrected)"])
mids  <- corr_list[[1]]$mantel.res[, "class.index"]

colnames(r_mat) <- colnames(p_mat) <- years
sig_mat <- p_mat < 0.05
sig_mat[is.na(sig_mat)] <- FALSE        # classes without pairs count as not significant

n_sig   <- rowSums(sig_mat)             # number of years with significant autocorrelation per class
n_years <- length(years)
sig_table <- data.frame(distance_km = mids, n_years_significant = n_sig,
                        n_years_total = n_years)
print(sig_table)

ylim_r <- range(r_mat, na.rm = TRUE)


# ---- 1. Panel plot: one correlogram per year ----
n_col <- ceiling(sqrt(n_years))
n_row <- ceiling(n_years / n_col)

png(file.path(diag_folder, paste0(mod_name, "_mantel_correlogram_panel.png")),
    width = 2.2 * n_col, height = 2.0 * n_row, units = "in", res = 300)
par(mfrow = c(n_row, n_col), mar = c(2, 2, 1.5, 0.5), oma = c(3, 3, 0, 0))
for (i in seq_len(n_years)) {
  plot(mids, r_mat[, i], type = "b", pch = 21, lty = 1, ylim = ylim_r,
       bg = ifelse(sig_mat[, i], "black", "white"),
       main = years[i], cex.main = 0.9, xlab = "", ylab = "")
  abline(h = 0, lty = 2, col = "grey50")
}
mtext("Distance class (km)", side = 1, outer = TRUE, line = 1.5)
mtext("Mantel r", side = 2, outer = TRUE, line = 1.5)
dev.off()

# ---- 2. Combined plot: all years + average ----
r_mean <- rowMeans(r_mat, na.rm = TRUE)
pt_bg  <- ifelse(n_sig == n_years, "black",
                 ifelse(n_sig > 0, "grey60", "white"))

png(file.path(diag_folder, paste0(mod_name, "_mantel_correlogram_combined.png")),
    width = 6, height = 4.5, units = "in", res = 300)
matplot(mids, r_mat, type = "l", lty = 1, col = adjustcolor("grey40", 0.4),
        xlab = "Distance class (km)", ylab = "Mantel r", ylim = ylim_r)
abline(h = 0, lty = 2)
lines(mids, r_mean, lwd = 3)
points(mids, r_mean, pch = 21, bg = pt_bg, col = "black", cex = 1.4)
legend("topright", pch = 21, pt.bg = c("black", "grey60", "white"), pt.cex = 1.4,
       legend = c("Significant in all years", "Significant in some years",
                  "Significant in no year"),
       bty = "n", cex = 0.8)
dev.off()

# ---- 3. Save objects ----
saveRDS(corr_list, file.path(diag_folder, paste0(mod_name, "_mantel_corr_list.rds")))
write.csv(sig_table, file.path(diag_folder, paste0(mod_name, "_mantel_n_years_significant.csv")),
          row.names = FALSE)

