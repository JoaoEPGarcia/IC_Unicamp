# Portfolio optimisation strategies — R
# RiskPortfolios 2.1.7 + HierPortfolios 1.0.2
#
# Reads ONLY from data/ (canonical CSVs from 00_generate_data.py).
# Never recomputes cov from scratch; uses cov_sample.csv.
#
# Strategies
# ----------
# 1. MinVar   – optimalPortfolio  type='minvol', constraint='lo'
# 2. ERC      – optimalPortfolio  type='erc',    constraint='lo'
# 3. InvVol   – optimalPortfolio  type='invvol'  (naturally long-only)
# 4. MeanVar  – optimalPortfolio  type='mv',     constraint='lo', gamma=2
#               Objective: minimize gamma/2 * w'Sw - mu'w
#               = maximize mu'w - (gamma/2)*w'Sw   [identical to Python l=2]
# 5. HRP      – HierPortfolios::HRP_Portfolio  linkage='single'
# 6. HERC     – HierPortfolios::HERC_Portfolio linkage='ward'
#
# Outputs
# -------
# results/weights_r.csv
# results/params_r.txt
# figures/dendrogram_r_hrp.pdf / .png
# results/versions.txt  (appended)

suppressPackageStartupMessages({
  library(RiskPortfolios)
  library(HierPortfolios)
})

# ---------------------------------------------------------------------------
# Paths — script runs from project root
# ---------------------------------------------------------------------------
ROOT    <- "."
DATA    <- file.path(ROOT, "data")
RES     <- file.path(ROOT, "results")
FIG     <- file.path(ROOT, "figures")

# ---------------------------------------------------------------------------
# Load canonical data
# ---------------------------------------------------------------------------
returns_df <- read.csv(file.path(DATA, "returns.csv"), row.names = 1,
                       check.names = FALSE)
mu_df      <- read.csv(file.path(DATA, "mu_sample.csv"), row.names = 1,
                       check.names = FALSE)
cov_df     <- read.csv(file.path(DATA, "cov_sample.csv"), row.names = 1,
                       check.names = FALSE)

# Enforce alphabetical asset order (must match Python output exactly)
assets <- sort(colnames(returns_df))
returns_mat <- as.matrix(returns_df[, assets])   # (1000 x 10)
mu_vec      <- mu_df[assets, "mu"]               # named numeric vector
names(mu_vec) <- assets
cov_mat     <- as.matrix(cov_df[assets, assets]) # (10 x 10)

cat("Assets:", paste(assets, collapse=", "), "\n")
cat(sprintf("Shape: returns=%dx%d  mu=%d  cov=%dx%d\n",
            nrow(returns_mat), ncol(returns_mat),
            length(mu_vec), nrow(cov_mat), ncol(cov_mat)))

# ---------------------------------------------------------------------------
# Sanity check: R's cov() must match cov_sample.csv (diff < 1e-8)
# ---------------------------------------------------------------------------
cov_r    <- cov(returns_mat)   # ddof = N-1, same as Python pandas.cov()
max_diff <- max(abs(cov_r - cov_mat))
cat(sprintf("\nSanity check: max |cov(R) - cov_sample.csv| = %.2e\n", max_diff))
if (max_diff > 1e-8) {
  stop(sprintf("COVARIANCE MISMATCH: %.2e  — possible ddof/normalisation difference!", max_diff))
}
cat("  [OK] covariances match to within floating-point precision.\n\n")

# ---------------------------------------------------------------------------
# GAMMA (risk aversion) — must match Python script (l=2)
# Objective: minimize (gamma/2)*w'Sigma*w - mu'w
#          = maximize mu'w - (gamma/2)*w'Sigma*w
# ---------------------------------------------------------------------------
GAMMA <- 2

# ---------------------------------------------------------------------------
# 1. Minimum Variance
# ---------------------------------------------------------------------------
cat("--- 1. MinVar ---\n")
w_minvar <- optimalPortfolio(
  Sigma   = cov_mat,
  control = list(type = "minvol", constraint = "lo")
)
names(w_minvar) <- assets
cat("  weights:\n"); print(round(w_minvar, 6))

# ---------------------------------------------------------------------------
# 2. ERC
# ---------------------------------------------------------------------------
cat("\n--- 2. ERC ---\n")
w_erc <- optimalPortfolio(
  Sigma   = cov_mat,
  control = list(type = "erc", constraint = "lo")
)
names(w_erc) <- assets
cat("  weights:\n"); print(round(w_erc, 6))

# ---------------------------------------------------------------------------
# 3. Inverse Volatility
# ---------------------------------------------------------------------------
cat("\n--- 3. InvVol ---\n")
w_invvol <- optimalPortfolio(
  Sigma   = cov_mat,
  control = list(type = "invvol")
)
names(w_invvol) <- assets
cat("  weights:\n"); print(round(w_invvol, 6))

# ---------------------------------------------------------------------------
# 4. Mean-Variance (gamma = GAMMA)
# ---------------------------------------------------------------------------
cat(sprintf("\n--- 4. MeanVar (gamma=%g) ---\n", GAMMA))
w_meanvar <- optimalPortfolio(
  Sigma   = cov_mat,
  mu      = mu_vec,
  control = list(type = "mv", constraint = "lo", gamma = GAMMA)
)
names(w_meanvar) <- assets
cat("  weights:\n"); print(round(w_meanvar, 6))

# ---------------------------------------------------------------------------
# 5. HRP  (linkage = single)
# ---------------------------------------------------------------------------
cat("\n--- 5. HRP (linkage=single) ---\n")
hrp_res <- HRP_Portfolio(covar = cov_mat, linkage = "single", graph = FALSE)
w_hrp   <- hrp_res$weights
names(w_hrp) <- rownames(hrp_res)[seq_along(w_hrp)]
# Re-align to alphabetical order (HRP may reorder internally)
w_hrp <- w_hrp[assets]
cat("  weights:\n"); print(round(w_hrp, 6))

# ---------------------------------------------------------------------------
# 6. HERC  (linkage = ward)
# HERC_Portfolio returns a list: [[1]] = weight data.frame, [[2]] = n_clusters
# Internally "ward" -> "ward.D2" (documented in source)
# ---------------------------------------------------------------------------
cat("\n--- 6. HERC (linkage=ward) ---\n")
herc_res  <- HERC_Portfolio(covar = cov_mat, linkage = "ward",  graph = FALSE)
herc_wdf  <- herc_res[[1]]     # data.frame, rows = assets, col = "weights"
n_clust   <- herc_res[[2]]
w_herc    <- herc_wdf$weights
names(w_herc) <- rownames(herc_wdf)
w_herc <- w_herc[assets]
cat(sprintf("  (optimal n_clusters = %d)\n", n_clust))
cat("  weights:\n"); print(round(w_herc, 6))

# ---------------------------------------------------------------------------
# Assemble and verify weight table
# ---------------------------------------------------------------------------
weights <- data.frame(
  MinVar  = w_minvar,
  ERC     = w_erc,
  InvVol  = w_invvol,
  MeanVar = w_meanvar,
  HRP     = w_hrp,
  HERC    = w_herc,
  row.names = assets,
  check.names = FALSE
)

cat("\n========== WEIGHTS (6 d.p.) ==========\n")
print(round(weights, 6))
cat("--------------------------------------\n")
col_sums <- colSums(weights)
cat("Column sums:", paste(names(col_sums), round(col_sums, 8), sep="=", collapse="  "), "\n")

# Save
weights$Asset <- rownames(weights)
weights <- weights[, c("Asset", "MinVar", "ERC", "InvVol", "MeanVar", "HRP", "HERC")]
write.csv(weights, file.path(RES, "weights_r.csv"), row.names = FALSE, quote = FALSE)
cat("\nSaved: results/weights_r.csv\n")

# ---------------------------------------------------------------------------
# Dendrogram — HRP linkage=single
# ---------------------------------------------------------------------------
save_dend <- function(path) {
  HRP_Portfolio(covar = cov_mat, linkage = "single", graph = TRUE)
  title(main = "HRP Dendrogram (Pearson / single linkage) — R",
        xlab = "", ylab = "Distance")
}

pdf(file.path(FIG, "dendrogram_r_hrp.pdf"), width = 12, height = 5)
save_dend()
dev.off()

png(file.path(FIG, "dendrogram_r_hrp.png"), width = 12, height = 5,
    units = "in", res = 300)
save_dend()
dev.off()
cat("Saved: figures/dendrogram_r_hrp.pdf/.png\n")

# ---------------------------------------------------------------------------
# Parameter log
# ---------------------------------------------------------------------------
params_text <- paste0(
  "# Parameters — r/02_r_strategies.R\n",
  "# R ", R.version$version.string, "\n",
  "# RiskPortfolios ", as.character(packageVersion("RiskPortfolios")), "\n",
  "# HierPortfolios ", as.character(packageVersion("HierPortfolios")), "\n",
  "\n",
  "[data]\n",
  "returns  = data/returns.csv\n",
  "mu       = data/mu_sample.csv\n",
  "cov      = data/cov_sample.csv  (loaded directly, ddof=1 = R cov() default)\n",
  "\n",
  "[sanity check]\n",
  sprintf("max |cov(R) - cov_sample.csv| = %.2e  (threshold 1e-8)\n", max_diff),
  "\n",
  "[optimalPortfolio strategies]\n",
  "  MinVar  : type='minvol', constraint='lo'\n",
  "  ERC     : type='erc',    constraint='lo'\n",
  "  InvVol  : type='invvol'  (no constraint — invvol is naturally non-negative)\n",
  sprintf("  MeanVar : type='mv',     constraint='lo', gamma=%g\n", GAMMA),
  "            Objective: minimize (gamma/2)*w'Sigma*w - mu'w\n",
  "            = maximize mu'w - (gamma/2)*w'Sigma*w\n",
  "            IDENTICAL to Python: obj='Utility', l=2\n",
  "            Solver: quadprog::solve.QP\n",
  "\n",
  "[HierPortfolios strategies]\n",
  "  HRP  : HRP_Portfolio(covar, linkage='single')\n",
  "  HERC : HERC_Portfolio(covar, linkage='ward')  -- internally uses ward.D2\n",
  sprintf("         optimal n_clusters (Gap index) = %d\n", n_clust)
)
writeLines(params_text, file.path(RES, "params_r.txt"))
cat("Saved: results/params_r.txt\n")

# ---------------------------------------------------------------------------
# Append R version info to results/versions.txt
# ---------------------------------------------------------------------------
ver_lines <- c(
  "",
  "# ---- R session info ----",
  paste("#", Sys.time()),
  paste("R:", R.version$version.string),
  paste("RiskPortfolios:", as.character(packageVersion("RiskPortfolios"))),
  paste("HierPortfolios:", as.character(packageVersion("HierPortfolios"))),
  paste("quadprog:", as.character(packageVersion("quadprog"))),
  paste("fastcluster:", as.character(packageVersion("fastcluster"))),
  paste("nloptr:", as.character(packageVersion("nloptr")))
)
cat(paste(ver_lines, collapse = "\n"), "\n",
    file = file.path(RES, "versions.txt"), append = TRUE)
cat("Appended R versions to results/versions.txt\n")

cat("\nDone.\n")
