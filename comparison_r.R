# comparison_r.R
# ==============================================================
# Validação de bibliotecas de otimização de portfólio em R.
#
# Compara RiskPortfolios vs. cálculo analítico (ground truth).
# Lê a mesma Σ e μ exportadas pelo script Python para garantir
# comparabilidade entre as duas linguagens.
#
# Instalação das dependências:
#   install.packages(c("RiskPortfolios", "HierPortfolios"))
#
# Execução:
#   Rscript comparison_r.R
#
# Pré-requisito:
#   Rodar comparison_python.py primeiro para gerar data/sigma.csv e data/mu.csv
# ==============================================================

# ============================================================
# 0. CARREGAR DEPENDÊNCIAS
# ============================================================
suppressPackageStartupMessages({
  library(RiskPortfolios)
  # HierPortfolios: usado como alternativa se RiskPortfolios não suportar um método
  if (requireNamespace("HierPortfolios", quietly = TRUE)) {
    library(HierPortfolios)
    hier_available <- TRUE
  } else {
    hier_available <- FALSE
    message("HierPortfolios não instalado; usando apenas RiskPortfolios.")
  }
})

dir.create("data",    showWarnings = FALSE, recursive = TRUE)
dir.create("results", showWarnings = FALSE, recursive = TRUE)

# ============================================================
# 1. CARREGAR DADOS COMPARTILHADOS (gerados pelo script Python)
# ============================================================
# Se os CSVs não existirem, gera localmente com set.seed(42).
# Os valores devem ser idênticos aos do Python (mesma semente).

if (file.exists("data/sigma.csv") && file.exists("data/mu.csv")) {
  Sigma <- as.matrix(read.csv("data/sigma.csv", header = FALSE))
  mu    <- as.numeric(read.csv("data/mu.csv",    header = FALSE))
  cat("Matriz Σ e vetor μ carregados de data/sigma.csv e data/mu.csv\n")
} else {
  # Fallback: gera os mesmos dados com set.seed(42)
  # ATENÇÃO: a geração de números aleatórios em R e Python NÃO é idêntica.
  # Execute o script Python primeiro para garantir dados compartilhados.
  set.seed(42)
  n <- 10L
  A <- matrix(rnorm(n * n), nrow = n, ncol = n)
  Sigma <- (A %*% t(A)) / n + diag(0.01, n)
  mu <- runif(n, min = 0.05, max = 0.15)
  warning("Usando dados gerados localmente (R). Execute Python primeiro para dados idênticos!")
}

n           <- nrow(Sigma)
asset_names <- sprintf("Asset_%02d", seq_len(n))
rownames(Sigma) <- asset_names
colnames(Sigma) <- asset_names
names(mu)       <- asset_names

cat(sprintf("\nNúmero de ativos : %d\n", n))
cat(sprintf("μ (%%)            : %s\n", paste(round(mu * 100, 2), collapse = ", ")))

# ============================================================
# 2. GROUND TRUTH ANALÍTICO — GMVP (fórmula fechada)
# ============================================================
# w* = Σ⁻¹·1 / (1ᵀ·Σ⁻¹·1)
# σ²* = 1 / (1ᵀ·Σ⁻¹·1)

ones       <- rep(1, n)
Sigma_inv  <- solve(Sigma)
denom      <- as.numeric(t(ones) %*% Sigma_inv %*% ones)

w_gmvp_analytic   <- as.numeric(Sigma_inv %*% ones) / denom
var_gmvp_analytic  <- 1.0 / denom
vol_gmvp_analytic  <- sqrt(var_gmvp_analytic)
ret_gmvp_analytic  <- as.numeric(mu %*% w_gmvp_analytic)
sharpe_gmvp_analytic <- ret_gmvp_analytic / vol_gmvp_analytic

cat("\n", strrep("=", 65), "\n", sep = "")
cat("GROUND TRUTH ANALÍTICO — GMVP (Fórmula Fechada)\n")
cat(strrep("-", 65), "\n", sep = "")
df_analytic <- data.frame(Peso_Analitico = w_gmvp_analytic, row.names = asset_names)
print(format(df_analytic, digits = 8, nsmall = 8))
cat(sprintf("\n  Variância mínima : %.8f\n", var_gmvp_analytic))
cat(sprintf("  Volatilidade     : %.8f\n", vol_gmvp_analytic))
cat(sprintf("  Retorno esperado : %.8f\n", ret_gmvp_analytic))
cat(sprintf("  Sharpe ratio     : %.8f\n", sharpe_gmvp_analytic))
cat(sprintf("  Soma dos pesos   : %.10f\n", sum(w_gmvp_analytic)))

# ============================================================
# 3. FUNÇÃO AUXILIAR: métricas de portfólio
# ============================================================
portfolio_metrics <- function(w, Sigma, mu, rf = 0.02) {
  w   <- as.numeric(w)
  var <- as.numeric(t(w) %*% Sigma %*% w)
  vol <- sqrt(var)
  ret <- as.numeric(mu %*% w)
  sharpe <- (ret - rf) / vol
  list(Variancia = var, Volatilidade = vol, Retorno = ret, Sharpe = sharpe)
}

rf <- 0.02  # taxa livre de risco (2% ao ano)

results_list <- list()

# ============================================================
# 4.1 GMVP — Global Minimum Variance Portfolio
# ============================================================
w_gmvp_rp <- tryCatch(
  optimalPortfolio(
    Sigma     = Sigma,
    mu        = mu,
    control   = list(type = "minvol", constraint = "lo")
  ),
  error = function(e) { message("GMVP erro: ", e$message); NULL }
)

if (!is.null(w_gmvp_rp)) {
  m <- portfolio_metrics(w_gmvp_rp, Sigma, mu, rf)
  results_list[["GMVP_RiskPortfolios"]] <- c(
    setNames(as.numeric(w_gmvp_rp), asset_names), m
  )
}

# ============================================================
# 4.2 Maximum Sharpe Ratio (Tangency Portfolio)
# ============================================================
w_sharpe_rp <- tryCatch(
  optimalPortfolio(
    Sigma     = Sigma,
    mu        = mu,
    control   = list(type = "maxSR", constraint = "lo")
  ),
  error = function(e) { message("MaxSharpe erro: ", e$message); NULL }
)

if (!is.null(w_sharpe_rp)) {
  m <- portfolio_metrics(w_sharpe_rp, Sigma, mu, rf)
  results_list[["MaxSharpe_RiskPortfolios"]] <- c(
    setNames(as.numeric(w_sharpe_rp), asset_names), m
  )
}

# ============================================================
# 4.3 Equal Risk Contribution (ERC / Risk Parity)
# ============================================================
w_erc_rp <- tryCatch(
  optimalPortfolio(
    Sigma     = Sigma,
    mu        = mu,
    control   = list(type = "erc", constraint = "lo")
  ),
  error = function(e) { message("ERC erro em RiskPortfolios: ", e$message); NULL }
)

# Fallback para HierPortfolios se RiskPortfolios falhar
if (is.null(w_erc_rp) && hier_available) {
  message("Tentando ERC via HierPortfolios...")
  w_erc_rp <- tryCatch(
    HierPortfolios::HRP_Portfolio(Sigma)$weights,
    error = function(e) { message("HierPortfolios ERC erro: ", e$message); NULL }
  )
  if (!is.null(w_erc_rp)) {
    cat("  [ERC via HierPortfolios - HRP usado como alternativa]\n")
  }
}

if (!is.null(w_erc_rp)) {
  m <- portfolio_metrics(w_erc_rp, Sigma, mu, rf)
  results_list[["ERC_RiskPortfolios"]] <- c(
    setNames(as.numeric(w_erc_rp), asset_names), m
  )
}

# ============================================================
# 4.4 Inverse Volatility Weighting
# ============================================================
w_invvol_rp <- tryCatch(
  optimalPortfolio(
    Sigma     = Sigma,
    mu        = mu,
    control   = list(type = "invvol", constraint = "lo")
  ),
  error = function(e) {
    message("InvVol erro em RiskPortfolios, calculando manualmente: ", e$message)
    vols <- sqrt(diag(Sigma))
    w    <- (1 / vols) / sum(1 / vols)
    w
  }
)

if (!is.null(w_invvol_rp)) {
  m <- portfolio_metrics(w_invvol_rp, Sigma, mu, rf)
  results_list[["InvVol_RiskPortfolios"]] <- c(
    setNames(as.numeric(w_invvol_rp), asset_names), m
  )
}

# ============================================================
# 5. EXIBIÇÃO DOS RESULTADOS
# ============================================================
cat("\n", strrep("=", 65), "\n", sep = "")
cat("RESULTADOS RiskPortfolios\n")
cat(strrep("=", 65), "\n", sep = "")

metrics_cols <- c("Variancia", "Volatilidade", "Retorno", "Sharpe")

for (method in names(results_list)) {
  data <- results_list[[method]]
  w    <- as.numeric(data[asset_names])
  cat(sprintf("\n--- %s ---\n", method))
  df <- data.frame(Peso = w, row.names = asset_names)
  print(format(df, digits = 8, nsmall = 8))
  cat(sprintf("  Soma pesos   : %.10f\n", sum(w)))
  cat(sprintf("  Variância    : %.8f\n", data[["Variancia"]]))
  cat(sprintf("  Volatilidade : %.8f\n", data[["Volatilidade"]]))
  cat(sprintf("  Retorno esp. : %.8f\n", data[["Retorno"]]))
  cat(sprintf("  Sharpe ratio : %.8f\n", data[["Sharpe"]]))
}

# ============================================================
# 6. VALIDAÇÃO: RiskPortfolios GMVP vs Ground Truth Analítico
# ============================================================
cat("\n", strrep("=", 65), "\n", sep = "")
cat("VALIDAÇÃO: GMVP RiskPortfolios vs. Analítico\n")
cat(strrep("=", 65), "\n", sep = "")

if ("GMVP_RiskPortfolios" %in% names(results_list)) {
  w_rp   <- as.numeric(results_list[["GMVP_RiskPortfolios"]][asset_names])
  diff   <- abs(w_rp - w_gmvp_analytic)
  max_d  <- max(diff)
  status <- if (max_d < 1e-6) "✅ PASS" else "⚠️  WARN"
  cat(sprintf("\n  Diferença máxima |w_RiskPortfolios - w_Analítico| = %.2e  %s\n",
              max_d, status))
  df_cmp <- data.frame(
    w_Analitico      = round(w_gmvp_analytic, 8),
    w_RiskPortfolios = round(w_rp, 8),
    abs_diff         = round(diff, 10),
    row.names        = asset_names
  )
  print(df_cmp)
}

# ============================================================
# 7. EXPORTA RESULTADOS PARA COMPARAÇÃO CROSS-LINGUAGEM
# ============================================================
results_list[["GMVP_Analytic"]] <- c(
  setNames(w_gmvp_analytic, asset_names),
  list(Variancia    = var_gmvp_analytic,
       Volatilidade = vol_gmvp_analytic,
       Retorno      = ret_gmvp_analytic,
       Sharpe       = sharpe_gmvp_analytic)
)

rows <- lapply(names(results_list), function(method) {
  data <- results_list[[method]]
  row  <- data.frame(
    method   = method,
    language = "R",
    t(data[asset_names]),
    Variancia    = data[["Variancia"]],
    Volatilidade = data[["Volatilidade"]],
    Retorno      = data[["Retorno"]],
    Sharpe       = data[["Sharpe"]],
    check.names = FALSE
  )
  row
})

df_results <- do.call(rbind, rows)
write.csv(df_results, "results/r_results.csv", row.names = FALSE)
cat("\nResultados exportados para: results/r_results.csv\n")
cat("Script R concluído com sucesso.\n")
