"""
comparison_python.py
====================
Validação de bibliotecas de otimização de portfólio em Python.

Compara Riskfolio-Lib contra cálculos analíticos (ground truth).

Instalação das dependências:
    pip install riskfolio-lib numpy pandas scipy

Execução:
    python comparison_python.py

Saída:
    - data/sigma.csv   : matriz de covariância 10x10 (compartilhada com R)
    - data/mu.csv      : vetor de retornos esperados 10x1 (compartilhado com R)
    - results/python_results.csv : pesos e métricas de cada método
"""

# ============================================================
# 0. IMPORTS
# ============================================================
import os
import numpy as np
import pandas as pd
import riskfolio as rp

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)

# ============================================================
# 1. GERAÇÃO DOS DADOS SINTÉTICOS (reproduzível)
# ============================================================
np.random.seed(42)
n = 10
asset_names = [f"Asset_{i+1:02d}" for i in range(n)]

# Matriz de covariância 10x10 positiva definida:
# Σ = (A·Aᵀ)/n + δI   onde δ=0.01 garante positividade estrita
A = np.random.randn(n, n)
Sigma = (A @ A.T) / n + np.eye(n) * 0.01

# Vetor de retornos esperados (anualizados, entre 5% e 15%)
mu = np.random.uniform(0.05, 0.15, n)

# Exporta para CSV — estes arquivos são a fonte da verdade compartilhada com R
np.savetxt("data/sigma.csv", Sigma, delimiter=",", fmt="%.15f")
np.savetxt("data/mu.csv", mu.reshape(1, -1), delimiter=",", fmt="%.15f")

print("=" * 65)
print("COMPARAÇÃO PYTHON: Riskfolio-Lib vs. Cálculo Analítico")
print("=" * 65)
print(f"\nMatriz Σ salva em  : data/sigma.csv")
print(f"Vetor μ salvo em   : data/mu.csv")
print(f"\nAtivos : {asset_names}")
print(f"μ (%)  : {np.round(mu * 100, 2)}")

# ============================================================
# 2. GROUND TRUTH ANALÍTICO — GMVP (fórmula fechada)
# ============================================================
# w* = Σ⁻¹·1 / (1ᵀ·Σ⁻¹·1)
# σ²* = 1 / (1ᵀ·Σ⁻¹·1)
ones = np.ones(n)
Sigma_inv = np.linalg.inv(Sigma)
denom = float(ones @ Sigma_inv @ ones)

w_gmvp_analytic = (Sigma_inv @ ones) / denom
var_gmvp_analytic = 1.0 / denom
vol_gmvp_analytic = np.sqrt(var_gmvp_analytic)
ret_gmvp_analytic = float(mu @ w_gmvp_analytic)
sharpe_gmvp_analytic = ret_gmvp_analytic / vol_gmvp_analytic

print("\n" + "-" * 65)
print("GROUND TRUTH ANALÍTICO — GMVP (Fórmula Fechada)")
print("-" * 65)
df_analytic = pd.DataFrame({
    "Peso Analítico": w_gmvp_analytic,
}, index=asset_names)
print(df_analytic.to_string(float_format="{:.8f}".format))
print(f"\n  Variância mínima : {var_gmvp_analytic:.8f}")
print(f"  Volatilidade     : {vol_gmvp_analytic:.8f}")
print(f"  Retorno esperado : {ret_gmvp_analytic:.8f}")
print(f"  Sharpe ratio     : {sharpe_gmvp_analytic:.8f}")
print(f"  Soma dos pesos   : {w_gmvp_analytic.sum():.10f}")

# ============================================================
# 3. RISKFOLIO-LIB — CONFIGURAÇÃO DO PORTFÓLIO
# ============================================================
# Simulamos retornos a partir de Σ e μ para criar o objeto Portfolio.
# Em seguida, sobrescrevemos port.mu e port.cov com os valores exatos,
# garantindo que a otimização use a mesma Σ e μ do ground truth.
np.random.seed(42)
T = 2000  # períodos simulados (apenas para inicializar o objeto)
L = np.linalg.cholesky(Sigma)
returns_sim = np.random.randn(T, n) @ L.T + mu / 252  # retornos diários
returns_df = pd.DataFrame(returns_sim, columns=asset_names)

port = rp.Portfolio(returns=returns_df)
port.assets_stats(method_mu="hist", method_cov="hist")

# Sobrescreve com os valores exatos (μ anualizado; Σ anualizada)
port.mu = pd.DataFrame([mu], columns=asset_names)
port.cov = pd.DataFrame(Sigma, index=asset_names, columns=asset_names)

rf = 0.02  # taxa livre de risco (2% ao ano)

def portfolio_metrics(weights_array, Sigma, mu, rf=0.02):
    """Retorna variância, volatilidade, retorno esperado e Sharpe ratio."""
    w = np.array(weights_array).flatten()
    var = float(w @ Sigma @ w)
    vol = np.sqrt(var)
    ret = float(mu @ w)
    sharpe = (ret - rf) / vol
    return var, vol, ret, sharpe

results = {}

# ============================================================
# 3.1 GMVP — Global Minimum Variance Portfolio
# ============================================================
w_gmvp_rl = port.optimization(
    model="Classic", rm="MV", obj="MinRisk", rf=rf, l=0, hist=False
)
if w_gmvp_rl is not None:
    weights = w_gmvp_rl["weights"].values
    var, vol, ret, sharpe = portfolio_metrics(weights, Sigma, mu, rf)
    results["GMVP_Riskfolio"] = dict(zip(asset_names, weights))
    results["GMVP_Riskfolio"].update({"Variancia": var, "Volatilidade": vol,
                                       "Retorno": ret, "Sharpe": sharpe})

# ============================================================
# 3.2 Maximum Sharpe Ratio (Tangency Portfolio)
# ============================================================
w_sharpe_rl = port.optimization(
    model="Classic", rm="MV", obj="Sharpe", rf=rf, l=0, hist=False
)
if w_sharpe_rl is not None:
    weights = w_sharpe_rl["weights"].values
    var, vol, ret, sharpe = portfolio_metrics(weights, Sigma, mu, rf)
    results["MaxSharpe_Riskfolio"] = dict(zip(asset_names, weights))
    results["MaxSharpe_Riskfolio"].update({"Variancia": var, "Volatilidade": vol,
                                            "Retorno": ret, "Sharpe": sharpe})

# ============================================================
# 3.3 Equal Risk Contribution (ERC / Risk Parity)
# ============================================================
w_erc_rl = port.rp_optimization(
    model="Classic", rm="MV", rf=rf, b=None, hist=False
)
if w_erc_rl is not None:
    weights = w_erc_rl["weights"].values
    var, vol, ret, sharpe = portfolio_metrics(weights, Sigma, mu, rf)
    results["ERC_Riskfolio"] = dict(zip(asset_names, weights))
    results["ERC_Riskfolio"].update({"Variancia": var, "Volatilidade": vol,
                                      "Retorno": ret, "Sharpe": sharpe})

# ============================================================
# 3.4 Inverse Volatility Weighting (cálculo direto, sem biblioteca)
# ============================================================
vols_diag = np.sqrt(np.diag(Sigma))
w_invvol = (1.0 / vols_diag) / np.sum(1.0 / vols_diag)
var, vol, ret, sharpe = portfolio_metrics(w_invvol, Sigma, mu, rf)
results["InvVol_Analytic"] = dict(zip(asset_names, w_invvol))
results["InvVol_Analytic"].update({"Variancia": var, "Volatilidade": vol,
                                    "Retorno": ret, "Sharpe": sharpe})

# ============================================================
# 4. EXIBIÇÃO DOS RESULTADOS
# ============================================================
metrics_cols = ["Variancia", "Volatilidade", "Retorno", "Sharpe"]
weight_cols = asset_names

print("\n" + "=" * 65)
print("RESULTADOS RISKFOLIO-LIB")
print("=" * 65)

for method, data in results.items():
    print(f"\n--- {method} ---")
    w = np.array([data[a] for a in asset_names])
    df = pd.DataFrame({"Peso": w}, index=asset_names)
    print(df.to_string(float_format="{:.8f}".format))
    print(f"  Soma pesos   : {w.sum():.10f}")
    print(f"  Variância    : {data['Variancia']:.8f}")
    print(f"  Volatilidade : {data['Volatilidade']:.8f}")
    print(f"  Retorno esp. : {data['Retorno']:.8f}")
    print(f"  Sharpe ratio : {data['Sharpe']:.8f}")

# ============================================================
# 5. VALIDAÇÃO: Riskfolio GMVP vs Ground Truth Analítico
# ============================================================
print("\n" + "=" * 65)
print("VALIDAÇÃO: GMVP Riskfolio-Lib vs. Analítico")
print("=" * 65)

if "GMVP_Riskfolio" in results:
    w_rl = np.array([results["GMVP_Riskfolio"][a] for a in asset_names])
    diff = np.abs(w_rl - w_gmvp_analytic)
    max_diff = diff.max()
    status = "✅ PASS" if max_diff < 1e-6 else "⚠️  WARN"
    print(f"\n  Diferença máxima |w_Riskfolio - w_Analítico| = {max_diff:.2e}  {status}")
    df_compare = pd.DataFrame({
        "w_Analitico":  w_gmvp_analytic,
        "w_Riskfolio":  w_rl,
        "|diff|":        diff,
    }, index=asset_names)
    print(df_compare.to_string(float_format="{:.8f}".format))

# ============================================================
# 6. EXPORTA RESULTADOS PARA COMPARAÇÃO CROSS-LINGUAGEM
# ============================================================
# Adiciona o ground truth analítico do GMVP
results["GMVP_Analytic"] = dict(zip(asset_names, w_gmvp_analytic))
results["GMVP_Analytic"].update({
    "Variancia":   var_gmvp_analytic,
    "Volatilidade": vol_gmvp_analytic,
    "Retorno":     ret_gmvp_analytic,
    "Sharpe":      sharpe_gmvp_analytic,
})

rows = []
for method, data in results.items():
    row = {"method": method, "language": "Python"}
    row.update({a: data[a] for a in asset_names})
    row.update({m: data[m] for m in metrics_cols})
    rows.append(row)

df_results = pd.DataFrame(rows)
df_results.to_csv("results/python_results.csv", index=False, float_format="%.15f")
print(f"\nResultados exportados para: results/python_results.csv")
print("\nScript Python concluído com sucesso.")
