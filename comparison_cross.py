"""
comparison_cross.py
===================
Comparação cross-linguagem: Python (Riskfolio-Lib) vs. R (RiskPortfolios).

Lê os resultados exportados por comparison_python.py e comparison_r.R
e coloca os pesos lado a lado, calculando divergências por método.

Pré-requisitos:
    1. Executar: python comparison_python.py   → gera results/python_results.csv
    2. Executar: Rscript comparison_r.R        → gera results/r_results.csv

Execução:
    python comparison_cross.py

Critério de validação:
    ✅ PASS : diferença máxima entre pesos < 1e-6
    ⚠️  WARN : diferença máxima entre pesos ≥ 1e-6
"""

import os
import numpy as np
import pandas as pd

# ============================================================
# 1. CARREGAR RESULTADOS
# ============================================================
py_path = os.path.join("results", "python_results.csv")
r_path  = os.path.join("results", "r_results.csv")

missing = [p for p in [py_path, r_path] if not os.path.exists(p)]
if missing:
    raise FileNotFoundError(
        f"Arquivos não encontrados: {missing}\n"
        "Execute comparison_python.py e comparison_r.R primeiro."
    )

df_py = pd.read_csv(py_path)
df_r  = pd.read_csv(r_path)

asset_names  = [c for c in df_py.columns if c.startswith("Asset_")]
metrics_cols = ["Variancia", "Volatilidade", "Retorno", "Sharpe"]

# ============================================================
# 2. MAPEAMENTO DE MÉTODOS EQUIVALENTES ENTRE AS LINGUAGENS
# ============================================================
# Chave = nome canônico, Valor = (nome no CSV Python, nome no CSV R)
method_map = {
    "GMVP":          ("GMVP_Riskfolio",      "GMVP_RiskPortfolios"),
    "MaxSharpe":     ("MaxSharpe_Riskfolio",  "MaxSharpe_RiskPortfolios"),
    "ERC":           ("ERC_Riskfolio",        "ERC_RiskPortfolios"),
    "InvVol":        ("InvVol_Analytic",      "InvVol_RiskPortfolios"),
    "GMVP_Analytic": ("GMVP_Analytic",        "GMVP_Analytic"),
}

def get_weights(df, method_name):
    """Extrai o vetor de pesos de um método no DataFrame de resultados."""
    row = df[df["method"] == method_name]
    if row.empty:
        return None
    return row[asset_names].values.flatten()

def get_metrics(df, method_name):
    """Extrai métricas (variância, vol, retorno, Sharpe) de um método."""
    row = df[df["method"] == method_name]
    if row.empty:
        return {m: np.nan for m in metrics_cols}
    return {m: row[m].values[0] for m in metrics_cols}

# ============================================================
# 3. COMPARAÇÃO LADO A LADO
# ============================================================
print("=" * 80)
print("COMPARAÇÃO CROSS-LINGUAGEM: Python (Riskfolio-Lib) vs. R (RiskPortfolios)")
print("=" * 80)

summary_rows = []

for canonical, (py_name, r_name) in method_map.items():
    w_py = get_weights(df_py, py_name)
    w_r  = get_weights(df_r,  r_name)
    m_py = get_metrics(df_py, py_name)
    m_r  = get_metrics(df_r,  r_name)

    print(f"\n{'=' * 60}")
    print(f"MÉTODO: {canonical}")
    print(f"  Python → {py_name}")
    print(f"  R      → {r_name}")
    print(f"{'=' * 60}")

    if w_py is None and w_r is None:
        print("  ⚠️  Nenhum resultado disponível em ambas as linguagens.")
        continue

    # Tabela de pesos
    df_side = pd.DataFrame(index=asset_names)
    if w_py is not None:
        df_side["w_Python"]  = w_py
    if w_r is not None:
        df_side["w_R"]       = w_r
    if w_py is not None and w_r is not None:
        df_side["|diff|"]    = np.abs(w_py - w_r)

    print(df_side.to_string(float_format="{:.8f}".format))

    # Métricas
    print("\n  Métricas:")
    for m in metrics_cols:
        py_val = m_py[m]
        r_val  = m_r[m]
        diff   = abs(py_val - r_val) if not (np.isnan(py_val) or np.isnan(r_val)) else np.nan
        print(f"    {m:15s} | Python: {py_val:12.8f} | R: {r_val:12.8f} | |diff|: {diff:.2e}")

    # Validação dos pesos
    if w_py is not None and w_r is not None:
        max_diff  = np.abs(w_py - w_r).max()
        status    = "✅ PASS" if max_diff < 1e-6 else "⚠️  WARN"
        print(f"\n  Diferença máxima de pesos: {max_diff:.2e}  {status}")
        summary_rows.append({
            "Método":       canonical,
            "max|w_Py-w_R|": max_diff,
            "Status":       status,
            "Soma_w_Python": w_py.sum() if w_py is not None else np.nan,
            "Soma_w_R":     w_r.sum()  if w_r  is not None else np.nan,
        })
    else:
        missing_lang = "Python" if w_py is None else "R"
        print(f"\n  ⚠️  Resultado ausente em: {missing_lang}")

# ============================================================
# 4. COMPARAÇÃO COM GROUND TRUTH ANALÍTICO (GMVP)
# ============================================================
print("\n" + "=" * 80)
print("VALIDAÇÃO FINAL: GMVP vs. Ground Truth Analítico")
print("=" * 80)

w_analytic = get_weights(df_py, "GMVP_Analytic")

for lang, df_lang, lib_name in [
    ("Python", df_py, "Riskfolio-Lib"),
    ("R",      df_r,  "RiskPortfolios"),
]:
    method_key = "GMVP_Riskfolio" if lang == "Python" else "GMVP_RiskPortfolios"
    w_lib = get_weights(df_lang, method_key)
    if w_analytic is not None and w_lib is not None:
        diff    = np.abs(w_lib - w_analytic)
        max_d   = diff.max()
        status  = "✅ PASS" if max_d < 1e-6 else "⚠️  WARN"
        print(f"\n  {lang} ({lib_name}) vs. Analítico:")
        print(f"  max|w_lib - w_analytic| = {max_d:.2e}  {status}")

# ============================================================
# 5. SUMÁRIO EXECUTIVO
# ============================================================
print("\n" + "=" * 80)
print("SUMÁRIO EXECUTIVO")
print("=" * 80)

if summary_rows:
    df_summary = pd.DataFrame(summary_rows)
    df_summary["max|w_Py-w_R|"] = df_summary["max|w_Py-w_R|"].map("{:.2e}".format)
    print(df_summary.to_string(index=False))
else:
    print("  Nenhuma comparação direta disponível.")

print("\nComparação cross-linguagem concluída.")
