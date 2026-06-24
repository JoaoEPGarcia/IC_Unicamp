"""
Generate simulated, reproducible return data for the riskfolio-comparison study.

This script is the SINGLE source of truth for all input data.
Run it once; every subsequent Python and R script reads the saved CSVs directly.
DO NOT re-run this script after the study has started – it would overwrite the
canonical data files and break reproducibility.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR  = ROOT / "figures"
DATA_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Simulation parameters – FIXED, never change after first run
# ---------------------------------------------------------------------------
SEED       = 42
N_ASSETS   = 10
N_OBS      = 1000
ASSET_NAMES = [f"Asset_{i:02d}" for i in range(1, N_ASSETS + 1)]

rng = np.random.default_rng(SEED)

# Build a random positive-definite covariance matrix (also seeded)
A = rng.standard_normal((N_ASSETS, N_ASSETS))
COV_TRUE = A @ A.T / N_ASSETS          # guaranteed PD

# Random mean vector (annualised-style, small values)
MU_TRUE = rng.uniform(0.0002, 0.0010, size=N_ASSETS)

# ---------------------------------------------------------------------------
# Simulate returns
# ---------------------------------------------------------------------------
returns_array = rng.multivariate_normal(MU_TRUE, COV_TRUE, size=N_OBS)

returns = pd.DataFrame(
    returns_array,
    columns=sorted(ASSET_NAMES),   # alphabetical order, enforced
)

# ---------------------------------------------------------------------------
# Sample statistics  (ddof=1 matches R's cov())
# ---------------------------------------------------------------------------
mu_sample  = returns.mean()                     # Series, index = asset names
cov_sample = returns.cov()                      # ddof=1 by default in pandas

# ---------------------------------------------------------------------------
# Save CSVs
# ---------------------------------------------------------------------------
returns.to_csv(DATA_DIR / "returns.csv", index=True, index_label="obs")

mu_sample.to_frame(name="mu").to_csv(DATA_DIR / "mu_sample.csv")

cov_sample.to_csv(DATA_DIR / "cov_sample.csv")

print(f"returns.csv    : {returns.shape[0]} obs × {returns.shape[1]} assets")
print(f"mu_sample.csv  : {mu_sample.shape[0]} values")
print(f"cov_sample.csv : {cov_sample.shape} matrix")

# ---------------------------------------------------------------------------
# Heatmap of the sample covariance matrix
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    cov_sample,
    ax=ax,
    cmap="RdBu_r",
    center=0,
    annot=True,
    fmt=".4f",
    linewidths=0.4,
    square=True,
    cbar_kws={"shrink": 0.8},
)
ax.set_title("Sample Covariance Matrix", fontsize=13, pad=12)
ax.tick_params(axis="x", rotation=45)
ax.tick_params(axis="y", rotation=0)
fig.tight_layout()

fig.savefig(FIG_DIR / "cov_heatmap.pdf", dpi=300)
fig.savefig(FIG_DIR / "cov_heatmap.png", dpi=300)
plt.close(fig)

print("figures/cov_heatmap.pdf and .png saved.")
