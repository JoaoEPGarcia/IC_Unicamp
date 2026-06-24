# riskfolio-comparison

Reproducibility study: portfolio optimisation weights in **Python** (Riskfolio-Lib)
vs **R** (RiskPortfolios / HierPortfolios) using identical inputs.

---

## Project structure

```
riskfolio-comparison/
├── data/
│   ├── returns.csv       ← 1 000 obs × 10 assets (canonical, read-only)
│   ├── mu_sample.csv     ← sample mean vector (read-only)
│   └── cov_sample.csv    ← sample covariance matrix, ddof=1 (read-only)
├── python/
│   ├── 00_generate_data.py   ← run ONCE to populate data/
│   └── 01_optimize_*.py      ← (future) optimisation scripts
├── r/
│   └── 01_optimize_*.R       ← (future) R optimisation scripts
├── results/
│   ├── versions.txt      ← Python package versions (pip freeze)
│   └── *.csv             ← optimisation weight outputs
├── figures/
│   ├── cov_heatmap.pdf
│   └── cov_heatmap.png
├── requirements.txt
└── README.md
```

---

## Canonical data – READ-ONLY after first run

> **IMPORTANT:** The CSV files in `data/` are the single source of truth.
> All Python and R scripts must **read** these files; none may regenerate them.
> Re-running `00_generate_data.py` would overwrite the canonical files and
> invalidate any results already produced.

| File | Description |
|------|-------------|
| `data/returns.csv` | 1 000 simulated daily returns, 10 assets (`Asset_01`–`Asset_10`), columns in alphabetical order |
| `data/mu_sample.csv` | Sample mean vector (pandas `mean()`, same as R `colMeans()`) |
| `data/cov_sample.csv` | Sample covariance matrix (`ddof=1`, same as R `cov()`) |

Simulation parameters (fixed forever):

```
seed      = 42          # np.random.default_rng(42)
n_assets  = 10
n_obs     = 1 000
returns   ~ MN(mu_true, Sigma_true)   # multivariate normal
```

---

## Setup

### Python

```bash
# Create and activate virtual environment (Windows)
python -m venv .venv
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### R

Install the required packages from CRAN:

```r
install.packages(c("RiskPortfolios", "HierPortfolios", "readr"))
```

---

## Running the pipeline

### Step 0 – Generate data (Python, run ONCE only)

```bash
# From project root, with venv active
python python/00_generate_data.py
```

This populates `data/`, `figures/`, and `results/versions.txt`.
**Do not run again.**

### Step 1 – Optimise in Python

```bash
python python/01_optimize_<strategy>.py
```

Results written to `results/python_<strategy>.csv`.

### Step 2 – Optimise in R

```r
source("r/01_optimize_<strategy>.R")
```

Results written to `results/r_<strategy>.csv`.

### Step 3 – Compare outputs

```bash
python python/02_compare.py   # (future) diff Python vs R weights
```

---

## Reproducibility checklist

- [ ] Both languages read the same `data/returns.csv`, `mu_sample.csv`, `cov_sample.csv`.
- [ ] Python covariance uses `pandas.DataFrame.cov()` (ddof=1).
- [ ] R covariance uses `cov()` (ddof=1 by default).
- [ ] Weight vectors are compared with tolerance ≤ 1 × 10⁻⁶.
- [ ] Package versions logged in `results/versions.txt` (Python) and `results/r_sessioninfo.txt` (R, to be created).

---

## Key versions

See `results/versions.txt` for the full Python dependency list.

| Package | Version |
|---------|---------|
| riskfolio-lib | 7.3.0 |
| numpy | 2.4.6 |
| pandas | 2.3.3 |
| matplotlib | 3.11.0 |
| seaborn | 0.13.2 |
| Python | 3.13.3 |
