# Validação de Bibliotecas de Risco Downside
## Iniciação Científica — Otimização de Portfólios

Comparação entre **Riskfolio-Lib (Python)** e **RiskPortfolios / HierPortfolios (R)**,
validadas contra cálculos analíticos (ground truth).

---

## Estrutura do Projeto

```
IC_Unicamp/
├── comparison_python.py   # Otimizações via Riskfolio-Lib + ground truth analítico
├── comparison_r.R         # Otimizações via RiskPortfolios + ground truth analítico
├── comparison_cross.py    # Comparação lado a lado Python vs. R
├── data/
│   ├── sigma.csv          # Matriz de covariância Σ (10×10) — gerada pelo Python
│   └── mu.csv             # Vetor de retornos esperados μ (1×10) — gerado pelo Python
├── results/
│   ├── python_results.csv # Pesos e métricas de cada método (Python)
│   └── r_results.csv      # Pesos e métricas de cada método (R)
└── README.md
```

---

## Dados Sintéticos

A mesma matriz **Σ** e vetor **μ** são usados em ambas as linguagens:

| Parâmetro | Detalhes |
|---|---|
| Semente | `np.random.seed(42)` (Python) |
| Dimensão | 10 ativos |
| Σ | `(A·Aᵀ)/10 + 0.01·I`, com `A ~ N(0,1)^{10×10}` |
| μ | `Uniform(0.05, 0.15)` por ativo (retorno anualizado) |
| Compartilhamento | Python exporta `data/sigma.csv` e `data/mu.csv`; R lê os mesmos arquivos |

---

## Métodos Implementados

| Método | Descrição | Python | R |
|---|---|---|---|
| **GMVP** | Global Minimum Variance Portfolio | `rp.Portfolio.optimization(obj='MinRisk')` | `optimalPortfolio(type='minvol')` |
| **MaxSharpe** | Tangency Portfolio (Máximo Sharpe) | `rp.Portfolio.optimization(obj='Sharpe')` | `optimalPortfolio(type='maxSR')` |
| **ERC** | Equal Risk Contribution (Risk Parity) | `rp.Portfolio.rp_optimization()` | `optimalPortfolio(type='erc')` |
| **InvVol** | Inverse Volatility Weighting | Cálculo direto: `(1/σᵢ)/Σ(1/σᵢ)` | `optimalPortfolio(type='invvol')` |
| **GMVP Analítico** | Ground truth via fórmula fechada | `Σ⁻¹1 / (1ᵀΣ⁻¹1)` em NumPy | `solve(Σ)·1 / (1ᵀ·solve(Σ)·1)` em R base |

### Fórmula Fechada do GMVP

$$w^* = \frac{\Sigma^{-1}\mathbf{1}}{\mathbf{1}^\top \Sigma^{-1}\mathbf{1}}, \qquad \sigma^{2*} = \frac{1}{\mathbf{1}^\top \Sigma^{-1}\mathbf{1}}$$

---

## Como Executar

### 1. Instalar Dependências

**Python:**
```bash
pip install riskfolio-lib numpy pandas scipy
```

**R:**
```r
install.packages(c("RiskPortfolios", "HierPortfolios"))
```

### 2. Executar os Scripts (ordem obrigatória)

```bash
# Passo 1: gera data/sigma.csv, data/mu.csv, results/python_results.csv
python comparison_python.py

# Passo 2: lê data/sigma.csv e data/mu.csv, gera results/r_results.csv
Rscript comparison_r.R

# Passo 3: compara resultados lado a lado
python comparison_cross.py
```

> **Importante:** Execute `comparison_python.py` antes de `comparison_r.R` para garantir que
> ambas as linguagens usem exatamente a mesma Σ e μ.

---

## Interpretando os Resultados

### Critério de Validação

| Sinal | Significado | Limiar |
|---|---|---|
| ✅ PASS | Implementações concordam numericamente | `max\|w_Python - w_R\| < 1e-6` |
| ⚠️ WARN | Divergência detectada — investigar | `max\|w_Python - w_R\| ≥ 1e-6` |

### Possíveis Causas de Divergência

- **Restrições de caixa diferentes**: `constraint='lo'` em R impõe pesos não-negativos;
  verificar se o Python usa a mesma restrição.
- **Tolerâncias do solver**: diferentes solvers (CVXPY vs. quadprog) podem gerar pequenas
  diferenças numéricas (tipicamente < 1e-8).
- **Dados não compartilhados**: se R gerou Σ e μ localmente (fallback), os valores diferem
  dos do Python — sempre rode o Python primeiro.

### Saída Esperada (exemplo)

```
MÉTODO: GMVP
  max|w_Python - w_R| = 3.45e-09  ✅ PASS

MÉTODO: MaxSharpe
  max|w_Python - w_R| = 1.12e-07  ⚠️  WARN
```

---

## Referências

- Riskfolio-Lib: https://riskfolio-lib.readthedocs.io/
- RiskPortfolios (CRAN): https://CRAN.R-project.org/package=RiskPortfolios
- HierPortfolios (CRAN): https://CRAN.R-project.org/package=HierPortfolios
- Markowitz (1952): *Portfolio Selection*, Journal of Finance
