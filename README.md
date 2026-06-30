# IVSurface

Construction et calibration d'une **surface de volatilité implicite** à partir de données d'options réelles.

Objectif pédagogique : comprendre le pricing Black-Scholes, reconstruire une surface IV, calibrer SSVI/SVI, et présenter les résultats.

Voir [ROADMAP.md](ROADMAP.md) pour le plan complet.

## Prérequis

- Python 3.11+
- Accès réseau (yfinance)

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate

# Cœur + tests/lint
pip install -e ".[dev]"

# Notebooks et Streamlit (Plotly, Matplotlib)
pip install -e ".[dev,viz]"
```

Reproductibilité avec [uv](https://docs.astral.sh/uv/) :

```bash
uv sync --extra dev --extra viz
```

## Usage rapide

```python
from ivsurface.data import fetch_underlying, fetch_risk_free_rate, fetch_options_chain

underlying = fetch_underlying("SPY")
rate = fetch_risk_free_rate()
chain = fetch_options_chain("SPY", max_expiries=3)

print(underlying)
print(f"Risk-free rate: {rate['rate']:.2%}")
print(chain.head())
```

Script de validation :

```bash
python scripts/fetch_spy.py
```

## Pipeline

```
Marché nettoyé → IV
     ├── SSVI (surface globale cohérente, principale)
     ├── Raw SVI (fit slice-by-slice, comparaison smiles)
     ├── Heston (modèle dynamique, calibré sur prix mid)
     └── Comparaison marché / SSVI / SVI / Heston (Streamlit, notebooks)
```

API principale :

```python
from ivsurface.viz import run_svi_pipeline, run_heston_pipeline, run_full_pipeline
from ivsurface.data import prepare_options_chain

df, stats = prepare_options_chain("SPY", max_expiries=12, save=False)

# SSVI + raw SVI (comparaison)
svi = run_svi_pipeline(df, stats)
sigma = svi.svi_surface(t_years, log_moneyness)  # SSVISurface (T, k) → σ

# Heston seulement (sans SVI)
heston = run_heston_pipeline(df, stats)

# Les deux, pipelines indépendants composés sur la même grille
# (Heston peut réutiliser les fits SVI comme point de départ)
result = run_full_pipeline(df, stats, heston_use_svi_guess=True)

# Heston seul via le composeur
result = run_full_pipeline(df, stats, run_svi=False, run_heston=True)
```

## Application Streamlit

Nécessite l'extra `[viz]` :

```bash
source .venv/bin/activate
pip install -e ".[viz]"
streamlit run src/ivsurface/viz/app.py
```

- **Live** : fetch yfinance en temps réel (nécessite le réseau)
- **Cache** : chargement d'un parquet `data/cache/{TICKER}_clean_*.parquet` (généré par `prepare_options_chain`)

## Tests

```bash
pytest                          # tous les tests
pytest -m integration           # tests réseau (yfinance)
pytest -m "not integration"     # tests locaux uniquement (CI)
```

## Lint

```bash
ruff check src tests
ruff format src tests
```

## Structure

```
src/ivsurface/
├── data/       # fetch & nettoyage
├── pricing/    # Black-Scholes, Greeks, IV
├── surface/    # grille & interpolation
├── models/     # SVI, SSVI, Heston
├── simulation/ # Monte Carlo, hedging, exotiques
└── viz/        # Plotly & Streamlit
```

## Données

- **Sous-jacent & options** : [yfinance](https://pypi.org/project/yfinance/) (SPY par défaut)
- **Taux sans risque** : courbe simple `^IRX` (3M) → `^TNX` (10Y), interpolation linéaire en `T`
- **Dividendes** : yfinance si disponible ; fallback SPY ≈ 1.3% (`DEFAULT_SPY_DIVIDEND_YIELD`)
- **Expiries** : modes `short` / `long` / `mixed` via `FetchConfig`

Les chaînes téléchargées sont mises en cache dans `data/cache/` (par défaut, via `prepare_options_chain`). Les notebooks peuvent utiliser le même répertoire ou un cache local ; ces fichiers ne sont pas versionnés.

## Notebooks

| Notebook | Contenu |
|----------|---------|
| `01_black_scholes.ipynb` | Pricing BS, Greeks, inversion IV |
| `02_iv_surface.ipynb` | Surface IV, interpolation 2D |
| `03_svi_calibration.ipynb` | Calibration Raw SVI par maturité |
| `04_heston.ipynb` | Heston Carr-Madan, comparaison SVI vs marché |
| `05_simulation_hedging.ipynb` | Monte Carlo Heston, delta-hedge, exotiques |

Après modification du code source dans Jupyter, recharger les modules avec `%load_ext autoreload` / `%autoreload 2`, ou `importlib.reload(module)` — un redémarrage complet du kernel reste la option la plus sûre.
