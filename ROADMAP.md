# IVSurface — Roadmap

> Construction et calibration d'une surface de volatilité implicite à partir de données d'options réelles.

**Objectif** : comprendre le pricing d'options (Black-Scholes), reconstruire une surface IV, calibrer SSVI/SVI et Heston, simuler / couvrir, et présenter les résultats de façon interactive.

**Statut global** : ✅ Phases 0–7 terminées (v1 pédagogique).

---

## Stack technique

| Couche | Choix | Rôle |
|--------|-------|------|
| Langage | Python 3.11+ | Standard quant finance, écosystème riche |
| Numérique | `numpy`, `scipy` | Pricing, inversion IV, optimisation |
| Données | `pandas`, `pyarrow` | Manipulation des chaînes d'options, cache parquet |
| Validation BS | `vollib` | Cross-check uniquement, pas le cœur du projet |
| Interpolation | `scipy.interpolate` | Surface 2D marché (legacy) + surfaces paramétriques |
| Visualisation | `plotly`, `matplotlib` | Surfaces 3D, smiles (`pip install -e ".[viz]"`) |
| Application | `Streamlit` | Démo / présentation (extra `[viz]`) |
| Qualité | `pytest`, `ruff` | Tests et lint (extra `[dev]`) |
| Packaging | `uv` + `uv.lock` | Reproducibilité des dépendances |
| Données v1 | `yfinance` | SPY / QQQ / AAPL — gratuit, sans clé API |

### Taux sans risque

Courbe simple `^IRX` (3M) → `^TNX` (10Y), interpolation linéaire en `T`. Dividendes via yfinance avec fallback SPY documenté.

---

## Architecture (état actuel)

```
IVSurface/
├── pyproject.toml
├── uv.lock
├── README.md
├── ROADMAP.md
├── data/cache/                     # parquet (non versionné)
├── src/ivsurface/
│   ├── data/                       # fetch, rates, pipeline
│   ├── pricing/                    # BS, Greeks, IV
│   ├── surface/                    # grille, SVISurface, interpolator
│   ├── models/                     # SVI, SSVI, Heston
│   ├── simulation/                 # MC Heston, hedging, exotiques
│   └── viz/                        # Plotly, Streamlit
├── notebooks/                      # 01 … 05
└── tests/                          # unitaires + intégration réseau
```

---

## Phases

### Phase 0 — Setup projet
**Statut** : ✅ Terminé

- [x] Repo installable (`pyproject.toml`, structure `src/`)
- [x] `pytest`, `ruff`, CI GitHub Actions
- [x] README, fetch SPY de validation

---

### Phase 1 — Black-Scholes
**Statut** : ✅ Terminé

- [x] Call/put, forward, Greeks analytiques
- [x] Inversion IV Newton + bisection
- [x] Cross-check `vollib`, put-call parity, limites

**Livrable** : `pricing/`, `01_black_scholes.ipynb`.

---

### Phase 2 — Pipeline de données
**Statut** : ✅ Terminé

- [x] Fetch yfinance, enrichissement, nettoyage
- [x] Courbe de taux IRX→TNX, dividendes, modes d'expiries
- [x] IV mid vectorisée, cache parquet

**Livrable** : `data/pipeline.py`, `prepare_options_chain()`.

---

### Phase 3 — Surface de volatilité implicite
**Statut** : ✅ Terminé

- [x] Grille `(T, k, σ)`, smiles, interpolation marché
- [x] Visualisation Plotly

**Livrable** : `surface/`, `02_iv_surface.ipynb`.

---

### Phase 4 — Calibration SVI / SSVI
**Statut** : ✅ Terminé

- [x] Raw SVI par maturité (Gatheral), contraintes butterfly
- [x] SSVI global (surface opérationnelle principale)
- [x] Métriques RMSE par expiry

**Livrable** : `models/svi.py`, `models/ssvi.py`, `03_svi_calibration.ipynb`.

---

### Phase 5 — Présentation
**Statut** : ✅ Terminé

- [x] Streamlit : fetch/cache, smiles triple (marché / SVI / Heston), surface 3D, Greeks
- [x] Pipelines `run_svi_pipeline`, `run_heston_pipeline`, `run_full_pipeline`

**Livrable** : `viz/app.py`.

---

### Phase 6 — Heston
**Statut** : ✅ Terminé

- [x] Carr-Madan FFT + quadrature, calibration globale sur prix mid
- [x] Comparaison marché / SVI / Heston (indépendants, pas séquentiels)
- [x] Guess initial SVI optionnel, cache FFT en calibration

**Livrable** : `models/heston.py`, `04_heston.ipynb`.

---

### Phase 7 — Simulation & hedging
**Statut** : ✅ Terminé

- [x] Monte Carlo Heston (Euler / QE)
- [x] Backtest delta-hedge BS vs Heston
- [x] Exotiques : digital (Gil-Pelaez), barrière down-and-out (COS + MC)

**Livrable** : `simulation/`, `05_simulation_hedging.ipynb`.

---

## Décisions techniques

| Sujet | Décision | Justification |
|-------|----------|---------------|
| Moneyness | Forward log-moneyness `k = ln(K/F)` | Standard SVI, invariant à r/q |
| Surface principale | SSVI | Cohérence calendaire vs raw SVI slice-by-slice |
| Heston | Calibré sur prix mid | Smile fit ≠ dynamique ; parallèle à SVI/SSVI |
| Prix pour IV | Mid `(bid + ask) / 2` | Robuste aux quotes unilatérales |
| Ticker de référence | SPY | Liquide, données yfinance fiables |
| Cache | Parquet local | Suffisant pour v1 pédagogique |
| Dépendances viz | Extra `[viz]` | Cœur installable sans Streamlit/Plotly |

---

## Hors scope (v1)

- Options américaines (early exercise)
- Données temps réel / websockets
- Production trading / exécution
- Base de données relationnelle

---

## Critères de succès

- [x] Pricing BS validé à < 1e-6 vs `vollib` sur une grille de référence
- [x] Surface IV reconstruite à partir de données SPY réelles
- [x] Smiles visibles et commentés (skew, term structure)
- [x] SVI / SSVI fit avec contraintes no-arbitrage
- [x] App Streamlit ou notebooks présentables (`pip install -e ".[dev,viz]"`)
- [x] Heston calibré sur prix marché, comparaison triple formalisée
- [x] Scénario simulation / delta-hedge démontré (`05_simulation_hedging.ipynb`)
- [x] CI verte (ruff + pytest unitaires)
- [x] Pas de données marché versionnées dans Git
- [x] Lockfile `uv.lock` pour reproductibilité

---

## Installation recommandée

```bash
# Cœur + outils dev
pip install -e ".[dev]"

# Notebooks + Streamlit
pip install -e ".[dev,viz]"

# Reproducible (uv)
uv sync --extra dev --extra viz
```
