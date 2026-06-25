# IVSurface — Roadmap

> Construction et calibration d'une surface de volatilité implicite à partir de données d'options réelles.

**Objectif** : comprendre le pricing d'options (Black-Scholes), reconstruire une surface de volatilité implicite, calibrer un modèle paramétrique (SVI), et présenter les résultats de façon interactive.

---

## Stack technique

| Couche | Choix | Rôle |
|--------|-------|------|
| Langage | Python 3.11+ | Standard quant finance, écosystème riche |
| Numérique | `numpy`, `scipy` | Pricing, inversion IV, optimisation SVI |
| Données | `pandas` | Manipulation des chaînes d'options |
| Validation BS | `py_vollib` | Cross-check uniquement, pas le cœur du projet |
| Interpolation | `scipy.interpolate` | Surface 2D (linear → cubic) |
| Visualisation | `plotly` | Surfaces 3D interactives, smiles |
| Application | `Streamlit` | Démo / présentation |
| Qualité | `pytest`, `ruff` | Tests et lint |
| Packaging | `uv` ou `poetry` | Reproducibilité |
| Données v1 | `yfinance` | SPY / QQQ / AAPL — gratuit, sans clé API |
| Données v2 | Polygon.io ou Tradier | Qualité supérieure si nécessaire |

### Taux sans risque

Proxy via `^TNX` (10Y) ou `^IRX` (3M), ou taux fixe documenté (ex. 4.5 %). Source à indiquer explicitement dans les outputs.

---

## Architecture cible

```
IVSurface/
├── pyproject.toml
├── README.md
├── ROADMAP.md
├── data/
│   └── cache/                  # parquet des chaînes téléchargées
├── src/ivsurface/
│   ├── data/
│   │   ├── fetcher.py          # yfinance / polygon
│   │   └── cleaner.py          # filtres, moneyness, T
│   ├── pricing/
│   │   ├── black_scholes.py    # call, put, forward
│   │   ├── greeks.py           # Δ, Γ, ν, Θ, ρ
│   │   └── implied_vol.py      # Newton-Raphson + bisection fallback
│   ├── surface/
│   │   ├── grid.py             # construction grille
│   │   ├── interpolator.py     # interpolation 2D
│   │   └── smile.py            # IV vs strike/moneyness par expiry
│   ├── models/
│   │   ├── svi.py              # Raw SVI par maturité
│   │   └── ssvi.py             # extension surface globale (phase 2)
│   └── viz/
│       ├── plots.py            # plotly 3D, slices
│       └── app.py              # Streamlit
├── notebooks/
│   01_black_scholes.ipynb
│   02_iv_surface.ipynb
│   03_svi_calibration.ipynb
└── tests/
    ├── test_black_scholes.py
    ├── test_implied_vol.py
    └── test_svi.py
```

---

## Phases

### Phase 0 — Setup projet
**Durée estimée** : 0.5 jour  
**Statut** : ✅ Terminé

- [x] Initialiser le repo (`pyproject.toml`, dépendances, structure `src/`)
- [x] Configurer `pytest` et `ruff`
- [x] Rédiger un `README.md` minimal (objectif, install, usage)
- [x] Premier fetch yfinance (SPY spot + une chaîne options) pour valider l'accès aux données

**Livrable** : repo installable, fetch de données fonctionnel.

---

### Phase 1 — Black-Scholes
**Durée estimée** : 1–2 jours  
**Statut** : ✅ Terminé

**Implémenter**
- [x] Formules call/put européen (`N(d1)`, `N(d2)`)
- [x] Forward : `F = S · exp((r − q) · T)`
- [x] Inversion IV : Newton-Raphson avec vega, fallback bisection
- [x] Greeks analytiques : delta, gamma, vega, theta, rho

**Valider**
- [x] Put-call parity
- [x] Limites extrêmes (T → 0, σ → 0)
- [x] Cross-check systématique contre `py_vollib` sur une grille (S, K, T, r, σ)

**Livrable** : module `pricing/` testé, notebook `01_black_scholes.ipynb`.

---

### Phase 2 — Pipeline de données
**Durée estimée** : 1 jour  
**Statut** : 🔲 À faire

**Récupérer par quote**
```
underlying_price, strike, expiry, option_type (C/P),
bid, ask, last, volume, open_interest,
risk_free_rate, dividend_yield
```

**Calculer**
- [ ] Temps à maturité `T` (années)
- [ ] Forward log-moneyness `k = ln(K/F)` (préféré au strike brut)
- [ ] Mid price : `(bid + ask) / 2`

**Nettoyage**
- [ ] Exclure bid = 0 ou ask = 0
- [ ] Filtrer spread relatif > 20 % du mid
- [ ] Exclure IV hors bornes [1 %, 300 %]
- [ ] Exclure deep ITM/OTM illiquides (volume / open interest faibles)

**Livrable** : module `data/` avec cache parquet, DataFrame propre prêt pour l'inversion IV.

---

### Phase 3 — Surface de volatilité implicite
**Durée estimée** : 2 jours  
**Statut** : 🔲 À faire

- [ ] Inverser la vol implicite sur toute la chaîne nettoyée
- [ ] Scatter 3D : `(T, log_moneyness, σ_IV)`
- [ ] Smiles par maturité : visualiser le skew (montrer que BS à σ constant ne suffit pas)
- [ ] Interpolation 2D (`RectBivariateSpline` ou `LinearNDInterpolator`)
- [ ] Comparer IV marché vs surface interpolée sur quelques strikes

**Livrable** : module `surface/`, notebook `02_iv_surface.ipynb`, plots Plotly interactifs.

---

### Phase 4 — Calibration SVI
**Durée estimée** : 2–3 jours  
**Statut** : 🔲 À faire

**Modèle Raw SVI** (Gatheral) :

```
w(k) = a + b · (ρ(k − m) + √((k − m)² + σ²))
```

où `k = ln(K/F)` et `w = σ_IV² · T`.

- [ ] Fit par expiry avec `scipy.optimize.minimize` (L-BFGS-B)
- [ ] Contraintes no-arbitrage butterfly : `b(1 + |ρ|) < 4`
- [ ] Visualiser market IV vs SVI fit par maturité
- [ ] Mesurer l'erreur de fit (RMSE, max error)

**Extension (phase 4b)**
- [ ] SSVI pour une surface globale cohérente (contraintes calendar arbitrage)

**Livrable** : module `models/svi.py`, notebook `03_svi_calibration.ipynb`.

---

### Phase 5 — Présentation
**Durée estimée** : 1 jour  
**Statut** : 🔲 À faire

**Application Streamlit**
- [ ] Sélecteur ticker + date
- [ ] Smile par maturité (slider expiry)
- [ ] Surface 3D interactive (Plotly)
- [ ] Table Greeks sur un contrat sélectionné
- [ ] Overlay market IV vs SVI fit

**Alternative** : notebooks Jupyter exportés en HTML.

**Livrable** : `viz/app.py` déployable localement (`streamlit run`).

---

### Phase 6 — Bonus : Heston
**Durée estimée** : 3–5 jours (optionnel)  
**Statut** : 🔲 Optionnel

- [ ] Pricing via transformée de Fourier (Carr-Madan ou QuantLib)
- [ ] Calibration sur quelques maturités
- [ ] Comparer smile Heston vs SVI vs marché
- [ ] Documenter les difficultés (stabilité numérique, contraintes de paramètres)

**Livrable** : module `models/heston.py`, comparaison dans le notebook ou l'app.

---

## Décisions techniques

| Sujet | Décision | Justification |
|-------|----------|---------------|
| Moneyness | Forward log-moneyness `k = ln(K/F)` | Standard SVI, invariant à r/q, meilleure interpolation |
| Prix pour IV | Mid `(bid + ask) / 2` | Robuste aux quotes unilatérales |
| Inversion IV | Newton-Raphson + bisection fallback | Rapide et robuste (vega ≈ 0 en deep OTM) |
| Ticker de référence | SPY | Très liquide, proxy SPX, données yfinance fiables |
| Cache | Parquet local | Suffisant, pas de DB lourde |
| Américaines | Non | Early exercise complique inutilement le projet |

### Algorithme d'inversion IV

```
σ ← σ_init                          # ex. 0.20 ou vol ATM de l'expiry
for _ in range(max_iter):
    price ← bs_price(S, K, T, r, σ)
    vega  ← bs_vega(S, K, T, r, σ)
    if vega < ε: break
    σ_new ← σ − (price − market_price) / vega
    if |σ_new − σ| < tol: return σ_new
    σ ← σ_new
return bisection(σ_lo, σ_hi)        # fallback robuste
```

---

## Hors scope (v1)

- Options américaines (early exercise)
- Données temps réel / websockets
- Calibration globale sans SVI par slice
- Heston en priorité (reporté en bonus)
- Base de données relationnelle

---

## Timeline indicative

```
Semaine 1   Phase 0 + Phase 1 + Phase 2
Semaine 2   Phase 3 + début Phase 4
Semaine 3   Phase 4 + Phase 5
Semaine 4+  Phase 6 (bonus Heston)
```

---

## Critères de succès

- [ ] Pricing BS validé à < 1e-6 vs py_vollib sur une grille de référence
- [ ] Surface IV reconstruite à partir de données SPY réelles
- [ ] Smiles visibles et commentés (skew, term structure)
- [ ] SVI fit par maturité avec contraintes no-arbitrage respectées
- [ ] App Streamlit ou notebooks présentables sans setup complexe
