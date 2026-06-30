# IVSurface — Plan d'améliorations

> Synthèse des revues et discussions (juin 2026).  
> Objectif : clarifier les rôles SVI / surface / Heston, corriger les incohérences actuelles, et aligner le projet sur les pratiques quant tout en gardant la vocation pédagogique.

---

## Contexte : flow cible vs flow actuel

### Flow souhaité (pédagogique)

```
Données options brutes
  → volatilités implicites
  → calibration SVI
  → surface propre
  → calibration Heston
  → pricing / simulation / hedging
```

### Flow réel dans le code

```
Données brutes (yfinance)
  → enrichissement + nettoyage
  → IV implicites (inversion BS sur mid price)
  → grille surface marché (OTM filtrés)
       ├── calibration SVI (par slice, comparaison / métriques)
       ├── interpolation 2D sur points marché (LinearNDInterpolator)
       └── calibration Heston (notebook 04 uniquement, sur prix mid pondérés)
  → pricing BS / Heston (fonctions isolées)
  → Greeks BS (onglet Streamlit)
```

### Écarts principaux

| Étape | Flow souhaité | Réalité actuelle |
|-------|---------------|------------------|
| IV | ✅ | ✅ (+ nettoyage en amont, non mentionné dans le schéma) |
| SVI → surface propre | SVI produit la surface | SVI est un overlay ; l'interpolateur utilise la **grille marché** |
| Surface → Heston | Heston calibré sur surface SVI | Heston calibré **indépendamment** sur prix mid (`calibrate_heston(grid, df)`) |
| Pricing / sim / hedging | Complet | Pricing ✅, simulation ❌, hedging ❌ |
| Orchestration | Pipeline unique | Assemblage manuel (notebooks, `run_pipeline` partiel) |

---

## Verdict SVI / Heston (pratique quant)

### Ce qui est correct dans le projet actuel

- **Heston calibré directement sur le marché** (prix mid, pondération spread/ATM) : approche standard (Cont & Tankov, Gatheral, QuantLib).
- **SVI et Heston comparés côte à côte** sur les mêmes données : validation honnête des modèles.
- Éviter une calibration Heston **uniquement** sur SVI : limite la double erreur de fit et la perte d'information quote-level.

### Ce qui manque par rapport aux bonnes pratiques

- **SVI devrait être la surface opérationnelle** (interpolation, plots, extrapolation), pas un cul-de-sac.
- **Raw SVI slice par slice** ne garantit pas la cohérence calendaire → viser **SSVI** à terme.
- L'interpolation linéaire sur points marché bruts est **moins robuste** qu'une surface paramétrique SVI/SSVI.
- Heston pourrait **utiliser SVI/SSVI** comme initial guess ou régularisation, sans en faire la seule source.

### Architecture cible recommandée

```
Marché nettoyé + IV
    ├── SVI / SSVI  → surface opérationnelle (T, k) → σ
    ├── Heston      → modèle dynamique (calibré sur prix marché)
    │       (initial guess / régularisation optionnelle via SVI)
    └── Comparaison marché vs SVI vs Heston
                └── pricing / simulation / hedging
```

---

## Revue du projet — constats

### Points forts

- Architecture modulaire claire (`data / pricing / surface / models / viz`).
- Pricing Black-Scholes solide (put-call parity, limites, cross-check `py_vollib`).
- Pipeline de nettoyage bien pensé (spread, deep OTM illiquide, log-moneyness forward).
- Module Heston sérieux (Carr-Madan FFT + quadrature, Feller, multi-starts).
- Tests et lint (`pytest`, `ruff`) en place.

### Problèmes concrets

1. **Test d'intégration SVI cassé sur SPY** — `test_svi_calibration_spy` échoue (`non-negativity constraint violated`).
2. **Heston absent de l'app Streamlit** — Phase 6 marquée terminée mais `run_pipeline()` s'arrête à SVI.
3. **Parquet versionnés dans Git** — `notebooks/data/cache/*.parquet` trackés (~912 Ko) alors que `data/cache/` est gitignoré.
4. **Pas de CI** — aucun workflow GitHub Actions.

### Modélisation

- Taux sans risque plat (`^IRX` 3M pour toutes les maturités).
- Dividendes souvent à `0` si yfinance ne renvoie rien (biais forward / IV pour SPY).
- `max_expiries` prend les maturités **les plus courtes**, pas un échantillon représentatif de la term structure.
- SVI slice par slice sans contraintes calendaires.
- `LinearNDInterpolator` sans garantie d'absence d'arbitrage.

### Qualité de code

- `compute_implied_vols` : boucle `itertuples` (lent sur grandes chaînes).
- Boucles Python dans `carr_madan_call_price`, `heston_implied_vol_slice`.
- `HESTON_MODULE_VERSION = 3` : contournement reload Jupyter, pas une API stable.
- Duplication `_validate_inputs` / `_validate_pricing_inputs` dans `black_scholes.py`.
- `# type: ignore` multiples ; pas de `mypy` en dev.
- `py_vollib` déprécié (warning pytest).
- `except Exception` trop large dans `app.py`.

### Documentation

- ROADMAP : critères de succès non cochés, `ssvi.py` listé mais absent, Phase 6 ✅ vs Heston hors app.
- Chemins cache incohérents (`data/cache/` vs `notebooks/data/cache/`).

---

## Plan d'action

Classé par priorité. Chaque item peut devenir une PR ou un lot de travail.

### PR 1 — Fondations (priorité haute, effort faible) ✅

- [x] Corriger la calibration SVI sur données réelles (multi-starts, contraintes `a`, projection no-arbitrage).
- [x] Faire passer `test_svi_calibration_spy` de façon stable.
- [x] Ajouter CI GitHub Actions : `ruff check` + `pytest -m "not integration"`.
- [x] Retirer `notebooks/data/cache/*.parquet` du Git ; ajouter au `.gitignore`.
- [x] Unifier la documentation des chemins cache (`data/cache/`).

### PR 2 — Pipeline unifié + Heston dans l'app (priorité haute, effort moyen)

- [ ] Créer `run_full_pipeline()` (ou étendre `PipelineResult`) retournant :
  - `df`, `grid`, `svi_calibrations`, `heston_params`
  - `interpolator`, `metrics_svi`, `metrics_heston`, `stats`
- [ ] Intégrer Heston dans Streamlit :
  - onglet comparaison marché / SVI / Heston (`plot_smile_comparison` existe déjà)
  - métriques Heston par expiry
- [ ] Documenter les rôles dans le README :

  ```
  Marché → IV → SVI (surface) + Heston (dynamique) → comparaison → pricing
  ```

### PR 3 — SVI comme surface opérationnelle (priorité haute, effort moyen)

- [ ] Introduire un evaluateur `SVISurface` : `(T, k) → σ` à partir des calibrations par expiry.
- [ ] Utiliser SVI pour :
  - plots 3D et smiles interpolés ;
  - évaluation hors des quotes observées.
- [ ] Remplacer ou compléter `IVSurfaceInterpolator` (interpolation marché) par la surface SVI.
- [ ] Tests : cohérence slice, extrapolation, comparaison vs points marché.

### PR 4 — Qualité des inputs (priorité moyenne, impact quant fort)

- [ ] Courbe de taux simple par maturité (ex. interpolation IRX → TNX selon `T`).
- [ ] Fallback dividend yield documenté et configurable pour SPY.
- [ ] Mode fetch expiries : courtes / longues / mix (pas seulement `expiries[:max_expiries]`).
- [ ] Afficher sources (taux, q) explicitement dans Streamlit.

### PR 5 — SSVI (priorité moyenne, effort élevé)

- [ ] Implémenter SSVI (Gatheral-Jacquier) pour surface globale cohérente.
- [ ] Contraintes calendar arbitrage.
- [ ] Remplacer raw SVI slice-by-slice comme surface principale en prod pédagogique.
- [ ] Notebook dédié ou extension de `03_svi_calibration.ipynb`.

### PR 6 — Performance & robustesse (priorité moyenne)

- [ ] Vectoriser `compute_implied_vols`.
- [ ] Cache FFT Heston par slice en calibration.
- [ ] Supprimer `HESTON_MODULE_VERSION` ; documenter `%autoreload` ou `importlib.reload`.
- [ ] Migrer `py_vollib` → `vollib`.
- [ ] Initial guess Heston depuis SVI (ATM vol, skew) — optionnel, configurable.

### PR 7 — Simulation & hedging (priorité moyenne, valeur pédagogique)

- [ ] Module `simulation/` : Monte Carlo Heston (scheme Euler ou QE).
- [ ] Backtest delta-hedge simple (BS ou Heston) avec P&L d'hedging error.
- [ ] Exemple pricing exotic (barrier / digital via Fourier) — démontre l'usage de Heston au-delà du smile fit.
- [ ] Notebook `05_simulation_hedging.ipynb`.

### PR 8 — Packaging & doc (effort faible)

- [ ] Mettre à jour ROADMAP (critères de succès, statuts phases).
- [ ] Dépendances optionnelles : `[viz]` pour Streamlit/Plotly/Matplotlib.
- [ ] Lockfile ou pinning (`uv lock`) pour reproductibilité.

---

## Ordre d'exécution recommandé

```
Impact ↑
│
│  ① PR 1 — Fix test SVI + CI + cache Git
│  ② PR 2 — Pipeline unifié + Heston Streamlit
│  ③ PR 3 — SVISurface opérationnelle
│  ④ PR 4 — Taux / dividendes par maturité
│  ⑤ PR 5 — SSVI
│  ⑥ PR 6 — Performance & robustesse
│  ⑦ PR 7 — Simulation & hedging
│  ⑧ PR 8 — Packaging & doc
│
└──────────────────────────────────→ Effort
```

---

## Critères de succès (mis à jour)

- [ ] Tous les tests passent (`pytest`, dont intégration SVI SPY stable ou marquée skip documenté).
- [x] CI verte sur chaque push/PR (tests unitaires + ruff).
- [ ] App Streamlit : smile marché / SVI / Heston + surface SVI + Greeks.
- [ ] Surface évaluable `(T, k) → σ` via SVI (puis SSVI).
- [ ] Heston calibré sur prix marché ; comparaison triple formalisée.
- [ ] Inputs documentés : taux et dividendes par maturité (ou fallback explicite).
- [ ] Au moins un scénario simulation ou delta-hedge démontré.
- [x] Pas de données marché versionnées dans Git.

---

## Références internes

| Fichier | Rôle |
|---------|------|
| `src/ivsurface/data/pipeline.py` | Fetch → clean → IV |
| `src/ivsurface/viz/helpers.py` | `run_pipeline()` (SVI seulement aujourd'hui) |
| `src/ivsurface/models/svi.py` | Calibration raw SVI |
| `src/ivsurface/models/heston.py` | Pricing Carr-Madan + calibration globale |
| `src/ivsurface/surface/interpolator.py` | Interpolation marché (à remplacer/compléter) |
| `src/ivsurface/viz/plots.py` | `plot_smile_comparison` (SVI + Heston) |
| `notebooks/04_heston.ipynb` | Flow complet manuel actuel |
| `ROADMAP.md` | Plan phases originales |

---

## Prochaine étape

Commencer par **PR 1** (tests SVI + CI + hygiène repo), puis enchaîner **PR 2** (pipeline unifié + Heston dans Streamlit).
