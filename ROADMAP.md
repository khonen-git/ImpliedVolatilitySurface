# IVSurface — Roadmap

> Build and calibrate an implied volatility surface from real options data.

**Goal**: understand option pricing (Black-Scholes), reconstruct an IV surface, calibrate SSVI/SVI and Heston, simulate / hedge, and present results interactively.

**Overall status**: ✅ Phases 0–7 complete (v1 educational release).

---

## Tech stack

| Layer | Choice | Role |
|-------|--------|------|
| Language | Python 3.11+ | Quant finance standard, rich ecosystem |
| Numerics | `numpy`, `scipy` | Pricing, IV inversion, optimization |
| Data | `pandas`, `pyarrow` | Options chain manipulation, parquet cache |
| BS validation | `vollib` | Cross-check only, not the core of the project |
| Interpolation | `scipy.interpolate` | 2D market surface (legacy) + parametric surfaces |
| Visualization | `plotly`, `matplotlib` | 3D surfaces, smiles (`pip install -e ".[viz]"`) |
| Application | `Streamlit` | Demo / presentation (extra `[viz]`) |
| Quality | `pytest`, `ruff` | Tests and lint (extra `[dev]`) |
| Packaging | `uv` + `uv.lock` | Reproducible dependencies |
| Data v1 | `yfinance` | SPY / QQQ / AAPL — free, no API key |

### Risk-free rate

Simple curve `^IRX` (3M) → `^TNX` (10Y), linear interpolation in `T`. Dividends via yfinance with documented SPY fallback.

---

## Architecture (current state)

```
IVSurface/
├── pyproject.toml
├── uv.lock
├── README.md
├── ROADMAP.md
├── data/cache/                     # parquet (not versioned)
├── src/ivsurface/
│   ├── data/                       # fetch, rates, pipeline
│   ├── pricing/                    # BS, Greeks, IV
│   ├── surface/                    # grid, SVISurface, interpolator
│   ├── models/                     # SVI, SSVI, Heston
│   ├── simulation/                 # Heston MC, hedging, exotics
│   └── viz/                        # Plotly, Streamlit
├── notebooks/                      # 01 … 05
└── tests/                          # unit + network integration
```

---

## Phases

### Phase 0 — Project setup
**Status**: ✅ Complete

- [x] Installable repo (`pyproject.toml`, `src/` layout)
- [x] `pytest`, `ruff`, GitHub Actions CI
- [x] README, SPY validation fetch

---

### Phase 1 — Black-Scholes
**Status**: ✅ Complete

- [x] Call/put, forward, analytical Greeks
- [x] IV inversion Newton + bisection
- [x] `vollib` cross-check, put-call parity, limits

**Deliverable**: `pricing/`, `01_black_scholes.ipynb`.

---

### Phase 2 — Data pipeline
**Status**: ✅ Complete

- [x] yfinance fetch, enrichment, cleaning
- [x] IRX→TNX rate curve, dividends, expiry modes
- [x] Vectorized mid IV, parquet cache

**Deliverable**: `data/pipeline.py`, `prepare_options_chain()`.

---

### Phase 3 — Implied volatility surface
**Status**: ✅ Complete

- [x] Grid `(T, k, σ)`, smiles, market interpolation
- [x] Plotly visualization

**Deliverable**: `surface/`, `02_iv_surface.ipynb`.

---

### Phase 4 — SVI / SSVI calibration
**Status**: ✅ Complete

- [x] Raw SVI by maturity (Gatheral), butterfly constraints
- [x] Global SSVI (main operational surface)
- [x] RMSE metrics per expiry

**Deliverable**: `models/svi.py`, `models/ssvi.py`, `03_svi_calibration.ipynb`.

---

### Phase 5 — Presentation
**Status**: ✅ Complete

- [x] Streamlit: fetch/cache, triple smile (market / SVI / Heston), 3D surface, Greeks
- [x] Pipelines `run_svi_pipeline`, `run_heston_pipeline`, `run_full_pipeline`

**Deliverable**: `viz/app.py`.

---

### Phase 6 — Heston
**Status**: ✅ Complete

- [x] Carr-Madan FFT + quadrature, global calibration on mid prices
- [x] Market / SVI / Heston comparison (independent, not sequential)
- [x] Optional SVI initial guess, FFT cache in calibration

**Deliverable**: `models/heston.py`, `04_heston.ipynb`.

---

### Phase 7 — Simulation & hedging
**Status**: ✅ Complete

- [x] Heston Monte Carlo (Euler / QE)
- [x] Delta-hedge backtest BS vs Heston
- [x] Exotics: digital (Gil-Pelaez), down-and-out barrier (COS + MC)

**Deliverable**: `simulation/`, `05_simulation_hedging.ipynb`.

---

## Technical decisions

| Topic | Decision | Rationale |
|-------|----------|-----------|
| Moneyness | Forward log-moneyness `k = ln(K/F)` | SVI standard, invariant to r/q |
| Main surface | SSVI | Calendar coherence vs raw SVI slice-by-slice |
| Heston | Calibrated on mid prices | Smile fit ≠ dynamics; parallel to SVI/SSVI |
| Prices for IV | Mid `(bid + ask) / 2` | Robust to one-sided quotes |
| Reference ticker | SPY | Liquid, reliable yfinance data |
| Cache | Local parquet | Sufficient for v1 educational use |
| Viz dependencies | Extra `[viz]` | Core installable without Streamlit/Plotly |

---

## Out of scope (v1)

- American options (early exercise)
- Real-time data / websockets
- Production trading / execution
- Relational database

---

## Success criteria

- [x] BS pricing validated to < 1e-6 vs `vollib` on a reference grid
- [x] IV surface reconstructed from real SPY data
- [x] Smiles visible and explained (skew, term structure)
- [x] SVI / SSVI fit with no-arbitrage constraints
- [x] Presentable Streamlit app or notebooks (`pip install -e ".[dev,viz]"`)
- [x] Heston calibrated on market prices, triple comparison formalized
- [x] Simulation / delta-hedge scenario demonstrated (`05_simulation_hedging.ipynb`)
- [x] Green CI (ruff + unit tests)
- [x] No market data versioned in Git
- [x] `uv.lock` lockfile for reproducibility

---

## Recommended installation

```bash
# Core + dev tools
pip install -e ".[dev]"

# Notebooks + Streamlit
pip install -e ".[dev,viz]"

# Reproducible (uv)
uv sync --extra dev --extra viz
```
