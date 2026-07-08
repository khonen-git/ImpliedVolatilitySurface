# IVSurface — Improvement plan

> Summary of reviews and discussions (June 2026).  
> Goal: clarify SVI / surface / Heston roles, fix current inconsistencies, and align the project with quant best practices while keeping its educational purpose.

---

## Context: target flow vs current flow

### Desired flow (educational)

```
Raw options data
  → implied volatilities
  → SVI calibration
  → clean surface
  → Heston calibration
  → pricing / simulation / hedging
```

### Actual flow in the code

```
Raw data (yfinance)
  → enrichment + cleaning
  → implied IV (BS inversion on mid price)
  → market surface grid (filtered OTM)
       ├── SVI calibration (per slice, comparison / metrics)
       ├── 2D interpolation on market points (LinearNDInterpolator)
       └── Heston calibration (notebook 04 only, on weighted mid prices)
  → BS / Heston pricing (isolated functions)
  → BS Greeks (Streamlit tab)
```

### Main gaps

| Step | Desired flow | Current reality |
|------|--------------|-----------------|
| IV | ✅ | ✅ (+ upstream cleaning, not shown in diagram) |
| SVI → clean surface | SVI produces the surface | SVI is an overlay; interpolator uses the **market grid** |
| Surface → Heston | Heston calibrated on SVI surface | Heston calibrated **independently** on mid prices (`calibrate_heston(grid, df)`) |
| Pricing / sim / hedging | Complete | Pricing ✅, simulation ❌, hedging ❌ |
| Orchestration | Single pipeline | Manual assembly (notebooks, partial `run_pipeline`) |

---

## SVI / Heston verdict (quant practice)

### What is correct in the current project

- **Heston calibrated directly on the market** (mid prices, spread/ATM weighting): standard approach (Cont & Tankov, Gatheral, QuantLib).
- **SVI and Heston compared side by side** on the same data: honest model validation.
- Avoiding Heston calibration **only** on SVI: limits double fit error and quote-level information loss.

### What is missing vs best practices

- **SVI should be the operational surface** (interpolation, plots, extrapolation), not a dead end.
- **Raw SVI slice by slice** does not guarantee calendar coherence → aim for **SSVI** long term.
- Linear interpolation on raw market points is **less robust** than a parametric SVI/SSVI surface.
- Heston could **use SVI/SSVI** as initial guess or regularization, without making it the sole source.

### Recommended target architecture

```
Cleaned market + IV
    ├── SVI / SSVI  → operational surface (T, k) → σ
    ├── Heston      → dynamic model (calibrated on market prices)
    │       (optional initial guess / regularization via SVI)
    └── Market vs SVI vs Heston comparison
                └── pricing / simulation / hedging
```

---

## Project review — findings

### Strengths

- Clear modular architecture (`data / pricing / surface / models / viz`).
- Solid Black-Scholes pricing (put-call parity, limits, `py_vollib` cross-check).
- Well-designed cleaning pipeline (spread, illiquid deep OTM, forward log-moneyness).
- Serious Heston module (Carr-Madan FFT + quadrature, Feller, multi-starts).
- Tests and lint (`pytest`, `ruff`) in place.

### Concrete issues

1. **Broken SVI integration test on SPY** — `test_svi_calibration_spy` fails (`non-negativity constraint violated`).
2. **Heston missing from Streamlit app** — Phase 6 marked complete but `run_pipeline()` stops at SVI.
3. **Parquet files versioned in Git** — `notebooks/data/cache/*.parquet` tracked (~912 KB) while `data/cache/` is gitignored.
4. **No CI** — no GitHub Actions workflow.

### Modeling

- Flat risk-free rate (`^IRX` 3M for all maturities).
- Dividends often at `0` when yfinance returns nothing (forward / IV bias for SPY).
- `max_expiries` takes the **shortest** maturities, not a representative sample of the term structure.
- SVI slice by slice without calendar constraints.
- `LinearNDInterpolator` with no no-arbitrage guarantee.

### Code quality

- `compute_implied_vols`: `itertuples` loop (slow on large chains).
- Python loops in `carr_madan_call_price`, `heston_implied_vol_slice`.
- `HESTON_MODULE_VERSION = 3`: Jupyter reload workaround, not a stable API.
- Duplication `_validate_inputs` / `_validate_pricing_inputs` in `black_scholes.py`.
- Multiple `# type: ignore`; no `mypy` in dev.
- Deprecated `py_vollib` (pytest warning).
- Overly broad `except Exception` in `app.py`.

### Documentation

- ROADMAP: unchecked success criteria, `ssvi.py` listed but missing, Phase 6 ✅ vs Heston outside app.
- Inconsistent cache paths (`data/cache/` vs `notebooks/data/cache/`).

---

## Action plan

Ranked by priority. Each item can become a PR or work batch.

### PR 1 — Foundations (high priority, low effort) ✅

- [x] Fix SVI calibration on real data (multi-starts, `a` constraints, no-arbitrage projection).
- [x] Make `test_svi_calibration_spy` pass reliably.
- [x] Add GitHub Actions CI: `ruff check` + `pytest -m "not integration"`.
- [x] Remove `notebooks/data/cache/*.parquet` from Git; add to `.gitignore`.
- [x] Unify cache path documentation (`data/cache/`).

### PR 2 — Unified pipeline + Heston in app (high priority, medium effort) ✅

- [x] Create `run_full_pipeline()` returning SVI + Heston + metrics.
- [x] Integrate Heston in Streamlit (triple smile, metrics, sidebar status).
- [x] Document roles in README.

### PR 3 — SVI as operational surface (high priority, medium effort) ✅

- [x] Introduce `SVISurface` evaluator: `(T, k) → σ` from per-expiry calibrations.
- [x] Use SVI for 3D plots (Streamlit) and evaluation on `(T, k)` grid.
- [x] Replace market interpolator in SVI pipeline with `SVISurface`.
- [x] Tests: slice consistency, calendar interpolation, comparison vs market points.

### PR 4 — Input quality (medium priority, strong quant impact) ✅

- [x] Simple rate curve by maturity (IRX → TNX interpolation by `T`).
- [x] Documented and configurable dividend yield fallback for SPY.
- [x] Expiry fetch mode: short / long / mixed.
- [x] Display sources (rates, q) explicitly in Streamlit.

### PR 5 — SSVI (medium priority, high effort)

- [x] Implement SSVI (Gatheral-Jacquier) for coherent global surface.
- [x] Calendar arbitrage constraints (butterfly penalty on θ).
- [x] Replace raw SVI slice-by-slice as main surface in educational prod.
- [ ] Dedicated notebook or extension of `03_svi_calibration.ipynb`.

### PR 6 — Performance & robustness (medium priority)

- [x] Vectorize `compute_implied_vols`.
- [x] Heston FFT cache per slice in calibration.
- [x] Remove `HESTON_MODULE_VERSION`; document `%autoreload` or `importlib.reload`.
- [x] Migrate `py_vollib` → `vollib`.
- [x] Heston initial guess from SVI (ATM vol, skew) — optional, configurable.

### PR 7 — Simulation & hedging (medium priority, educational value)

- [x] `simulation/` module: Heston Monte Carlo (Euler or QE scheme).
- [x] Simple delta-hedge backtest (BS or Heston) with hedging error P&L.
- [x] Exotic pricing example (barrier / digital via Fourier) — demonstrates Heston use beyond smile fit.
- [x] Notebook `05_simulation_hedging.ipynb`.

### PR 8 — Packaging & docs (low effort)

- [x] Update ROADMAP (success criteria, phase statuses).
- [x] Optional dependencies: `[viz]` for Streamlit/Plotly/Matplotlib.
- [x] Lockfile or pinning (`uv lock`) for reproducibility.

---

## Recommended execution order

```
Impact ↑
│
│  ① PR 1 — Fix SVI test + CI + Git cache
│  ② PR 2 — Unified pipeline + Heston Streamlit
│  ③ PR 3 — Operational SVISurface
│  ④ PR 4 — Rates / dividends by maturity
│  ⑤ PR 5 — SSVI
│  ⑥ PR 6 — Performance & robustness
│  ⑦ PR 7 — Simulation & hedging
│  ⑧ PR 8 — Packaging & docs
│
└──────────────────────────────────→ Effort
```

---

## Success criteria (updated)

- [x] All tests pass (`pytest`, including stable SPY SVI integration or documented skip).
- [x] Green CI on every push/PR (unit tests + ruff).
- [x] Streamlit app: market / SVI / Heston smile ✅, SSVI surface ✅, Greeks ✅.
- [x] Surface evaluable `(T, k) → σ` via SSVI (raw SVI slice-by-slice for comparison).
- [x] Heston calibrated on market prices; triple comparison formalized (app + `run_full_pipeline`).
- [x] Documented inputs: IRX→TNX term structure rates, dividends with explicit source.
- [x] At least one simulation or delta-hedge scenario demonstrated.
- [x] No market data versioned in Git.
- [x] `uv.lock` lockfile and `[viz]` extra documented.

---

## Internal references

| File | Role |
|------|------|
| `src/ivsurface/data/pipeline.py` | Fetch → clean → IV |
| `src/ivsurface/viz/helpers.py` | `run_svi_pipeline`, `run_heston_pipeline`, `run_full_pipeline` |
| `src/ivsurface/models/ssvi.py` | Global SSVI calibration |
| `src/ivsurface/simulation/` | Heston MC, hedging, exotics |
| `notebooks/05_simulation_hedging.ipynb` | Simulation & delta-hedge |
| `ROADMAP.md` | Phase plan and success criteria |
| `uv.lock` | Dependency lockfile |

---

## Next step

Improvement plan **PR 1–8 complete**. Possible evolutions outside v1 scope: Polygon/Tradier data, dedicated SSVI notebook, PyPI packaging, CI with `uv sync`.
