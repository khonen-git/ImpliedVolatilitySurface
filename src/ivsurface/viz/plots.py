"""Plotly visualizations for implied volatility surfaces."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ivsurface.models.heston import HestonParameters, heston_implied_vol_slice
from ivsurface.models.svi import SVIParameters, svi_slice_predictions
from ivsurface.surface.interpolator import IVSurfaceInterpolator
from ivsurface.surface.smile import atm_iv_by_expiry, constant_vol_curve
from ivsurface.surface.ssvi_surface import SSVISurface
from ivsurface.surface.svi_surface import SVISurface


def plot_iv_scatter_3d(df: pd.DataFrame) -> go.Figure:
    """Plot market IV points in (T, log_moneyness, iv) space."""
    fig = go.Figure()
    for option_type, group in df.groupby("option_type"):
        fig.add_trace(
            go.Scatter3d(
                x=group["t_years"],
                y=group["log_moneyness"],
                z=group["iv"],
                mode="markers",
                name=option_type,
                marker={"size": 3, "opacity": 0.8},
            )
        )
    fig.update_layout(
        title="Implied volatility scatter",
        scene={
            "xaxis_title": "T (years)",
            "yaxis_title": "log_moneyness",
            "zaxis_title": "IV",
        },
        margin={"l": 0, "r": 0, "b": 0, "t": 40},
    )
    return fig


def plot_smile(
    df: pd.DataFrame,
    expiry: pd.Timestamp,
    *,
    show_constant_vol: bool = True,
) -> go.Figure:
    """Plot IV smile for a single expiry with optional flat vol reference."""
    subset = df[df["expiry"] == expiry].sort_values("log_moneyness")
    if subset.empty:
        msg = f"No data for expiry {expiry}"
        raise ValueError(msg)

    fig = go.Figure()
    for option_type, group in subset.groupby("option_type"):
        fig.add_trace(
            go.Scatter(
                x=group["log_moneyness"],
                y=group["iv"],
                mode="markers+lines",
                name=f"{option_type} market",
            )
        )

    if show_constant_vol:
        ref = constant_vol_curve(subset)
        atm_iv = float(atm_iv_by_expiry(subset).iloc[0]["iv"])
        fig.add_trace(
            go.Scatter(
                x=ref["log_moneyness"],
                y=ref["iv"],
                mode="lines",
                name=f"constant vol ({atm_iv:.2%})",
                line={"dash": "dash", "color": "gray"},
            )
        )

    fig.update_layout(
        title=f"IV smile — expiry {expiry.date()}",
        xaxis_title="log_moneyness",
        yaxis_title="IV",
        margin={"l": 40, "r": 20, "b": 40, "t": 60},
    )
    return fig


def plot_surface_3d(
    surface: IVSurfaceInterpolator | SVISurface | SSVISurface,
    t_range: tuple[float, float],
    k_range: tuple[float, float],
    *,
    n_t: int = 30,
    n_k: int = 40,
) -> go.Figure:
    """Plot an IV surface over a (T, k) grid."""
    t_grid = np.linspace(t_range[0], t_range[1], n_t)
    k_grid = np.linspace(k_range[0], k_range[1], n_k)
    iv_grid = surface.evaluate_grid(t_grid, k_grid)
    if isinstance(surface, SSVISurface):
        title = "SSVI IV surface"
    elif isinstance(surface, SVISurface):
        title = "SVI IV surface"
    else:
        title = "Interpolated IV surface"

    fig = go.Figure(
        data=[
            go.Surface(
                x=t_grid,
                y=k_grid,
                z=iv_grid,
                colorscale="Viridis",
                colorbar={"title": "IV"},
            )
        ]
    )
    fig.update_layout(
        title=title,
        scene={
            "xaxis_title": "T (years)",
            "yaxis_title": "log_moneyness",
            "zaxis_title": "IV",
        },
        margin={"l": 0, "r": 0, "b": 0, "t": 40},
    )
    return fig


def plot_iv_vs_interpolated(error_df: pd.DataFrame) -> go.Figure:
    """Plot market IV against interpolated IV."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=error_df["iv_market"],
            y=error_df["iv_interp"],
            mode="markers",
            name="points",
            marker={"size": 5, "opacity": 0.7},
        )
    )
    min_iv = min(error_df["iv_market"].min(), error_df["iv_interp"].min())
    max_iv = max(error_df["iv_market"].max(), error_df["iv_interp"].max())
    fig.add_trace(
        go.Scatter(
            x=[min_iv, max_iv],
            y=[min_iv, max_iv],
            mode="lines",
            name="y = x",
            line={"dash": "dash", "color": "gray"},
        )
    )
    fig.update_layout(
        title="Market IV vs interpolated IV",
        xaxis_title="IV market",
        yaxis_title="IV interpolated",
        margin={"l": 40, "r": 20, "b": 40, "t": 60},
    )
    return fig


def plot_svi_smile(
    grid: pd.DataFrame,
    expiry: pd.Timestamp,
    params: SVIParameters,
    *,
    n_points: int = 100,
) -> go.Figure:
    """Plot market IV smile with SVI fit overlay for one expiry."""
    subset = grid[grid["expiry"] == expiry].sort_values("log_moneyness")
    if subset.empty:
        msg = f"No data for expiry {expiry}"
        raise ValueError(msg)

    k_min = float(subset["log_moneyness"].min()) - 0.05
    k_max = float(subset["log_moneyness"].max()) + 0.05
    k_grid = np.linspace(k_min, k_max, n_points)
    iv_svi = svi_slice_predictions(k_grid, params)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=subset["log_moneyness"],
            y=subset["iv"],
            mode="markers",
            name="market IV",
            marker={"size": 7},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=k_grid,
            y=iv_svi,
            mode="lines",
            name="SVI fit",
            line={"width": 2},
        )
    )
    fig.update_layout(
        title=f"SVI fit — expiry {expiry.date()}",
        xaxis_title="log_moneyness",
        yaxis_title="IV",
        margin={"l": 40, "r": 20, "b": 40, "t": 60},
    )
    return fig


def plot_svi_fit_errors(metrics_df: pd.DataFrame) -> go.Figure:
    """Plot RMSE IV by expiry for SVI calibration."""
    labels = metrics_df["expiry"].astype(str)
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=metrics_df["rmse_iv"],
                name="RMSE IV",
            )
        ]
    )
    fig.update_layout(
        title="SVI fit RMSE by expiry",
        xaxis_title="expiry",
        yaxis_title="RMSE IV",
        margin={"l": 40, "r": 20, "b": 40, "t": 60},
    )
    return fig


def plot_smile_comparison(
    grid: pd.DataFrame,
    expiry: pd.Timestamp,
    heston_params: HestonParameters,
    *,
    S: float,
    r: float,
    q: float,
    forward: float,
    svi_params: SVIParameters | None = None,
    n_points: int = 100,
) -> go.Figure:
    """Plot market IV smile with optional SVI and Heston overlays for one expiry."""
    subset = grid[grid["expiry"] == expiry].sort_values("log_moneyness")
    if subset.empty:
        msg = f"No data for expiry {expiry}"
        raise ValueError(msg)

    k_min = float(subset["log_moneyness"].min()) - 0.05
    k_max = float(subset["log_moneyness"].max()) + 0.05
    k_grid = np.linspace(k_min, k_max, n_points)
    t_years = float(subset["t_years"].iloc[0])
    iv_heston = heston_implied_vol_slice(k_grid, t_years, forward, r, q, heston_params, S)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=subset["log_moneyness"],
            y=subset["iv"],
            mode="markers",
            name="market IV",
            marker={"size": 7},
        )
    )
    if svi_params is not None:
        iv_svi = svi_slice_predictions(k_grid, svi_params)
        fig.add_trace(
            go.Scatter(
                x=k_grid,
                y=iv_svi,
                mode="lines",
                name="SVI fit",
                line={"width": 2},
            )
        )
    fig.add_trace(
        go.Scatter(
            x=k_grid,
            y=iv_heston,
            mode="lines",
            name="Heston fit",
            line={"width": 2, "dash": "dash"},
        )
    )
    title = "Market vs Heston" if svi_params is None else "Market vs SVI vs Heston"
    fig.update_layout(
        title=f"{title} — expiry {expiry.date()}",
        xaxis_title="log_moneyness",
        yaxis_title="IV",
        margin={"l": 40, "r": 20, "b": 40, "t": 60},
    )
    return fig
