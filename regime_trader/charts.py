"""Plotly figures for the dashboard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .config import REGIME_COLORS
from .metrics import drawdown

GRID = "rgba(255,255,255,0.06)"
SERIES_COLORS = {
    "Regime Portfolio": "#FF9F1C",
    "Momentum only": "#4ADE80",
    "Mean Reversion only": "#F5C451",
    "Pairs only": "#A78BFA",
    "Equal-weight (no regimes)": "#8B929C",
}
BENCH_COLOR = "#ECEEF1"


def _style(fig: go.Figure, height: int = 420, yfmt: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified", font=dict(size=12, family="IBM Plex Mono, monospace", color="#8B929C"),
        hoverlabel=dict(bgcolor="#181818", bordercolor="#2A2A2A", font=dict(color="#ECEEF1")),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, tickformat=yfmt)
    return fig


def _segments(labels: pd.Series):
    """Contiguous runs of the same regime: (start, end, regime)."""
    if labels.empty:
        return []
    grp = (labels != labels.shift()).cumsum()
    out = []
    for _, run in labels.groupby(grp):
        out.append((run.index[0], run.index[-1], run.iloc[0]))
    return out


def shade_regimes(fig, labels: pd.Series, row=None, col=None, opacity=0.13):
    for x0, x1, r in _segments(labels):
        kw = dict(x0=x0, x1=x1, fillcolor=REGIME_COLORS[r], opacity=opacity, line_width=0, layer="below")
        if row is not None:
            kw.update(row=row, col=col)
        fig.add_vrect(**kw)
    # Legend entries for the shaded colors (shapes don't appear in legends)
    present = set(labels)
    for r, c in REGIME_COLORS.items():
        if r not in present:
            continue
        # Use a real date for x (with no y) so the axis is still recognized as a
        # date axis; an x of [None] can make Plotly treat the whole axis as numbers.
        trace = go.Scatter(x=[labels.index[0]], y=[None], mode="markers", name=f"{r} regime",
                           marker=dict(size=12, color=c, symbol="square"), hoverinfo="skip")
        if row is not None:
            fig.add_trace(trace, row=row, col=col)
        else:
            fig.add_trace(trace)


def regime_price(close: pd.Series, regimes: pd.DataFrame, ticker: str,
                 live: dict | None = None) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32],
                        vertical_spacing=0.05)
    c = close.reindex(regimes.index)
    fig.add_trace(go.Scatter(x=c.index, y=c, name=f"{ticker} price",
                             line=dict(color=BENCH_COLOR, width=1.4)), row=1, col=1)
    if live and live.get("source") == "live" and live.get("price") is not None:
        fig.add_trace(go.Scatter(x=[pd.Timestamp(live["as_of"]).tz_localize(None)], y=[live["price"]],
                                 mode="markers+text", name="Now (live)", text=["Now"], textposition="top center",
                                 marker=dict(size=10, color="#FF9F1C", line=dict(color="#0B0C0E", width=2)),
                                 hovertemplate="Live: %{y:,.2f}<extra></extra>"), row=1, col=1)
    shade_regimes(fig, regimes["regime"], row=1, col=1)
    for r in ["Bear", "Base", "Bull"]:
        col = f"P({r})"
        if col in regimes:
            fig.add_trace(go.Scatter(x=regimes.index, y=regimes[col], name=f"P({r})", stackgroup="p",
                                     mode="none", fillcolor=REGIME_COLORS[r], showlegend=False,
                                     hovertemplate="%{y:.0%}"), row=2, col=1)
    fig.update_yaxes(title_text="Price", row=1, col=1)
    fig.update_yaxes(title_text="Probability", tickformat=".0%", range=[0, 1], row=2, col=1)
    fig.update_xaxes(type="date")
    return _style(fig, 560)


def equity_curves(rets: pd.DataFrame, show: list[str], log: bool = True,
                  regimes: pd.Series | None = None) -> go.Figure:
    fig = go.Figure()
    if regimes is not None:
        shade_regimes(fig, regimes.reindex(rets.index).dropna(), opacity=0.08)
    for c in show:
        eq = 10_000 * (1 + rets[c].fillna(0)).cumprod()
        color = SERIES_COLORS.get(c, BENCH_COLOR)
        width = 2.6 if c == "Regime Portfolio" else 1.4
        dash = "dot" if c.startswith("Buy & hold") else None
        fig.add_trace(go.Scatter(x=eq.index, y=eq, name=c,
                                 line=dict(color=color, width=width, dash=dash),
                                 hovertemplate="$%{y:,.0f}"))
    fig.update_yaxes(type="log" if log else "linear", title_text="Value of $10,000", tickprefix="$")
    fig.update_xaxes(type="date")
    return _style(fig, 460)


def drawdowns(rets: pd.DataFrame, show: list[str]) -> go.Figure:
    fig = go.Figure()
    for c in show:
        dd = drawdown(rets[c])
        fig.add_trace(go.Scatter(x=dd.index, y=dd, name=c, fill="tozeroy" if c == "Regime Portfolio" else None,
                                 line=dict(color=SERIES_COLORS.get(c, BENCH_COLOR), width=1.4,
                                           dash="dot" if c.startswith("Buy & hold") else None),
                                 hovertemplate="%{y:.1%}"))
    fig.update_yaxes(title_text="Drop from peak", tickformat=".0%")
    return _style(fig, 300)


def allocation_area(weights: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    colors = {"Momentum": "#4ADE80", "Mean Reversion": "#F5C451", "Pairs": "#A78BFA"}
    for c in weights.columns:
        fig.add_trace(go.Scatter(x=weights.index, y=weights[c], name=c, stackgroup="w", mode="none",
                                 fillcolor=colors[c], hovertemplate="%{y:.0%}"))
    cash = (1 - weights.sum(axis=1)).clip(lower=0)
    fig.add_trace(go.Scatter(x=cash.index, y=cash, name="Cash", stackgroup="w", mode="none",
                             fillcolor="rgba(139,146,156,0.25)", hovertemplate="%{y:.0%}"))
    fig.update_yaxes(tickformat=".0%", range=[0, 1], title_text="Share of capital")
    return _style(fig, 300)


def regime_heatmap(perf: pd.DataFrame) -> go.Figure:
    z = perf.values
    text = [[f"{v:+.0%}" if np.isfinite(v) else "" for v in row] for row in z]
    lim = np.nanmax(np.abs(z)) if np.isfinite(z).any() else 1
    fig = go.Figure(go.Heatmap(z=z, x=list(perf.columns), y=list(perf.index), text=text,
                               texttemplate="%{text}", colorscale=[[0, "#F87171"], [0.5, "#181818"], [1, "#4ADE80"]],
                               zmin=-lim, zmax=lim, showscale=False,
                               hovertemplate="%{y} regime, %{x}: %{text} per year<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _style(fig, 260)


def momentum_chart(close: pd.Series, sig: pd.DataFrame, fast: int, slow: int, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=close.index, y=close, name=ticker, line=dict(color=BENCH_COLOR, width=1.2)))
    fig.add_trace(go.Scatter(x=sig.index, y=sig["sma_fast"], name=f"{fast}-day average", line=dict(color="#FF9F1C", width=1.4)))
    fig.add_trace(go.Scatter(x=sig.index, y=sig["sma_slow"], name=f"{slow}-day average", line=dict(color="#F5C451", width=1.4)))
    _add_markers(fig, close, sig["position"])
    return _style(fig, 420)


def mr_chart(close: pd.Series, sig: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sig.index, y=sig["band_high"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=sig.index, y=sig["band_low"], fill="tonexty", fillcolor="rgba(245,196,81,0.10)",
                             line=dict(width=0), name="Normal range"))
    fig.add_trace(go.Scatter(x=sig.index, y=sig["band_mid"], name="20-day average", line=dict(color="#F5C451", width=1.2)))
    fig.add_trace(go.Scatter(x=close.index, y=close, name=ticker, line=dict(color=BENCH_COLOR, width=1.2)))
    _add_markers(fig, close, sig["position"])
    return _style(fig, 420)


def pairs_chart(sig: pd.DataFrame, entry: float, exit_: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sig.index, y=sig["zscore"], name="Spread z-score", line=dict(color="#A78BFA", width=1.2)))
    for y, name, dash in [(entry, "Entry", "dash"), (-entry, None, "dash"), (exit_, "Exit", "dot"), (-exit_, None, "dot")]:
        fig.add_hline(y=y, line=dict(color="#8B929C", dash=dash, width=1),
                      annotation_text=name, annotation_position="top left" if name else None)
    z = sig["zscore"]
    pos = sig["position"]
    chg = pos.diff().fillna(0)
    ent_long = chg.index[(chg > 0) & (pos > 0)]
    ent_short = chg.index[(chg < 0) & (pos < 0)]
    fig.add_trace(go.Scatter(x=ent_long, y=z.loc[ent_long], mode="markers", name="Buy the spread",
                             marker=dict(color="#4ADE80", size=8, symbol="triangle-up")))
    fig.add_trace(go.Scatter(x=ent_short, y=z.loc[ent_short], mode="markers", name="Sell the spread",
                             marker=dict(color="#F87171", size=8, symbol="triangle-down")))
    fig.update_yaxes(title_text="Std. deviations from normal")
    return _style(fig, 380)


def _add_markers(fig, close, position):
    pos = pd.Series(position, index=close.index) if not isinstance(position, pd.Series) else position
    chg = pos.diff().fillna(0)
    buys = chg.index[chg > 0]
    sells = chg.index[chg < 0]
    fig.add_trace(go.Scatter(x=buys, y=close.reindex(buys), mode="markers", name="Buy",
                             marker=dict(color="#4ADE80", size=8, symbol="triangle-up")))
    fig.add_trace(go.Scatter(x=sells, y=close.reindex(sells), mode="markers", name="Sell",
                             marker=dict(color="#F87171", size=8, symbol="triangle-down")))


def intraday_chart(session: pd.Series, prev_close: float | None, ticker: str) -> go.Figure:
    """Today's price, colored green or red versus yesterday's close."""
    fig = go.Figure()
    if session.empty:
        fig.add_annotation(text="Live intraday data isn't available right now", showarrow=False,
                           x=0.5, y=0.5, xref="paper", yref="paper", font=dict(color="#8B929C"))
        fig = _style(fig, 300)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return fig
    up = prev_close is None or session.iloc[-1] >= prev_close
    color = "#4ADE80" if up else "#F87171"
    fill = "rgba(74,222,128,0.10)" if up else "rgba(248,113,113,0.10)"
    x = session.index.tz_localize(None) if session.index.tz is not None else session.index
    lo = min(session.min(), prev_close or session.min())
    hi = max(session.max(), prev_close or session.max())
    pad = (hi - lo) * 0.15 or hi * 0.002
    fig.add_trace(go.Scatter(x=x, y=session.values, name=ticker, mode="lines",
                             line=dict(color=color, width=2), fill="tozeroy", fillcolor=fill,
                             hovertemplate="%{x|%I:%M %p}: %{y:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[x[-1]], y=[session.iloc[-1]], mode="markers", showlegend=False,
                             marker=dict(size=9, color=color, line=dict(color="#0B0C0E", width=2)),
                             hoverinfo="skip"))
    if prev_close:
        fig.add_hline(y=prev_close, line=dict(color="#8B929C", dash="dot", width=1),
                      annotation_text="Yesterday's close", annotation_position="bottom left")
    fig.update_yaxes(range=[lo - pad, hi + pad], title_text="Price")
    fig.update_xaxes(tickformat="%I:%M %p")
    fig.update_layout(showlegend=False)
    return _style(fig, 300)


def paper_equity(curve: pd.Series, bench: pd.Series | None, ticker: str) -> go.Figure:
    """Paper account value over time vs simply buying and holding."""
    fig = go.Figure()
    if bench is not None and len(bench):
        fig.add_trace(go.Scatter(x=bench.index, y=bench.values, name=f"Buy & hold {ticker}",
                                 line=dict(color=BENCH_COLOR, width=1.4, dash="dot"),
                                 hovertemplate="$%{y:,.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=curve.index, y=curve.values, name="Paper account",
                             mode="lines+markers", line=dict(color="#FF9F1C", width=2.6),
                             marker=dict(size=6), hovertemplate="$%{y:,.2f}<extra></extra>"))
    vals = list(curve.values) + (list(bench.values) if bench is not None else [])
    lo, hi = min(vals), max(vals)
    pad = max((hi - lo) * 0.2, hi * 0.004)
    fig.update_yaxes(range=[lo - pad, hi + pad], tickprefix="$", title_text="Account value")
    return _style(fig, 340)


def gauge(probs: dict) -> go.Figure:
    order = [r for r in ["Bear", "Base", "Bull"] if r in probs]
    fig = go.Figure(go.Bar(x=[probs[r] for r in order], y=order, orientation="h",
                           marker_color=[REGIME_COLORS[r] for r in order],
                           text=[f"{probs[r]:.0%}" for r in order], textposition="auto",
                           hovertemplate="%{y}: %{x:.0%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1], tickformat=".0%", showgrid=False)
    return _style(fig, 180)
