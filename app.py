"""Signal & State Analytics dashboard.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import logging
import warnings
from datetime import date, datetime

import numpy as np
import pandas as pd
import streamlit as st

from regime_trader import charts, live, recommend, warmstart
from regime_trader.backtest import STRATS, regime_performance, run_backtest
from regime_trader.config import (DEFAULT_ALLOCATION, REGIME_COLORS, UNIVERSES, Settings,
                                  asset_class_of, default_pair)
from regime_trader.metrics import format_table
from regime_trader.paper import PaperAccount
from regime_trader.strategies import STRATEGY_INFO

warnings.filterwarnings("ignore")
logging.getLogger("hmmlearn").setLevel(logging.ERROR)
logging.getLogger("yfinance").setLevel(logging.CRITICAL)

APP_NAME = "Signal & State Analytics"
ACCENT = "#FF9F1C"
st.set_page_config(page_title=APP_NAME, page_icon="▲", layout="wide")

FOOTER = ("Personal Project, not financial advice. Performed and Created By Raymond Tutiven. "
          "BackTest does not guarantee future results.")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter+Tight:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{--bg:#0A0A0A;--dot:#1A1A1A;--card:#111111;--card2:#181818;--line:#2A2A2A;--ink:#F2F2F2;--muted:#9A9A9A;--faint:#666;--acc:#FF9F1C;--pos:#4ADE80;--neg:#F87171;--gold:#F5C451}

html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp h5, .stApp input, .stApp textarea {font-family:'Inter Tight', system-ui, sans-serif !important;}
.stApp button, .stApp [data-baseweb="select"], .stApp [data-testid="stMetricLabel"], .stApp [data-testid="stMetricValue"],
.stApp code, .stApp table, .stApp [data-testid="stDataFrame"] {font-family:'IBM Plex Mono', ui-monospace, monospace !important;}

/* dot-grid background */
.stApp {background-color:var(--bg); background-image:radial-gradient(var(--dot) 1px, transparent 1px); background-size:22px 22px; color:var(--ink);}
[data-testid="stHeader"] {background:color-mix(in srgb, var(--bg) 82%, transparent); backdrop-filter:blur(10px); border-bottom:1px solid var(--line);}
.block-container {padding-top:1.6rem; max-width:1220px;}
.stApp h1, .stApp h2 {letter-spacing:-0.02em; font-weight:700; color:var(--ink);}
.stApp h3 {font-weight:600; color:var(--ink);}
/* section titles get the ■ label look */
.stApp h3::before {content:""; display:inline-block; width:8px; height:8px; background:var(--acc); margin-right:10px; vertical-align:4px;}
.stApp p, .stApp li {color:var(--muted);}

/* sidebar */
[data-testid="stSidebar"] {background:var(--card); border-right:1px solid var(--line);}
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p {color:var(--muted) !important; font-family:'IBM Plex Mono', monospace !important; font-size:0.82rem !important;}

/* tabs: monospace terminal tabs */
.stTabs [data-baseweb="tab-list"] {gap:4px; flex-wrap:wrap; background:var(--card); padding:6px; border:1px solid var(--line); border-radius:12px;}
.stTabs [data-baseweb="tab"] {height:38px; padding:0 16px; border-radius:8px; color:var(--muted); background:transparent;
  font-family:'IBM Plex Mono', monospace !important; font-size:0.82rem; text-transform:lowercase;}
.stTabs [data-baseweb="tab"] p {font-family:'IBM Plex Mono', monospace !important; color:inherit !important;}
.stTabs [data-baseweb="tab"]:hover {background:var(--card2); color:var(--ink);}
.stTabs [aria-selected="true"] {background:color-mix(in srgb, var(--acc) 12%, transparent) !important; color:var(--acc) !important;
  box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--acc) 40%, transparent);}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}

/* wordmark */
.brand {font:600 1.05rem 'IBM Plex Mono', monospace; color:var(--ink); letter-spacing:-0.01em;}
.brand b {color:var(--muted); font-weight:400;}
.brand span {color:var(--acc);}
.sq {display:inline-block; width:8px; height:8px; background:var(--acc); margin-right:8px; vertical-align:1px;}
.brand .sq {margin-right:9px;}

/* hero */
.hero {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:1.7rem 1.9rem;
  display:flex; flex-wrap:wrap; gap:1.6rem; align-items:center; margin-bottom:1rem;}
.hero .left {flex:1 1 380px;}
.hero .right {flex:0 1 300px; display:flex; flex-direction:column; gap:0.45rem; font-family:'IBM Plex Mono', monospace;}
.hero .eyebrow {font:500 0.72rem 'IBM Plex Mono', monospace; letter-spacing:1.4px; text-transform:uppercase; color:var(--muted);}
.hero h1 {margin:0.5rem 0 0.4rem 0 !important; padding:0 !important; font-size:2.2rem !important; line-height:1.12;}
.hero p {margin:0; font-size:1.02rem; line-height:1.55; color:var(--muted);}
.bar-row {display:flex; justify-content:space-between; font-size:0.82rem; font-weight:500;}
.bar {height:6px; border-radius:999px; background:var(--card2); overflow:hidden;}
.bar div {height:6px; border-radius:999px;}

/* cards */
.card {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:1.15rem 1.25rem; height:100%;}
.card .label {font:500 0.7rem 'IBM Plex Mono', monospace; letter-spacing:1.3px; text-transform:uppercase; color:var(--muted);}
.card .value {font:600 1.7rem 'IBM Plex Mono', monospace; margin-top:0.35rem; color:var(--ink); letter-spacing:-0.02em;}
.card .sub {font:400 0.8rem 'IBM Plex Mono', monospace; color:var(--faint); margin-top:0.25rem;}
.pill {display:inline-block; padding:0.15rem 0.7rem; border-radius:999px; font:500 0.8rem 'IBM Plex Mono', monospace;}
.step {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:1.1rem 1.2rem; height:100%;}
.step .n {color:var(--acc); font:500 0.72rem 'IBM Plex Mono', monospace; letter-spacing:0.12em;}
.step h5 {margin:0.3rem 0 0.4rem 0; font-weight:600; color:var(--ink);}
.step p {font-size:0.92rem; color:var(--muted); line-height:1.5;}

/* explain boxes: like a code comment */
.explain {background:var(--card2); border:1px solid var(--line); border-left:3px solid var(--acc); border-radius:10px; padding:1rem 1.2rem; margin:0.5rem 0 1.6rem 0;}
.explain h4 {margin:0 0 0.4rem 0 !important; padding:0 !important; font:500 0.85rem 'IBM Plex Mono', monospace !important; color:var(--acc);}
.explain p, .explain li {font-size:0.92rem; line-height:1.55; margin-bottom:0.25rem; color:var(--muted);}
.explain b {color:var(--ink);}
.explain .take {margin-top:0.6rem; padding-top:0.6rem; border-top:1px dashed var(--line);}

/* charts, tables, metrics */
[data-testid="stPlotlyChart"] {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:0.6rem 0.8rem;}
[data-testid="stDataFrame"] {border:1px solid var(--line); border-radius:12px; overflow:hidden;}
[data-testid="stMetric"] {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:0.8rem 1rem;}
[data-testid="stMetricLabel"] p {color:var(--muted) !important; font-size:0.78rem !important;}

/* live strip: ticker tape */
.live {display:flex; flex-wrap:wrap; align-items:center; gap:0.6rem 1rem; background:var(--card); border:1px solid var(--line);
  border-radius:12px; padding:0.65rem 1rem; margin-bottom:1rem; font:400 0.85rem 'IBM Plex Mono', monospace;}
.live .status {display:flex; align-items:center; gap:0.45rem; color:var(--muted);}
.live .dot {width:8px; height:8px; border-radius:999px; display:inline-block; animation:ping 2.2s infinite;}
@keyframes ping {0%{box-shadow:0 0 0 0 rgba(74,222,128,.5)} 70%{box-shadow:0 0 0 8px transparent} 100%{box-shadow:0 0 0 0 transparent}}
.live .chip {display:flex; gap:0.5rem; align-items:baseline; padding:0.2rem 0.7rem; border-radius:6px; background:var(--card2); border:1px solid var(--line);}
.live .chip b {color:var(--ink); font-weight:600;}
.live .chip .px {font-variant-numeric:tabular-nums; color:var(--ink);}
.live .when {margin-left:auto; font-size:0.75rem; color:var(--faint);}

/* buttons */
.stButton button {border-radius:999px !important; border:1px solid var(--line) !important; background:var(--card2) !important; color:var(--ink) !important;}
.stButton button:hover {border-color:var(--acc) !important; color:var(--acc) !important;}
.stButton button[kind="primary"] {background:var(--acc) !important; color:#1A0E00 !important; border-color:var(--acc) !important;}

.disclaimer {font:400 0.75rem 'IBM Plex Mono', monospace; color:var(--faint); text-align:center; margin-top:1rem;}

/* hover */
.card, .step, .explain, .hero, [data-testid="stMetric"], [data-testid="stPlotlyChart"] {transition:border-color .2s, transform .2s;}
.card:hover, .step:hover, [data-testid="stMetric"]:hover {transform:translateY(-2px); border-color:color-mix(in srgb, var(--acc) 45%, var(--line));}
.hero:hover, [data-testid="stPlotlyChart"]:hover {border-color:color-mix(in srgb, var(--acc) 30%, var(--line));}
@media (prefers-reduced-motion: reduce) {
  .card, .step, .explain, .hero, [data-testid="stMetric"], [data-testid="stPlotlyChart"], .live .dot {transition:none; animation:none;}
  .card:hover, .step:hover, [data-testid="stMetric"]:hover {transform:none;}
}
/* newer Streamlit tab markup */
.stTabs [role="tablist"] {gap:4px; flex-wrap:wrap; background:var(--card); padding:6px; border:1px solid var(--line); border-radius:12px;}
.stTabs [role="tablist"] > div:not([role="tab"]) {display:none;}
.stTabs [role="tab"] {padding:8px 16px; border-radius:8px; color:var(--muted); border:none !important;}
.stTabs [role="tab"] p {font-family:'IBM Plex Mono', monospace !important; font-size:0.82rem !important; text-transform:lowercase; color:inherit !important;}
.stTabs [role="tab"]:hover {background:var(--card2); color:var(--ink);}
.stTabs [role="tab"][aria-selected="true"] {background:color-mix(in srgb, var(--acc) 12%, transparent); color:var(--acc);
  box-shadow:inset 0 0 0 1px color-mix(in srgb, var(--acc) 40%, transparent);}
/* readable primary button + chips */
[data-testid="stBaseButton-primary"], .stButton button[kind="primary"] {background:var(--acc) !important; border-color:var(--acc) !important;}
[data-testid="stBaseButton-primary"] p, .stButton button[kind="primary"] p {color:#1A0E00 !important; font-weight:600;}
[data-baseweb="tag"] {background:color-mix(in srgb, var(--acc) 15%, transparent) !important; border:1px solid color-mix(in srgb, var(--acc) 45%, transparent);}
[data-baseweb="tag"] span {color:var(--acc) !important; font-family:'IBM Plex Mono', monospace !important;}

/* custom "computing" indicator instead of Streamlit's running icons */
[data-testid="stStatusWidgetRunningIcon"], [data-testid="stStatusWidgetRunningManIcon"], [data-testid="stStatusWidgetNewYearsIcon"] {display:none !important;}
[data-testid="stStatusWidget"] {display:flex; align-items:center;}
[data-testid="stStatusWidget"]::before {content:""; width:3px; height:14px; margin-right:22px; background:var(--acc); border-radius:1px;
  box-shadow:6px 0 0 var(--acc), 12px 0 0 var(--acc); animation:ssaBars 0.9s ease-in-out infinite; order:-2;}
[data-testid="stStatusWidget"]::after {content:"computing"; font:500 11px 'IBM Plex Mono', monospace; letter-spacing:1.4px;
  text-transform:uppercase; color:var(--acc); margin:0 14px 0 4px; order:-1;}
@keyframes ssaBars {0%,100% {transform:scaleY(.45)} 50% {transform:scaleY(1)}}
[data-testid="stAppDeployButton"], [data-testid="stDeployButton"] {display:none !important;}

</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------- helpers

def explain(title: str, what: str, how: list[str], takeaway: str | None = None):
    """Beginner-friendly 'What am I looking at?' box under a chart."""
    items = "".join(f"<li>{h}</li>" for h in how)
    take = f'<p class="take"><b>Right now:</b> {takeaway}</p>' if takeaway else ""
    st.markdown(f'<div class="explain"><h4>📘 {title}</h4><p>{what}</p><ul>{items}</ul>{take}</div>',
                unsafe_allow_html=True)


def card(label: str, value: str, sub: str = "", color: str | None = None):
    style = f' style="color:{color}"' if color else ""
    st.markdown(f'<div class="card"><div class="label">{label}</div>'
                f'<div class="value"{style}>{value}</div><div class="sub">{sub}</div></div>',
                unsafe_allow_html=True)


USED_IN = {"Bull": "Momentum (100%)", "Base": "Momentum (50%) + cash", "Bear": "Mean Reversion (70%) + cash"}


def pill(regime: str) -> str:
    c = REGIME_COLORS.get(regime, "#9A9A9A")
    return f'<span class="pill" style="background:{c}1A;color:{c};border:1px solid {c}55">{regime}</span>'


@st.cache_data(show_spinner=False, max_entries=20)
def cached_backtest(params: tuple, allocation: tuple, day: str):
    """``day`` is part of the cache key, so prices and the model refresh once per day."""
    kw = dict(params)
    kw["allocation"] = {r: dict(v) for r, v in allocation}
    s = Settings(**kw)
    res = run_backtest(s, warm_regimes=warmstart.load(s))
    warmstart.save(s, res.raw_regimes)
    return res


@st.cache_data(ttl=25, show_spinner=False)
def cached_quote(ticker: str, daily_close: pd.Series) -> dict:
    """Live quote, shared by every live section and re-downloaded at most every 25 seconds."""
    return live.quote(ticker, daily_close)


def live_quotes(res) -> dict:
    return {t: cached_quote(t, res.prices[t]) for t in res.prices.columns}


def fmt_price(p: float | None) -> str:
    if p is None:
        return "—"
    return f"{p:,.2f}" if p >= 1 else f"{p:,.4f}"


# ----------------------------------------------------------------------------- sidebar

with st.sidebar:
    st.markdown('<div class="brand"><span class="sq"></span>signal<b>&amp;</b>state <span>analytics</span></div>', unsafe_allow_html=True)
    st.caption("Reads the market's mood, then uses the strategy built for it.")

    asset_class = st.radio("What do you want to trade?", list(UNIVERSES), horizontal=True)
    universe = UNIVERSES[asset_class]
    choice = st.selectbox("Asset", list(universe) + ["Custom ticker…"],
                          format_func=lambda t: f"{t} · {universe[t][0]}" if t in universe else t)
    if choice == "Custom ticker…":
        ticker = st.text_input("Yahoo Finance ticker", "TSLA" if asset_class != "Crypto" else "DOGE-USD").strip().upper()
    else:
        ticker = choice
    pair_ticker = st.text_input("Pair partner (for pairs trading)", default_pair(ticker)).strip().upper()

    default_start = date(2015, 1, 1) if asset_class != "Crypto" else date(2017, 1, 1)
    start = st.date_input("Start date", default_start, min_value=date(2000, 1, 1), max_value=date.today())

    st.markdown("---")
    mode = st.radio("Allocation", ["Rule-based", "Adaptive"], horizontal=True,
                    help="Rule-based: fixed mix per regime (editable below). "
                         "Adaptive: learns from earlier history which strategy worked best in each regime.")
    soft = st.toggle("Blend by regime probability", True,
                     help="On: a market that looks 70% Bull / 30% Base gets a 70/30 blend of those allocations. "
                          "Off: only the single most likely regime is used.")
    allow_short = st.toggle("Allow short selling", True,
                            help="Lets mean reversion bet on prices falling. Pairs trading always uses a long and a short leg.")
    cost_bps = st.slider("Trading cost (bps per trade)", 0.0, 30.0, 5.0 if asset_class != "Crypto" else 10.0, 1.0,
                         help="1 bp = 0.01%. Covers commissions, spreads and slippage.")
    target_vol = st.slider("Target volatility", 0.05, 0.40, 0.15, 0.01, format="%.2f",
                           help="Positions are sized so each strategy aims for this yearly volatility.")

    with st.expander("Strategy settings"):
        mom_fast = st.number_input("Momentum fast average (days)", 5, 100, 20)
        mom_slow = st.number_input("Momentum slow average (days)", 20, 300, 100)
        mr_lookback = st.number_input("Mean reversion lookback (days)", 5, 100, 20)
        mr_entry = st.slider("Mean reversion entry (std)", 0.5, 3.0, 1.0, 0.1)
        pairs_lookback = st.number_input("Pairs lookback (days)", 20, 250, 60)
        pairs_entry = st.slider("Pairs entry (std)", 1.0, 3.5, 2.0, 0.1)

    with st.expander("Rule-based allocation"):
        st.caption("Share of capital each strategy gets in each regime. The rest stays in cash.")
        alloc = {}
        for r in ["Bull", "Base", "Bear"]:
            st.markdown(f"**{r}**")
            cols = st.columns(3)
            row = {}
            for i, sname in enumerate(STRATS):
                row[sname] = cols[i].number_input(sname.split()[0], 0.0, 1.0, DEFAULT_ALLOCATION[r][sname],
                                                  0.1, key=f"a_{r}_{sname}")
            total = sum(row.values())
            if total > 1:
                row = {k: v / total for k, v in row.items()}
            alloc[r] = row

    run = st.button("Run analysis", type="primary", width="stretch")
    if st.button("Refresh market data", width="stretch",
                 help="Prices refresh automatically once a day, and live prices every 30 seconds. "
                      "Use this to re-download everything and retrain the model right now."):
        cached_backtest.clear()
        cached_quote.clear()

params = dict(ticker=ticker, pair_ticker=pair_ticker, start=str(start), asset_class=asset_class_of(ticker)
              if choice == "Custom ticker…" else asset_class,
              allocation_mode=mode, soft_routing=soft, allow_short=allow_short, cost_bps=cost_bps,
              target_vol=target_vol, mom_fast=int(mom_fast), mom_slow=int(mom_slow),
              mr_lookback=int(mr_lookback), mr_entry_z=float(mr_entry),
              pairs_lookback=int(pairs_lookback), pairs_entry_z=float(pairs_entry))
alloc_key = tuple((r, tuple(sorted(v.items()))) for r, v in alloc.items())

if "params" not in st.session_state or run:
    st.session_state.params = (tuple(sorted(params.items())), alloc_key)

try:
    with st.spinner("Downloading prices, training the regime model and running the backtest…"):
        res = cached_backtest(*st.session_state.params, day=date.today().isoformat())
except Exception as e:  # noqa: BLE001
    st.error(f"Could not run the analysis: {e}")
    st.stop()

s = res.settings
rec = recommend.build(res)
names = list(res.metrics.index)
port, bench = "Regime Portfolio", f"Buy & hold {s.ticker}"

# ----------------------------------------------------------------------------- header

if "demo" in res.data_source:
    st.warning("**Demo data.** Real prices could not be downloaded (no internet connection or Yahoo Finance is "
               "unavailable), so this run uses simulated prices. Everything works the same way, but the numbers "
               "are not real market history.", icon="⚠️")

asset_name = next((v[s.ticker][0] for v in UNIVERSES.values() if s.ticker in v), s.ticker)
data_note = ("demo data" if "demo" in res.data_source
             else f"{res.regimes.index[0]:%b %Y} to {res.regimes.index[-1]:%b %d, %Y}")
bars = ""
for r in ["Bull", "Base", "Bear"]:
    p = rec["probs"].get(r, 0.0)
    c = REGIME_COLORS[r]
    bars += (f'<div class="bar-row"><span style="color:{c}">{r}</span><span>{p:.0%}</span></div>'
             f'<div class="bar"><div style="width:{p * 100:.1f}%;background:{c}"></div></div>')
rc = REGIME_COLORS[rec["regime"]]
st.markdown(f"""
<div class="hero">
  <div class="left">
    <div class="eyebrow"><span class="sq"></span>{s.ticker} · {asset_name} · compared with {s.pair_ticker} · {data_note}</div>
    <h1>The market looks <span style="color:{rc}">{rec['regime']}</span> right now</h1>
    <p>{rec['story']} The model is {rec['confidence']:.0%} sure, and this mood has lasted {rec['days_in_regime']} days.</p>
  </div>
  <div class="right">{bars}</div>
</div>""", unsafe_allow_html=True)


@st.fragment(run_every="30s")
def live_strip():
    """Live prices across the top. Re-runs by itself every 30 seconds."""
    is_open, status = live.market_status(s.asset_class)
    qs = live_quotes(res)
    chips = []
    for t in res.prices.columns:
        q = qs[t]
        ch = q["change"]
        col = "#8B929C" if ch is None else ("#4ADE80" if ch >= 0 else "#F87171")
        ch_txt = "" if ch is None else f"{'▲' if ch >= 0 else '▼'} {ch:+.2%}"
        chips.append(f'<div class="chip"><b>{t}</b><span class="px">{fmt_price(q["price"])}</span>'
                     f'<span style="color:{col}">{ch_txt}</span></div>')
    main = qs[s.ticker]
    if main["source"] == "live":
        when = f"Updated {datetime.now().strftime('%I:%M:%S %p')} · price from {main['as_of']:%I:%M %p} ET"
    elif main["source"] == "last close":
        when = "Live prices unavailable · showing the last closing price"
    else:
        when = "Live prices unavailable"
    dot = "#4ADE80" if is_open and main["source"] == "live" else "#5C626B"
    st.markdown(f"""
<div class="live">
  <div class="status"><span class="dot" style="background:{dot}"></span>{status}</div>
  {''.join(chips)}
  <div class="when">{when} · refreshes every 30s</div>
</div>""", unsafe_allow_html=True)


live_strip()

m, bm0 = res.metrics.loc[port], res.metrics.loc[bench]
main_pos = rec["positions"][s.ticker]
c1, c2, c3 = st.columns(3)
with c1:
    card("Today's plan", "All cash" if abs(main_pos) < 0.005 else f"{abs(main_pos):.0%} {'in' if main_pos >= 0 else 'short'} {s.ticker}",
         f"{rec['positions']['Cash']:.0%} kept in cash")
with c2:
    better = "Higher" if m["Sharpe"] > bm0["Sharpe"] else "Lower"
    card("Return score (Sharpe)", f"{m['Sharpe']:.2f}", f"{better} than buy & hold ({bm0['Sharpe']:.2f})", ACCENT)
with c3:
    card("Worst drop", f"{m['Max drawdown']:.0%}", f"Buy & hold fell {bm0['Max drawdown']:.0%}")

st.write("")
tabs = st.tabs(["Start here", "Market regime", "Recommendation", "Backtest",
                "Strategies", "Paper trading", "How it works"])

# ----------------------------------------------------------------------------- 1. tutorial

with tabs[0]:
    st.markdown(f"## Welcome to {APP_NAME}")
    st.markdown(
        "The stock market has moods. Sometimes prices climb steadily, sometimes they go nowhere, and "
        "sometimes they drop fast. We call each mood a **regime**.\n\n"
        "A trading plan that makes money in one mood can lose money in another. So this app does two things:\n"
        "1. It figures out **which mood the market is in right now**.\n"
        "2. It picks **the trading plan that fits that mood**.")

    st.markdown("### The three market moods")
    r1, r2, r3 = st.columns(3)
    for col, r, desc in [
        (r1, "Bull", "Prices are going up, and the ride is smooth. A good time to follow the trend."),
        (r2, "Base", "Prices are moving sideways, bouncing up and down without going anywhere."),
        (r3, "Bear", "Prices are falling, and they're jumping around a lot. A time to be careful."),
    ]:
        with col:
            st.markdown(f'<div class="step">{pill(r)}<p style="margin-top:0.6rem">{desc}</p>'
                        f'<p><b>Strategy used:</b> {USED_IN[r]}</p></div>',
                        unsafe_allow_html=True)

    st.markdown("### How to use this app in 5 steps")
    steps = [
        ("Pick what to trade", "On the left, choose ETFs, Stocks or Crypto, then pick one. Then click <b>Run analysis</b>."),
        ("See the market's mood", "Open the <b>Market regime</b> tab. The chart is colored green, yellow or red to show the mood."),
        ("Read the plan", "The <b>Recommendation</b> tab tells you what the system would buy, how much, and why."),
        ("Check the track record", "The <b>Backtest</b> tab shows how the system would have done in the past."),
        ("Practice with fake money", "The <b>Paper trading</b> tab gives you a pretend $10,000 account to test it."),
    ]
    cols = st.columns(5)
    for i, (col, (h, p)) in enumerate(zip(cols, steps), 1):
        with col:
            st.markdown(f'<div class="step"><div class="n">STEP {i}</div><h5>{h}</h5><p>{p}</p></div>',
                        unsafe_allow_html=True)

    st.markdown("### Words you'll see")
    st.caption("Hover over a box to bring it forward.")
    glossary = [
        ("Regime", "The market's mood right now: Bull (going up), Base (going sideways) or Bear (going down)."),
        ("Hidden Markov Model", "The math that guesses the market's mood. It looks at how much prices moved and how bumpy the ride was, then picks the mood that fits best."),
        ("Momentum", "Buying something because it's already going up, and riding it while it keeps going."),
        ("Mean reversion", "When a price moves unusually far from its normal level, betting it comes back. Like a rubber band snapping back."),
        ("Pairs trading", "Two things that usually move together, like Coke and Pepsi. When one gets ahead of the other, bet the gap closes."),
        ("Short selling", "Making money when a price goes down. You borrow it, sell it, then buy it back cheaper later."),
        ("Backtest", "Testing the plan on past prices to see how it would have done. Like replaying an old game."),
        ("Sharpe ratio", "A score for how much you earned compared to how bumpy the ride was. Higher is better; above 1 is good."),
        ("Max drawdown", "The biggest drop from a high point. -30% means $10,000 fell to $7,000 at the worst moment."),
        ("Volatility", "How much the price jumps around. High volatility means big swings up and down."),
        ("Look-ahead bias", "Cheating by accident: using information from the future in a test. This app is built so that can't happen."),
        ("Paper trading", "Practicing with pretend money and real prices, so you can test without risk."),
    ]
    for i in range(0, len(glossary), 3):
        cols = st.columns(3)
        for col, (term, meaning) in zip(cols, glossary[i:i + 3]):
            with col:
                st.markdown(f'<div class="step" style="margin-bottom:0.8rem"><h5>{term}</h5><p>{meaning}</p></div>',
                            unsafe_allow_html=True)
    st.info("Every chart in this app has a **📘 What am I looking at?** box under it that explains how to read it.")
    st.markdown(f'<p class="disclaimer">{FOOTER}</p>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------- 2. regime

with tabs[1]:
    st.markdown(f"## Current regime: {pill(rec['regime'])}", unsafe_allow_html=True)

    @st.fragment(run_every="30s")
    def live_today():
        q = live_quotes(res)[s.ticker]
        st.markdown(f"### Today's price, live")
        st.plotly_chart(charts.intraday_chart(q["session"], q["prev_close"], s.ticker), width="stretch",
                        key="intraday_chart")
        if q["source"] == "live":
            ch = q["change"]
            move = "" if ch is None else (f"{'up' if ch >= 0 else 'down'} {abs(ch):.2%} from yesterday's close")
            take = f"{s.ticker} is at {fmt_price(q['price'])}, {move}. Last update {q['as_of']:%I:%M %p} ET."
        else:
            take = "Live data isn't available right now, so this chart is empty. The rest of the app uses daily closing prices."
        explain("What am I looking at?",
                f"How {s.ticker}'s price has moved today, in 5-minute steps. It updates by itself every 30 seconds.",
                ["<b style='color:#4ADE80'>Green</b> means it's above yesterday's closing price, "
                 "<b style='color:#F87171'>red</b> means below.",
                 "The dotted line is yesterday's closing price.",
                 "The market mood and the plan only change once a day, after the market closes. "
                 "That's on purpose: it stops the system from overreacting to every wiggle during the day."],
                take)

    live_today()

    st.markdown("### Long-term price, colored by mood")
    left, right = st.columns([3, 1])
    with left:
        @st.fragment(run_every="60s")
        def live_regime_chart():
            q = live_quotes(res)[s.ticker]
            st.plotly_chart(charts.regime_price(res.prices[s.ticker], res.regimes, s.ticker, live=q),
                            width="stretch", key="regime_chart")
        live_regime_chart()
    with right:
        st.markdown("**Today's regime probabilities**")
        st.plotly_chart(charts.gauge(rec["probs"]), width="stretch")
        if rec["stay_prob"] is not None:
            st.metric("Chance the regime holds tomorrow", f"{rec['stay_prob']:.0%}")
        st.metric("Days in this regime", rec["days_in_regime"])

    counts = res.regimes["regime"].value_counts(normalize=True)
    explain(
        "What am I looking at?",
        f"The dark line is the price of {s.ticker}. The background color is the market's mood on each "
        "day. The model only used information it had on that day, so it never peeks at the future. "
        "The blue <b>Now</b> dot is today's live price.",
        ["<b style='color:#4ADE80'>Green</b> = Bull (going up), <b style='color:#F5C451'>yellow</b> = Base "
         "(going sideways), <b style='color:#F87171'>red</b> = Bear (going down).",
         "The smaller chart at the bottom shows how sure the model is. One solid color means it's very sure. "
         "Mixed colors mean it's not sure.",
         "A good sign: red shows up when prices drop hard, and green shows up when prices climb steadily."],
        f"The market looks <b>{rec['regime']}</b>, and the model is {rec['confidence']:.0%} sure. Over this whole period, "
        + ", ".join(f"{r} {counts.get(r, 0):.0%}" for r in ["Bull", "Base", "Bear"]) + " of days.")

    st.markdown("### What each regime looks like")
    a, b = st.columns(2)
    with a:
        stats = res.regime_summary.stats.copy()
        show = stats.copy().astype(object)
        show["Avg annual return"] = stats["Avg annual return"].map("{:+.0%}".format)
        show["Annual volatility"] = stats["Annual volatility"].map("{:.0%}".format)
        show["Typical length (days)"] = stats["Typical length (days)"].map("{:.0f}".format)
        st.dataframe(show, width="stretch")
        explain("What each mood is like",
                "What the model learned about each mood from past prices.",
                ["<b>Avg annual return</b>: how much the price usually gains or loses in a year during this mood.",
                 "<b>Annual volatility</b>: how bumpy the ride is. Bear should be the bumpiest.",
                 "<b>Typical length</b>: how many days a mood usually lasts once it starts."])
    with b:
        tm = res.regime_summary.transitions
        st.dataframe(tm.style.format("{:.1%}"), width="stretch")
        explain("How moods change",
                "The chance that tomorrow's mood is the one in the column, if today's mood is the one in the row.",
                ["Pick a row (today's mood) and read across to see tomorrow's chances.",
                 "Big numbers going diagonally from top-left to bottom-right mean moods usually stick around for a while.",
                 "Example: from Bull, how likely is the market to flip straight to Bear tomorrow?"])

# ----------------------------------------------------------------------------- 3. recommendation

with tabs[2]:
    st.markdown(f"## Recommendation for {s.ticker} · {rec['date']:%b %d, %Y}")
    color = REGIME_COLORS[rec["regime"]]
    st.markdown(f"""
<div class="card">
  <div class="label">The plan for today</div>
  <div class="value" style="color:{color}">{rec['stance']}</div>
  <p style="margin-top:0.5rem">{rec['story']}</p>
</div>""", unsafe_allow_html=True)
    st.write("")

    a, b = st.columns([1, 1])
    with a:
        st.markdown("### Suggested portfolio")
        for line in rec["actions"]:
            st.markdown(f"- **{line}**")
        pos = rec["positions"]
        pos_df = pd.DataFrame({"Asset": list(pos), "Target": list(pos.values())})
        st.dataframe(pos_df.style.format({"Target": "{:+.0%}"}), hide_index=True, width="stretch")
    with b:
        st.markdown("### Risk check")
        for r in rec["risks"]:
            st.markdown(f"- {r}")
        if rec["watch"]:
            st.markdown(f"**What would change the call:** {rec['watch']}")

    st.markdown("### Why: what each strategy says today")
    vt = pd.DataFrame(rec["views"])
    vt["Capital share"] = vt["Capital share"].map("{:.0%}".format)
    vt["Exposure"] = vt["Exposure"].map("{:+.0%}".format)
    st.dataframe(vt[["Strategy", "Built for", "Capital share", "Exposure", "Signal"]], hide_index=True,
                 width="stretch")
    explain(
        "How to read the recommendation",
        "Think of it like a team. The market's mood decides <b>how much money each strategy gets</b>. "
        "Then each strategy decides <b>whether to actually use it</b> today.",
        ["<b>Capital share</b>: how much money each strategy is given, based on the market's mood.",
         "<b>Exposure</b>: how much it's actually using right now. A strategy can be given money and still "
         "sit it out if it doesn't see a good trade.",
         "<b>Cash</b>: money that isn't being used. Holding lots of cash in a Bear market is on purpose. It's playing defense."],
        f"{rec['stance']} stance. " + " ".join(rec["actions"][:2]) + ".")

    st.markdown("### How the allocation has changed over time")
    st.plotly_chart(charts.allocation_area(res.weights.tail(s.periods_per_year * 2)), width="stretch")
    explain("What am I looking at?",
            "How the money was split between the three strategies and cash over the last two years.",
            ["<b>Green</b> (momentum) should get bigger when the market is going up.",
             "<b>Yellow</b> (mean reversion) should show up when the market is in a Bear selloff.",
             "<b>Gray</b> (cash) should get bigger when the market is falling, because the system steps aside."])
    st.markdown(f'<p class="disclaimer">{FOOTER}</p>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------- 4. backtest

with tabs[3]:
    st.markdown("## Backtest: how would it have done?")
    default_show = [port, bench, "Equal-weight (no regimes)"]
    show = st.multiselect("Compare", names, default=default_show)
    log = st.toggle("Log scale", True, help="Log scale makes equal percentage moves look the same size. "
                    "Best for long periods or volatile assets like crypto.")
    st.plotly_chart(charts.equity_curves(res.returns, show or default_show, log, res.regimes["regime"]),
                    width="stretch")
    pm, bm = res.metrics.loc[port], res.metrics.loc[bench]
    explain(
        "What am I looking at?",
        "Imagine you started with $10,000. Each line shows how much you'd have over time with each plan, "
        "after paying trading fees.",
        ["<b>Regime Portfolio</b> (thick blue line) is this system, which switches strategies with the market's mood.",
         f"<b>Buy & hold</b> (dotted line) means buying {s.ticker} once and never selling. It's the simple plan to beat.",
         "<b>Equal-weight (no regimes)</b> uses all three strategies all the time, ignoring the mood. If the blue "
         "line beats it, reading the market's mood is actually helping.",
         "The light background colors show the market's mood at each point."],
        f"This system grew {pm['CAGR']:.1%} per year, and its worst drop was {pm['Max drawdown']:.0%}. "
        f"Buy & hold grew {bm['CAGR']:.1%} per year, and its worst drop was {bm['Max drawdown']:.0%}.")

    st.markdown("### Drawdowns")
    st.plotly_chart(charts.drawdowns(res.returns, show or default_show), width="stretch")
    explain("What am I looking at?",
            "How far each plan had fallen from its best point so far. 0% means it was at a new high.",
            ["Deep dips are losing stretches. Smaller dips are better.",
             "A plan that earns a bit less but has much smaller dips can be better. It's easier to stick with "
             "when you don't watch your money drop 50%."],
            f"Worst drop: {pm['Max drawdown']:.0%} for this system vs {bm['Max drawdown']:.0%} for buy & hold.")

    st.markdown("### Performance table")
    st.dataframe(format_table(res.metrics), width="stretch")
    explain("How to read the table",
            "A report card for each plan over the whole test.",
            ["<b>Total return</b>: how much $10,000 grew in total. 100% means it doubled.",
             "<b>CAGR</b>: the average growth per year.",
             "<b>Volatility</b>: how bumpy the ride was. Lower means smoother.",
             "<b>Sharpe</b>: earnings compared to bumpiness. Higher is better; above 1 is good.",
             "<b>Sortino</b>: like Sharpe, but it only counts the drops, not the jumps up.",
             "<b>Max drawdown</b>: the biggest drop from a high point.",
             "<b>Calmar</b>: yearly growth divided by the biggest drop. Higher is better.",
             "<b>Win rate</b>: how many trading days made money.",
             "<b>Time in market</b>: how often money was actually invested instead of sitting in cash."])

    st.markdown("### Which strategy works in which regime?")
    st.plotly_chart(charts.regime_heatmap(regime_performance(res)), width="stretch")
    explain("What am I looking at?",
            "How much each strategy earned per year, counting only the days the market was in each mood. "
            "It checks whether each strategy really works best in the mood it was built for.",
            ["<b>Green</b> means it made money in that mood. <b>Red</b> means it lost money.",
             "This table is why the default changed: on SPY, mean reversion only made money in Bear markets, so that's where it runs now.",
             "If it doesn't look like that for this asset, switch to <b>Adaptive</b> on the left. It learns from "
             "the past which strategy works best in each mood."])

    st.markdown("### Trade log")
    tl = res.trades.head(200).copy()
    if not tl.empty:
        tl["Date"] = pd.to_datetime(tl["Date"]).dt.date
        st.dataframe(tl.style.format({"Price": "{:,.2f}", "Size": "{:+.0%}"}), hide_index=True,
                     width="stretch", height=300)
    st.caption("Every time a strategy bought, sold or switched sides, newest first. Size = share of the account.")

# ----------------------------------------------------------------------------- 5. strategies

with tabs[4]:
    st.markdown("## The three strategies")
    pick = st.radio("Strategy", STRATS, horizontal=True)
    info = STRATEGY_INFO[pick]
    st.markdown(f"**Built for:** {pill(info['regime'])} &nbsp; **Idea:** {info['idea']}", unsafe_allow_html=True)
    window = st.select_slider("Show the last", ["6 months", "1 year", "2 years", "5 years", "All"], "1 year")
    n = {"6 months": 126, "1 year": 252, "2 years": 504, "5 years": 1260, "All": None}[window]
    if n and s.asset_class == "Crypto":
        n = int(n * 365 / 252)
    sig = res.signals[pick]
    sig_w = sig.tail(n) if n else sig
    close_w = res.prices[s.ticker].reindex(sig_w.index)
    solo = res.metrics.loc[f"{pick} only"]

    if pick == "Momentum":
        st.plotly_chart(charts.momentum_chart(close_w, sig_w, s.mom_fast, s.mom_slow, s.ticker), width="stretch")
        how = [f"<b>Blue line</b>: the average price over the last {s.mom_fast} days. It reacts quickly.",
               f"<b>Yellow line</b>: the average price over the last {s.mom_slow} days. It moves slowly.",
               "When blue goes above yellow, prices are trending up, so it <b style='color:#4ADE80'>buys ▲</b>.",
               "When blue drops below yellow, the uptrend is over, so it <b style='color:#F87171'>sells ▼</b>."]
    elif pick == "Mean Reversion":
        st.plotly_chart(charts.mr_chart(close_w, sig_w, s.ticker), width="stretch")
        how = ["The shaded band is the price's normal range lately.",
               "When the price falls below the band, it's on sale, so it <b style='color:#4ADE80'>buys ▲</b>.",
               "When the price jumps above the band, it's overpriced, so it <b style='color:#F87171'>sells ▼</b>.",
               "It closes the trade once the price comes back to the middle line."]
    else:
        st.plotly_chart(charts.pairs_chart(sig_w, s.pairs_entry_z, s.pairs_exit_z), width="stretch")
        how = [f"{s.ticker} and {s.pair_ticker} usually move together. The purple line shows how far apart they've "
               "drifted compared to normal.",
               f"Above the top dashed line: {s.ticker} got too expensive compared to {s.pair_ticker}. "
               f"Bet on {s.pair_ticker} and against {s.ticker}.",
               "Below the bottom dashed line: the opposite.",
               "It closes the trade once the two come back together (between the dotted lines)."]
    explain("What am I looking at?", info["why"], how + [f"<b>Main risk:</b> {info['risk']}"],
            next(v["Signal"] for v in rec["views"] if v["Strategy"] == pick)
            + f" Used on its own over the whole period, it grew {solo['CAGR']:.1%} per year (Sharpe {solo['Sharpe']:.2f}).")

# ----------------------------------------------------------------------------- 6. paper trading

with tabs[5]:
    st.markdown("## Paper trading")
    st.markdown("A pretend $10,000 account that follows the system's advice, valued with **live prices**. "
                "Press **Record today's trade** and it buys or sells to match today's plan at the current price. "
                "Do it once a day, or turn on auto-record, to see how the system does on days it has never seen.")
    acct_name = f"{s.ticker}_{s.pair_ticker}_{s.allocation_mode}".replace("-", "")
    demo = "demo" in res.data_source

    @st.fragment(run_every="30s")
    def paper_panel():
        acct = PaperAccount.load(acct_name)
        acct.cost_bps = s.cost_bps
        qs = live_quotes(res)
        prices_now = {t: (qs[t]["price"] if qs[t]["price"] is not None else float(res.prices[t].iloc[-1]))
                      for t in res.prices.columns}
        is_live = qs[s.ticker]["source"] == "live"
        today = datetime.now(live.NY).date().isoformat()

        def record():
            made = acct.rebalance(rec["positions"], prices_now, today)
            where = "live prices" if is_live else "the last closing price"
            st.session_state.paper_msg = (f"Recorded {len(made)} trade(s) at {where}." if made
                                          else "Already matching today's plan. No trades needed.")

        # Auto-record once per day when the app is open
        if acct.auto_record and not demo and acct.last_recorded != today:
            record()

        eq = acct.equity(prices_now)
        pnl = eq / acct.starting_cash - 1
        c1, c2, c3 = st.columns(3)
        with c1:
            card("Account value", f"${eq:,.2f}",
                 f"Live · {datetime.now().strftime('%I:%M:%S %p')}" if is_live else "Using last closing prices")
        with c2:
            card("Return since start", f"{pnl:+.2%}", f"Started with ${acct.starting_cash:,.0f}",
                 "#4ADE80" if pnl >= 0 else "#F87171")
        with c3:
            if acct.shares:
                lines = [f"{q:,.4f} {t}" if q > 0 else f"Short {abs(q):,.4f} {t}" for t, q in acct.shares.items()]
                held = ", ".join(lines)
            else:
                held = "All cash"
            card("Holdings", held if len(held) < 34 else f"{len(acct.shares)} positions", f"Cash ${acct.cash:,.2f}")

        st.write("")
        b1, b2, b3 = st.columns([1.1, 0.9, 2])
        if b1.button("Record today's trade", type="primary", disabled=demo,
                     help="Buys or sells so the account matches today's plan, at the current price."):
            record()
        if b2.button("Reset account", help="Start over with a fresh $10,000."):
            acct.reset()
            st.session_state.paper_msg = "Account reset to $10,000."
        auto = b3.toggle("Auto-record once a day when the app is open", value=acct.auto_record,
                         key=f"auto_{acct_name}")
        if auto != acct.auto_record:
            acct.auto_record = auto
            acct.save()
        if demo:
            st.info("Paper trading needs real prices. Connect to the internet and click Refresh market data.")
        if st.session_state.get("paper_msg"):
            st.success(st.session_state.pop("paper_msg"))

        if acct.trades:
            curve = acct.equity_curve(res.prices, prices_now)
            ordered = sorted(acct.trades, key=lambda t: (t["date"], t["recorded_at"]))
            first = ordered[0]
            start_px = next((t["price"] for t in ordered if t["ticker"] == s.ticker), None)
            bench_curve = None
            if start_px:
                px = res.prices[s.ticker].reindex(curve.index).ffill()
                if len(curve) and curve.index[-1] not in res.prices.index:
                    px.iloc[-1] = prices_now[s.ticker]
                bench_curve = acct.starting_cash * px / start_px
            if len(curve):
                st.plotly_chart(charts.paper_equity(curve, bench_curve, s.ticker), width="stretch",
                                key="paper_chart")
                bench_now = bench_curve.iloc[-1] if bench_curve is not None and len(bench_curve) else None
                vs = (f" Buying and holding {s.ticker} over the same time would be worth ${bench_now:,.2f}."
                      if bench_now is not None else "")
                days = len(set(e["date"] for e in acct.equity_log))
                explain("What am I looking at?",
                        "The blue line is your paper account's value over time. The dotted line is what you'd have "
                        f"if you'd simply bought {s.ticker} on day one and never traded.",
                        ["Each dot is a day. The last dot is right now, valued at live prices, and it moves "
                         "every 30 seconds while the market is open.",
                         "A few days of results don't mean much. Weeks and months of recording tell you whether "
                         "the system really works."],
                        f"Your account is worth ${eq:,.2f} ({pnl:+.2%}) after {days} recorded day(s), "
                        f"starting {first['date']}.{vs}")
            tl = pd.DataFrame(acct.trades[::-1])
            tl = tl.rename(columns={"date": "Date", "ticker": "Asset", "side": "Action", "shares": "Shares",
                                    "price": "Price", "fee": "Fee", "recorded_at": "Recorded at"})
            st.markdown("**Trade history**")
            st.dataframe(tl.style.format({"Shares": "{:,.4f}", "Price": "${:,.2f}", "Fee": "${:,.2f}"}),
                         hide_index=True, width="stretch")
        else:
            st.markdown("**No trades yet.** Press **Record today's trade** to make the first one.")

        target = rec["positions"]
        rows = []
        for t in res.prices.columns:
            have = acct.shares.get(t, 0.0) * prices_now[t] / eq if eq else 0.0
            rows.append({"Asset": t, "You hold now": have, "Today's plan": target.get(t, 0.0)})
        rows.append({"Asset": "Cash", "You hold now": acct.cash / eq if eq else 1.0, "Today's plan": target["Cash"]})
        st.markdown("**Your account vs today's plan**")
        st.dataframe(pd.DataFrame(rows).style.format({"You hold now": "{:+.0%}", "Today's plan": "{:+.0%}"}),
                     hide_index=True, width="stretch")

    paper_panel()

    explain("How paper trading works",
            "Fake money, real prices. The backtest tests the past; this tests the future, one day at a time.",
            ["The plan comes from the <b>Recommendation</b> tab, for example 60% in the asset and 40% in cash.",
             "Trades happen at the live price when the market is open, or the last closing price when it's closed.",
             f"Every trade pays a small fee ({s.cost_bps:.0f} bps, or {s.cost_bps / 100:.2f}%) to keep it realistic.",
             "<b>Auto-record</b> makes the trade for you the first time you open the app each day.",
             "Your account is saved, so it's still there the next time you open the app."])

# ----------------------------------------------------------------------------- 7. methodology

with tabs[6]:
    st.markdown("## How it works")
    st.markdown(f"""
**1. Features.** Each day the model looks at three numbers for {s.ticker}: today's return, the volatility of
the last 10 days, and the total return of the last 10 days.

**2. Regime detection.** A 3-state Gaussian **Hidden Markov Model** learns three typical combinations of those
features and how often the market switches between them. States are named by a trend-minus-volatility score:
calm uptrends become **Bull**, volatile selloffs **Bear**, everything else **Base**.

**3. Walk-forward training.** The model is retrained every {s.refit_every} trading days on the previous
{s.train_window} days only, then used to label the *next* {s.refit_every} days it has never seen.

**4. Strategy routing.** Each regime gets a capital mix ({s.allocation_mode.lower()} allocation). With blending on,
the mix is weighted by the regime probabilities.

**5. Position sizing.** Each strategy is scaled to target {s.target_vol:.0%} yearly volatility, with total
exposure capped at {s.max_leverage:.0%} (no leverage).

**6. Costs.** Every change in position pays {s.cost_bps:.0f} bps.
""")
    st.markdown("### Safeguards against look-ahead bias")
    st.markdown("""
- The HMM labels each day with the **forward filter**, which only uses data up to that day. The common
  `model.predict()` shortcut uses the forward-backward algorithm, which peeks at future data. It isn't used here.
- Features are standardized with statistics from the **training window only**.
- A signal computed at Monday's close is only applied to **Tuesday's** return.
- Volatility used for position sizing only uses past returns.
- Adaptive allocation only learns from regimes that have **already happened**.
- Automated tests in `tests/` check that changing future prices never changes past signals or regimes.
""")
    st.markdown("### Known limitations")
    st.markdown("""
- Regimes are only recognized after they start, so the model is always a little late at turning points.
- Backtests assume trades fill at the closing price; real fills can be worse.
- Shorting can carry borrow fees not modeled here, and crypto shorting depends on the exchange.
- The default regime-to-strategy mix was picked after studying SPY/QQQ history, so part of its backtest is
  in-sample. **Adaptive** mode learns the mix only from the past, so it's the fully out-of-sample version.
- A good backtest doesn't guarantee future results. Paper trading is the honest test.
""")
