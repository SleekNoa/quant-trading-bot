"""
ui/app.py — Streamlit Dashboard for QuantBot
==============================================
Run:
    streamlit run ui/app.py
    streamlit run ui/app.py --server.port 8501 --server.headless true

Color Theme: Green/Gold (#00FF7F / #FFD700) on Dark Teal Navy (#0A192F / #172A45)

Pages:
    1. Dashboard    – Overview, account status, live signals
    2. Strategies   – Individual strategy performance & signals
    3. Risk         – VaR/CVaR, drawdown, circuit breakers
    4. Research Lab – Multi-symbol strategy experiments and saved reports
    5. Backtesting  – Walk-forward and Monte Carlo diagnostics
    6. Admin        – Edit configuration constants (with warnings)
"""

import os
import sys
import time
import inspect
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Paths ─────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

# ── Theme Colors (Green / Gold on Dark Teal Navy) ─────────────────────
GREEN   = "#00FF7F"   # Neon green (success)
GOLD    = "#FFD700"   # Gold accent
DARK_NAVY = "#0A192F"  # Darkest teal navy
TEAL    = "#172A45"   # Teal navy (cards)
DARK_TEAL = "#0F2640"  # Slightly lighter teal

# Configure Streamlit for our palette
st.set_page_config(
    page_title="QuantBot — Trading Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS for the Green/Gold on Dark Teal Navy theme
st.markdown(
    f"""
    <style>
        /* Main background */
        .main {{
            background-color: {DARK_NAVY};
        }}
        .stApp {{
            background-color: {DARK_NAVY};
        }}
        /* Sidebar */
        [data-testid="stSidebar"] {{
            background-color: {TEAL};
        }}
        /* Cards / Expander */
        [data-testid="stExpander"] {{
            background-color: {TEAL};
            border: 1px solid {DARK_TEAL};
        }}
        /* Dataframes */
        .stDataFrame {{
            background-color: {DARK_TEAL};
        }}
        /* Headers */
        h1, h2, h3 {{
            color: {GREEN};
        }}
        /* Metric cards (kpi boxes) */
        [data-testid="stMetric"] {{
            background-color: {TEAL};
            border: 1px solid {GREEN};
            border-radius: 8px;
            padding: 8px 12px;
        }}
        [data-testid="stMetric"] .css-1dj2j9e {{
            color: {GREEN};
        }}
        [data-testid="stMetric"] .css-qpbyn5 {{
            color: {GOLD};
        }}
        .css-1rs1bill {{
            color: {GOLD};
        }}
        .stMarkdown span {{
            color: #cad0d6;
        }}
        /* Buttons */
        .stButton>button {{
            background-color: {DARK_TEAL};
            color: {GREEN};
            border: 1px solid {GOLD};
        }}
        .stButton>button:hover {{
            background-color: {GREEN};
            color: {DARK_NAVY};
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Utility: refresh data ─────────────────────────────────────────────

@st.cache_data(ttl=120)
def cached_get_data(symbol="AAPL", _force_refresh=False):
    """Cached market data fetch (TTL 2 minutes)."""
    from data.market_data import get_historical_data
    return get_historical_data(symbol=symbol)


@st.cache_data(ttl=60)
def cached_get_account():
    """Cached Alpaca account snapshot."""
    from execution.broker import get_account
    return get_account()


@st.cache_data(ttl=60)
def cached_run_pipeline(symbol="AAPL"):
    """Get provider data and call the shared application analysis service."""
    from data.market_data import get_historical_data
    from application.market_analysis import analyze_market_frame
    from config.settings import ADX_THRESHOLD

    frame = get_historical_data(symbol=symbol)
    frame = frame[frame["close"].notna()]
    analysis = analyze_market_frame(
        frame,
        symbol,
        regime_threshold=ADX_THRESHOLD,
        reset_probability_model=True,
    )
    report = analysis.report
    strategy_signals = {
        name: entry["signal"]
        for name, entry in report["strategies"].items()
    }
    return {
        "symbol": analysis.symbol,
        "price": analysis.latest_price,
        "date": str(analysis.frame.index[-1].date()),
        "regime": analysis.regime,
        "decision": analysis.decision,
        "weighted_score": report["weighted_score"],
        "buy_votes": report["buy_votes"],
        "sell_votes": report["sell_votes"],
        "hold_votes": report["hold_votes"],
        "strategy_signals": strategy_signals,
        "report": report,
        "probs": analysis.probabilities,
        "var": analysis.historical_var,
        "cvar": analysis.cvar,
        "n_bars": len(analysis.frame),
        "df": analysis.frame,
        "data_source": analysis.frame.attrs.get("source", "unknown"),
        "simulated": bool(analysis.frame.attrs.get("simulated", False)),
    }


def _render_single_ticker_dashboard(symbol, account=None):
    """Render dashboard for a single ticker within a tab."""
    with st.spinner(f"Analyzing {symbol}..."):
        result = cached_run_pipeline(symbol=symbol)

    if result is None:
        st.error(f"Failed to load data for {symbol}. Check ticker symbol and API keys.")
        return
    if result.get("simulated"):
        st.warning("SIMULATED DATA — this result is for testing and cannot authorize execution.")
    else:
        st.caption(f"Market data source: {result.get('data_source', 'unknown')}")

    col1, col2, col3 = st.columns([1, 2, 2])
    with col1:
        st.metric(f"{symbol} Price", f"${result['price']:.2f}")
    with col2:
        decision = result["decision"]
        st.metric(
            "Engine Decision",
            decision,
            delta=f"Score: {result['weighted_score']:+.2f}" if decision != "HOLD" else "Neutral",
            delta_color="off" if decision == "HOLD" else "normal",
        )
    with col3:
        st.metric("Market Regime", result["regime"].upper())

    st.markdown(f"**Votes:**  BUY={result['buy_votes']}  |  SELL={result['sell_votes']}  |  HOLD={result['hold_votes']}")

    st.subheader("📈 Strategy Signals (Latest Bar)")
    signal_df = pd.DataFrame(
        list(result["strategy_signals"].items()),
        columns=["Strategy", "Signal"],
    )
    def _style_signal(val):
        color = "#00FF7F" if val == "BUY" else ("#FF4444" if val == "SELL" else "#888")
        return f"color: {color}; font-weight: bold"
    st.dataframe(signal_df.style.map(_style_signal, subset=["Signal"]), width='stretch', hide_index=True)

    st.subheader("🎯 Signal Quality Gate (Logistic Model)")
    probs = result["probs"]
    buy_pct = probs.get('buy_3d_pct', 0)
    sell_pct = probs.get('sell_3d_pct', 0)

    # Confidence indicator
    confidence = max(buy_pct, sell_pct)
    if confidence >= 80:
        confidence_label = "Very Strong"
        confidence_color = "#00FF7F"
    elif confidence >= 65:
        confidence_label = "Strong"
        confidence_color = "#FFD700"
    elif confidence >= 55:
        confidence_label = "Moderate"
        confidence_color = "#FFA500"
    else:
        confidence_label = "Weak"
        confidence_color = "#FF4444"

    col1, col2, col3 = st.columns(3)
    col1.metric("P(up) — next bar", f"{buy_pct:.1f}%")
    col2.metric("P(down) — next bar", f"{sell_pct:.1f}%")
    col3.markdown(f"**Confidence:** <span style='color:{confidence_color}'>{confidence_label}</span>", unsafe_allow_html=True)

    st.subheader("📉 Price & Indicators")
    df = result["df"]
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.5, 0.25, 0.25],
    )
    fig.add_trace(go.Scatter(
        x=df.index, y=df["close"],
        mode="lines", name="Close",
        line=dict(color=GREEN, width=1.5),
    ), row=1, col=1)
    if "bb_upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["bb_upper"],
            mode="lines", name="BB Upper",
            line=dict(color=GOLD, width=0.8, dash="dot"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index, y=df["bb_lower"],
            mode="lines", name="BB Lower",
            line=dict(color=GOLD, width=0.8, dash="dot"),
        ), row=1, col=1)
    if "rsi" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["rsi"],
            mode="lines", name="RSI",
            line=dict(color="#00B4D8", width=0.8),
        ), row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color=GOLD, row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color=GOLD, row=2, col=1)
    if "macd" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["macd"],
            mode="lines", name="MACD",
            line=dict(color=GREEN, width=0.8),
        ), row=3, col=1)
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=DARK_NAVY,
        plot_bgcolor=TEAL,
        font=dict(color="#cad0d6"),
        height=600,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1, xanchor="center", x=0.5),
    )
    st.plotly_chart(fig, width='stretch')


# ══════════════════════════════════════════════════════════════════════
# PAGE: Dashboard
# ══════════════════════════════════════════════════════════════════════

def page_dashboard():
    st.title("📊 QuantBot — Trading Dashboard")
    st.caption(f"Local time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # ── Account Summary ──
    account = cached_get_account()
    if account and account.get("equity"):
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Equity", f"${account['equity']:,.2f}")
        col2.metric("Cash", f"${account['cash']:,.2f}")
        col3.metric("Buying Power", f"${account['buying_power']:,.2f}")
        col4.metric("Portfolio Value", f"${account['portfolio_value']:,.2f}")
    else:
        st.info("Alpaca API keys not configured — showing simulated data only.")

    # ── Paper Trading Status ──
    from config.runtime import load_runtime_config
    from config.settings import SHORT_WINDOW, LONG_WINDOW
    runtime = load_runtime_config()
    
    st.markdown("---")
    st.subheader("💰 Paper Trading Status")
    col1, col2, col3 = st.columns(3)
    col1.metric("Execution Mode", "ENABLED" if runtime.execution_enabled else "DISABLED")
    col2.metric("Approved Strategies", ", ".join(runtime.approved_strategies) if runtime.approved_strategies else "None")
    col3.metric("Paper Trading", "Active" if runtime.paper_trading else "Inactive")
    
    # ── Strategy Weights Display ──
    st.markdown("---")
    st.subheader("⚖️ Strategy Weights & SMA Parameters")
    
    weights_data = [
        {"Strategy": "MACD", "Base Weight": 1.0, "Trending Mult": 1.5, "Ranging Mult": 0.7},
        {"Strategy": "RSI", "Base Weight": 1.0, "Trending Mult": 0.7, "Ranging Mult": 1.5},
        {"Strategy": "Bollinger", "Base Weight": 1.0, "Trending Mult": 0.7, "Ranging Mult": 1.5},
        {"Strategy": "Stochastic", "Base Weight": 1.0, "Trending Mult": 0.8, "Ranging Mult": 1.3},
        {"Strategy": "SMA", "Base Weight": 0.8, "Trending Mult": 1.3, "Ranging Mult": 0.6},
        {"Strategy": "OBV", "Base Weight": 0.8, "Trending Mult": 1.3, "Ranging Mult": 0.6},
        {"Strategy": "DirectionalChange", "Base Weight": 1.0, "Trending Mult": 2.0, "Ranging Mult": 0.8},
    ]
    weights_df = pd.DataFrame(weights_data)
    st.dataframe(weights_df, width='stretch', hide_index=True)
    
    st.markdown(f"**SMA Parameters:** Short={SHORT_WINDOW}, Long={LONG_WINDOW} (20/50 crossover)")
    st.markdown(f"**Decision Thresholds:** BUY ≥ 1.5, SELL ≤ -1.5")

    # ── Multi-Ticker Manager ──
    st.markdown("---")
    st.subheader("📈 Ticker Watchlist")
    
    # Initialize session state for tickers (global across all pages)
    if 'watchlist' not in st.session_state:
        st.session_state.watchlist = ["NVDA"]
    
    # Add ticker form
    col1, col2 = st.columns([3, 1])
    with col1:
        new_ticker = st.text_input("Add Ticker", value="", placeholder="e.g., AAPL, MSFT, NVDA", key="new_ticker_input")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("➕ Add", key="add_ticker_btn"):
            if new_ticker.strip():
                # Split by comma and process each ticker individually
                tickers = [t.strip().upper() for t in new_ticker.split(",") if t.strip()]
                for ticker in tickers:
                    if ticker not in st.session_state.watchlist:
                        st.session_state.watchlist.append(ticker)
                # No limit - allow all tickers
                # st.session_state.watchlist = st.session_state.watchlist[-5:]  # Max 5 tickers
                # Clear cache for new tickers
                st.rerun()
    
    # Display current watchlist with remove buttons
    if st.session_state.watchlist:
        st.markdown("<small style='color:#888'>Click ❌ to remove | First ticker is default for all pages</small>", unsafe_allow_html=True)
        cols = st.columns(len(st.session_state.watchlist))
        for i, t in enumerate(st.session_state.watchlist):
            with cols[i]:
                if st.button(f"❌ {t}", key=f"remove_{t}_{i}"):
                    st.session_state.watchlist = [x for j, x in enumerate(st.session_state.watchlist) if j != i]
                    st.rerun()
    
    # Refresh button
    if st.button("🔄 Refresh All Data"):
        cached_get_data.clear()
        cached_run_pipeline.clear()
        cached_get_account.clear()
        st.rerun()

    # ── Multi-Ticker Comparison Table ──
    st.markdown("---")
    summary_rows = []
    valid_tickers = []
    for symbol in st.session_state.watchlist:
        with st.spinner(f"Loading {symbol}..."):
            try:
                result = cached_run_pipeline(symbol=symbol)
                if result:
                    valid_tickers.append(symbol)
                    # Add confidence level based on probability
                    buy_prob = result['probs'].get('buy_3d_pct', 50)
                    sell_prob = result['probs'].get('sell_3d_pct', 50)
                    confidence = max(buy_prob, sell_prob)
                    if confidence >= 80:
                        confidence_label = "Very Strong"
                    elif confidence >= 65:
                        confidence_label = "Strong"
                    elif confidence >= 55:
                        confidence_label = "Moderate"
                    else:
                        confidence_label = "Weak"

                    summary_rows.append({
                        "Ticker": symbol,
                        "Price": f"${result['price']:.2f}",
                        "Decision": result["decision"],
                        "Score": f"{result['weighted_score']:+.2f}",
                        "Regime": result["regime"].upper(),
                        "P(up, next bar)": f"{result['probs'].get('buy_3d_pct', 0):.1f}%",
                        "Confidence": confidence_label,
                        "VaR": f"{result['var']*100:.2f}%",
                    })
            except Exception as e:
                st.warning(f"Could not load data for {symbol}")
    # Update watchlist to only valid tickers
    st.session_state.watchlist = valid_tickers
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        # Sort by weighted score (best opportunities first)
        summary_df['_sort_score'] = summary_df['Score'].str.replace('%', '').astype(float)
        summary_df = summary_df.sort_values('_sort_score', ascending=False).drop('_sort_score', axis=1)
        st.subheader("📊 Watchlist Summary (Sorted by Score)")
        st.dataframe(summary_df, width='stretch', hide_index=True)

    # ── Detailed Analysis Selector ──
    if st.session_state.watchlist:
        st.markdown("---")
        selected_ticker = st.selectbox("🔍 Select ticker for detailed analysis:", st.session_state.watchlist)
        _render_single_ticker_dashboard(selected_ticker, account)

    # ── Paper Trading Tracker ──
    st.markdown("---")
    st.subheader("📝 Paper Trading Tracker")
    
    if account and account.get("equity"):
        st.info("Paper trading is active. Decisions with BUY signals above the threshold are candidates for tracking.")
        # Show any positions from Alpaca
        try:
            from execution.broker import get_position
            positions_info = []
            for sym in st.session_state.watchlist[:5]:  # Check first 5 tickers
                try:
                    pos = get_position(sym)
                    if pos and pos.get("qty", 0) > 0:
                        positions_info.append({
                            "Ticker": sym,
                            "Qty": pos.get("qty", 0),
                            "Entry Price": f"${pos.get('avg_entry_price', 0):.2f}",
                            "Market Value": f"${pos.get('market_value', 0):,.2f}",
                            "Unrealized P&L": f"${pos.get('unrealized_pl', 0):+,.2f}",
                        })
                except Exception:
                    pass
            if positions_info:
                st.markdown("**Current Positions:**")
                st.dataframe(pd.DataFrame(positions_info), width='stretch', hide_index=True)
            else:
                st.markdown("*No open positions detected.*")
        except Exception as e:
            st.caption(f"Position check unavailable: {e}")
    else:
        st.markdown("Configure Alpaca API keys to enable paper trading tracking.")


# ══════════════════════════════════════════════════════════════════════
# PAGE: Strategies
# ══════════════════════════════════════════════════════════════════════

def page_strategies():
    st.title("🧩 Strategy Performance")
    
    # Use ticker from watchlist (shared across all pages)
    if 'watchlist' not in st.session_state:
        st.session_state.watchlist = ["NVDA"]
    
    # Determine default index based on current selection
    current_idx = 0
    if st.session_state.watchlist:
        symbol = st.selectbox("Symbol", options=st.session_state.watchlist, 
                              index=current_idx, key="strat_sym_select")
    else:
        symbol = "NVDA"

    from config.settings import INITIAL_CAPITAL
    from backtesting.backtester import backtest_all_strategies

    with st.spinner("Running backtests..."):
        df = cached_get_data(symbol=symbol)
        if df is None:
            st.warning("No data available. Check API keys.")
            return
        from features.indicators import prepare_indicators
        df = prepare_indicators(df)

        results = backtest_all_strategies(df, log_info=False, log_trades=False)

    if not results:
        st.warning("No strategies evaluated yet.")
        return

    # --- Performance table ---
    rows = []
    for name, m in results.items():
        if m is None:
            continue
        ret = m.get("return_pct", 0)
        alpha = m.get("alpha", 0)
        sharpe = m.get("sharpe", 0)
        dd = m.get("max_drawdown", 0)
        wr = m.get("win_rate", 0)
        n_trades = m.get("n_trades", 0)
        avg = m.get("avg_trade_pct", 0)
        rows.append({
            "Strategy": name,
            "Return %": f"{ret:+.1f}%",
            "Alpha %": f"{alpha:+.1f}%",
            "Sharpe": f"{sharpe:.2f}",
            "Max DD %": f"{dd:.1f}%",
            "Win Rate %": f"{wr:.1f}%",
            "Trades": n_trades,
            "Avg Trade %": f"{avg:.2f}%",
        })
    perf_df = pd.DataFrame(rows)
    st.dataframe(perf_df, width='stretch', hide_index=True)

    # --- Sharpe comparison bar chart ---
    import plotly.express as px
    chart_data = perf_df.copy()
    chart_data["Sharpe_num"] = chart_data["Sharpe"].str.extract(r"([\d.-]+)").astype(float)
    fig = px.bar(
        chart_data, x="Strategy", y="Sharpe_num",
        color="Sharpe_num", color_continuous_scale=["#8B0000", "#00FF7F"],
        title="Strategy Sharpe Ratio Comparison",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=DARK_NAVY,
        plot_bgcolor=TEAL,
        font=dict(color="#cad0d6"),
        height=400,
    )
    st.plotly_chart(fig, width='stretch')


# ══════════════════════════════════════════════════════════════════════
# PAGE: Risk
# ══════════════════════════════════════════════════════════════════════

def page_risk():
    st.title("🛡️ Risk Dashboard")
    
    # Use ticker from watchlist (shared across all pages)
    if 'watchlist' not in st.session_state:
        st.session_state.watchlist = ["NVDA"]
    
    if st.session_state.watchlist:
        symbol = st.selectbox("Symbol", options=st.session_state.watchlist,
                              index=0, key="risk_sym_select")
    else:
        symbol = "NVDA"

    with st.spinner("Computing risk metrics..."):
        result = cached_run_pipeline(symbol=symbol)
        if result is None:
            st.warning("No data available.")
            return

        df = result["df"]
        account = cached_get_account()

        from risk.risk_manager import compute_historical_var, compute_cvar

        var = result["var"]
        cvar = result["cvar"]

        from config.settings import (
            MAX_PORTFOLIO_DRAWDOWN_PCT, DAILY_LOSS_LIMIT_PCT,
            MAX_RISK_PER_TRADE_PCT, MAX_POSITION_PCT,
        )

        # Circuit breaker status
        equity = account["equity"] if account else 100000
        daily_pnl = equity - account.get("last_equity", equity) if account else 0.0
        if account:
            try:
                from risk.equity_state import update_equity_state
                persisted = update_equity_state(account["account_id"], equity)
                peak = persisted["peak_equity"]
            except Exception as exc:
                st.error(f"Persistent drawdown state unavailable: {exc}")
                peak = equity
        else:
            peak = equity
        drawdown = (equity - peak) / peak * 100 if peak > 0 else 0
        cb_breached = drawdown <= -MAX_PORTFOLIO_DRAWDOWN_PCT * 100

    col1, col2 = st.columns(2)
    with col1:
        st.metric("1-day VaR (95%)", f"{var*100:.2f}%", 
                   delta=f"${equity*var:,.0f} at risk")
    with col2:
        st.metric("CVaR (Tail)", f"{cvar*100:.2f}%",
                   delta=f"${equity*cvar:,.0f} expected tail loss")

    st.markdown("---")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Max Drawdown Limit", f"{MAX_PORTFOLIO_DRAWDOWN_PCT*100:.0f}%")
    col2.metric("Daily Loss Limit", f"{DAILY_LOSS_LIMIT_PCT*100:.0f}%")
    col3.metric("Max Risk/Trade", f"{MAX_RISK_PER_TRADE_PCT*100:.0f}%")
    col4.metric("Max Position %", f"{MAX_POSITION_PCT*100:.0f}%")
    st.metric("Daily P&L", f"${daily_pnl:,.2f}", delta=f"vs. prior session equity")

    # Drawdown gauge
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=abs(drawdown),
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": "Current Drawdown"},
        gauge={
            "axis": {"range": [0, MAX_PORTFOLIO_DRAWDOWN_PCT*100 + 5]},
            "bar": {"color": GOLD if drawdown > -10 else GREEN},
            "bgcolor": TEAL,
            "borderwidth": 2,
            "bordercolor": GREEN,
            "steps": [
                {"range": [0, MAX_PORTFOLIO_DRAWDOWN_PCT*100], "color": DARK_TEAL},
                {"range": [MAX_PORTFOLIO_DRAWDOWN_PCT*100, MAX_PORTFOLIO_DRAWDOWN_PCT*100 + 5], "color": "#8B0000"},
            ],
            "threshold": {
                "line": {"color": "#FF4444", "width": 2},
                "thickness": 0.75,
                "value": MAX_PORTFOLIO_DRAWDOWN_PCT*100,
            },
        },
        number={"suffix": "%"},
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=DARK_NAVY,
        height=250,
    )
    st.plotly_chart(fig, width='stretch')

    if cb_breached:
        st.error("🚨 CIRCUIT BREAKER TRIPPED — Portfolio drawdown exceeds limit!")
    else:
        st.success("✅ Portfolio drawdown within limits.")


# ══════════════════════════════════════════════════════════════════════
# PAGE: Backtesting
# ══════════════════════════════════════════════════════════════════════

def page_backtesting():
    st.title("🔬 Backtesting & Validation")
    
    # Use ticker from watchlist (shared across all pages)
    if 'watchlist' not in st.session_state:
        st.session_state.watchlist = ["NVDA"]
    
    if st.session_state.watchlist:
        symbol = st.selectbox("Symbol", options=st.session_state.watchlist,
                              index=0, key="bt_sym_select")
    else:
        symbol = "NVDA"

    # Load config for display
    from config.settings import (
        USE_WALK_FORWARD, WF_TRAIN_BARS, WF_TEST_BARS, WF_STEP_BARS,
        USE_BACKTEST_MC, MC_SIMULATIONS, MC_DD_SIMULATIONS, MC_SEED,
        MC_HORIZON_DAYS, MC_ACCEPTABLE_VAR_PCT,
    )

    st.subheader("⚙️ Validation Settings (read from config/settings.py)")
    col1, col2, col3 = st.columns(3)
    col1.metric("Walk-Forward", "ON" if USE_WALK_FORWARD else "OFF")
    col2.metric("Train/Test", f"{WF_TRAIN_BARS}/{WF_TEST_BARS} bars")
    col3.metric("MC Simulations", f"{MC_SIMULATIONS:,}")

    # Run walk-forward
    if USE_WALK_FORWARD:
        with st.spinner("Running Walk-Forward analysis..."):
            try:
                from backtesting.walk_forward import walk_forward_test, print_walk_forward_report
                from strategies.strategy_engine import generate_causal_signals
                from features.indicators import prepare_indicators
                from strategies.strategy_engine import generate_causal_signals
                from config.settings import ADX_THRESHOLD

                df = cached_get_data(symbol=symbol)
                if df is None:
                    st.warning("No data.")
                    return
                df = df[df["close"].notna()]
                df = prepare_indicators(df)

                def engine_strategy_func(df_slice):
                    return generate_causal_signals(df_slice, ADX_THRESHOLD)

                results, summary = walk_forward_test(
                    df, engine_strategy_func,
                    train_bars=WF_TRAIN_BARS, test_bars=WF_TEST_BARS,
                    step_bars=WF_STEP_BARS or WF_TEST_BARS,
                )
                # Display summary
                st.subheader("📋 Walk-Forward Summary")
                st.json(summary, expanded=False)

                # Plot fold returns
                fold_returns = []
                for r in results:
                    if r and "return_pct" in r:
                        fold_returns.append(r["return_pct"])
                if fold_returns:
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=list(range(1, len(fold_returns)+1)),
                        y=fold_returns,
                        marker_color=GREEN,
                        name="Fold Return %",
                    ))
                    fig.add_hline(y=0, line_color=GOLD)
                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor=DARK_NAVY,
                        plot_bgcolor=TEAL,
                        font=dict(color="#cad0d6"),
                        title="Walk-Forward Fold Returns",
                        xaxis_title="Fold",
                        yaxis_title="Return %",
                        height=400,
                    )
                    st.plotly_chart(fig, width='stretch')
            except Exception as e:
                st.error(f"Walk-forward failed: {e}")

    # Monte Carlo
    if USE_BACKTEST_MC:
        st.subheader("🎲 Monte Carlo Robustness")
        try:
            from backtesting.monte_carlo import (
                monte_carlo_test, monte_carlo_max_drawdown,
                extract_trade_returns, print_monte_carlo_report,
            )
            from backtesting.backtester import backtest_engine
            from features.indicators import prepare_indicators
            from config.settings import INITIAL_CAPITAL

            df = cached_get_data(symbol=symbol)
            if df is not None:
                df = df[df["close"].notna()]
                df = prepare_indicators(df)

                bt_result = backtest_engine(df, symbol=symbol, log_info=False, log_trades=False)
                returns = bt_result.get("trade_returns", [])
                if len(returns) < 3:
                    st.info(f"Skipped MC — only {len(returns)} trades in backtest (need 3+).")
                else:
                    mc = monte_carlo_test(returns, simulations=MC_SIMULATIONS,
                                          initial_capital=float(INITIAL_CAPITAL), seed=MC_SEED)
                    st.json(mc, expanded=False)

                    fig = go.Figure()
                    final_vals = mc.get("all_final_values", [])
                    if final_vals:
                        fig.add_trace(go.Histogram(
                            x=final_vals,
                            marker_color=GREEN,
                            nbinsx=50,
                            name="Final Portfolios",
                        ))
                        fig.update_layout(
                            template="plotly_dark",
                            paper_bgcolor=DARK_NAVY,
                            plot_bgcolor=TEAL,
                            font=dict(color="#cad0d6"),
                            title=f"Monte Carlo Distribution ({len(final_vals):,} paths)",
                            height=350,
                        )
                        st.plotly_chart(fig, width='stretch')
        except Exception as e:
            st.error(f"Monte Carlo failed: {e}")


def page_research_lab():
    st.title("🧪 Strategy Research Lab")
    st.caption("Run reproducible walk-forward experiments across a selected US equity and ETF universe.")
    st.warning("Research results are exploratory and never authorize or submit broker orders.")

    from strategies import STRATEGY_FACTORY
    defaults = st.session_state.get("watchlist") or ["SPY", "QQQ", "AAPL", "MSFT"]
    symbols_text = st.text_input(
        "Symbols (comma separated)", value=", ".join(defaults), key="research_symbols"
    )
    strategies = st.multiselect(
        "Candidate strategies", options=sorted(STRATEGY_FACTORY),
        default=sorted(STRATEGY_FACTORY), key="research_strategies",
    )
    col1, col2, col3 = st.columns(3)
    train_bars = col1.number_input("Training history (bars)", min_value=50, value=252, step=25)
    test_bars = col2.number_input("Test window (bars)", min_value=10, value=63, step=5)
    step_bars = col3.number_input("Fold step (bars)", min_value=1, value=63, step=5)

    if st.button("Run research experiment", type="primary", disabled=not strategies):
        symbols = list(dict.fromkeys(
            value.strip().upper() for value in symbols_text.split(",") if value.strip()
        ))
        if not symbols:
            st.error("Enter at least one symbol.")
            return
        try:
            from config.settings import MULTI_TICKER_DELAY_SEC
            from data.multi_ticker import fetch_all_tickers
            from research.lab import run_universe_research

            with st.spinner(f"Fetching data and evaluating {len(symbols)} symbols…"):
                frames = fetch_all_tickers(
                    symbols,
                    delay_sec=MULTI_TICKER_DELAY_SEC,
                    min_bars=int(train_bars + test_bars),
                )
                result = run_universe_research(
                    frames,
                    strategy_names=strategies,
                    train_bars=int(train_bars),
                    test_bars=int(test_bars),
                    step_bars=int(step_bars),
                    output_dir=os.path.join(ROOT, "research", "runs"),
                )
            st.session_state["research_result"] = result
        except Exception as exc:
            st.error(f"Research run failed: {exc}")

    result = st.session_state.get("research_result")
    if result:
        st.subheader("Cross-symbol summary")
        st.dataframe(pd.DataFrame(result["aggregate"]), use_container_width=True)
        st.caption(
            f"Experiment {result['experiment_id']} · {result['status']} · "
            f"Report: {result['artifact_path']}"
        )
        if result["skipped_symbols"]:
            with st.expander("Skipped symbols"):
                st.dataframe(pd.DataFrame(result["skipped_symbols"]), use_container_width=True)
        with st.expander("Per-symbol fold results"):
            rows = []
            for symbol_result in result["symbol_results"]:
                for fold in symbol_result.get("folds", []):
                    rows.append({
                        "symbol": symbol_result["symbol"],
                        "strategy": symbol_result["strategy"],
                        **fold,
                    })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════
# PAGE: Admin (Config Editor)
# ══════════════════════════════════════════════════════════════════════

def page_admin():
    """Show validated runtime safety settings without editing source or secrets."""
    st.title("Configuration and Safety")
    from config.runtime import load_runtime_config
    from config import settings as settings_mod

    try:
        runtime = load_runtime_config()
    except ValueError as exc:
        st.error(f"Runtime configuration is invalid: {exc}")
        st.stop()

    st.info("Configuration is read-only here. Set environment variables outside the UI and restart the app.")
    status_col, mode_col = st.columns(2)
    status_col.metric("Paper execution", "Enabled" if runtime.execution_enabled else "Disabled")
    mode_col.metric("Broker mode", "Paper only")
    st.write({
        "approved_strategies": list(runtime.approved_strategies),
        "simulated_data_requested": bool(settings_mod.USE_SIMULATED_DATA),
        "stop_loss_enabled": bool(settings_mod.USE_STOP_LOSS),
        "take_profit_enabled": bool(settings_mod.USE_TAKE_PROFIT),
        "max_position_fraction": float(settings_mod.MAX_POSITION_PCT),
        "max_portfolio_drawdown_fraction": float(settings_mod.MAX_PORTFOLIO_DRAWDOWN_PCT),
        "daily_loss_limit_fraction": float(settings_mod.DAILY_LOSS_LIMIT_PCT),
    })
    st.caption(
        "Runtime controls: QUANTBOT_EXECUTION_ENABLED (default false) and "
        "QUANTBOT_APPROVED_STRATEGIES (default empty). Credentials are never shown here."
    )
    st.warning(
        "The repository history previously contained a .env file. Rotate any active "
        "credentials from that file and review provider activity. Removing the current "
        "file does not remove historical Git copies."
    )


# Main Routing
# ══════════════════════════════════════════════════════════════════════

def main():
    # Sidebar navigation
    st.sidebar.markdown(f"<h2 style='color:{GREEN}'>QuantBot</h2>", unsafe_allow_html=True)
    st.sidebar.markdown(f"<p style='color:{GOLD}'>Green/Gold · Dark Teal Navy</p>", unsafe_allow_html=True)

    page = st.sidebar.radio(
        "Navigate",
        options=["🟢 Dashboard", "🧩 Strategies", "🛡️ Risk", "🧪 Research Lab", "🔬 Backtesting", "⚙️ Admin"],
        index=0,
        help="Switch between dashboard pages",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"<small style='color:#888'>Version 1.0 · Streamlit UI</small>", unsafe_allow_html=True)

    # Route to page
    if page == "🟢 Dashboard":
        cached_get_account.clear()
        page_dashboard()
    elif page == "🧩 Strategies":
        page_strategies()
    elif page == "🛡️ Risk":
        page_risk()
    elif page == "🧪 Research Lab":
        page_research_lab()
    elif page == "🔬 Backtesting":
        page_backtesting()
    elif page == "⚙️ Admin":
        page_admin()


if __name__ == "__main__":
    main()
