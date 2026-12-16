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
    4. Backtesting  – Walk-forward, Monte Carlo, per-strategy comparison
    5. Admin        – Edit all config constants (with warnings)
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
def cached_get_data(_symbol="AAPL", _force_refresh=False):
    """Cached market data fetch (TTL 2 minutes)."""
    from data.market_data import get_historical_data
    return get_historical_data(symbol=_symbol)


@st.cache_data(ttl=60)
def cached_get_account():
    """Cached Alpaca account snapshot."""
    from execution.broker import get_account
    return get_account()


@st.cache_data(ttl=60)
def cached_run_pipeline(_symbol="AAPL"):
    """
    Run the core analysis pipeline (data → indicators → regime → engine)
    but NOT live execution.  Used for dashboard signal display.
    """
    from data.market_data import get_historical_data
    from strategies.strategy_engine import (
        evaluate_strategies, detect_market_regime,
    )
    # Explicitly register all strategy plugins (triggers @register_strategy)
    import strategies.macd_strategy      # noqa
    import strategies.rsi_strategy       # noqa
    import strategies.bollinger_strategy # noqa
    import strategies.stochastic_strategy# noqa
    import strategies.moving_average_strategy  # noqa
    import strategies.directional_change_strategy  # noqa
    import strategies.obv_filter        # noqa
    from strategies.macd_strategy import generate_signals as macd_gen
    from strategies.rsi_strategy import generate_signals as rsi_gen
    from strategies.bollinger_strategy import generate_signals as bollinger_gen
    from strategies.stochastic_strategy import generate_signals as stoch_gen
    from strategies.moving_average_strategy import generate_signals as sma_gen
    from strategies.directional_change_strategy import generate_signals as dc_gen
    from strategies.adx_filter import add_adx
    from strategies.obv_filter import add_obv
    from strategies.probability_estimator import (
        estimate_crossover_probability, reset_probability_model,
    )
    from risk.risk_manager import (
        compute_historical_var, compute_cvar,
    )

    df = get_historical_data(symbol=_symbol)
    df = df[df["close"].notna()]
    df = macd_gen(df)
    df = rsi_gen(df)
    df = bollinger_gen(df)
    df = stoch_gen(df)
    df = sma_gen(df)
    df = dc_gen(df)
    df = add_adx(df)
    df = add_obv(df)

    regime = detect_market_regime(df, 28)
    decision, report = evaluate_strategies(df, regime=regime)

    reset_probability_model()
    probs = estimate_crossover_probability(df, log_selection=False)

    # VaR / CVaR
    var = compute_historical_var(df)
    cvar = compute_cvar(df)

    # Per-strategy latest signals
    strategy_signals = {}
    for name, entry in report["strategies"].items():
        strategy_signals[name] = entry["signal"]

    # Price
    price = float(df.iloc[-1]["close"])

    return {
        "symbol": _symbol,
        "price": price,
        "date": str(df.index[-1].date()),
        "regime": regime,
        "decision": decision,
        "weighted_score": report["weighted_score"],
        "buy_votes": report["buy_votes"],
        "sell_votes": report["sell_votes"],
        "hold_votes": report["hold_votes"],
        "strategy_signals": strategy_signals,
        "report": report,
        "probs": probs,
        "var": var,
        "cvar": cvar,
        "n_bars": len(df),
        "df": df,
    }


def _render_single_ticker_dashboard(symbol, account=None):
    """Render dashboard for a single ticker within a tab."""
    with st.spinner(f"Analyzing {symbol}..."):
        result = cached_run_pipeline(_symbol=symbol)

    if result is None:
        st.error(f"Failed to load data for {symbol}. Check ticker symbol and API keys.")
        return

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
    col1, col2 = st.columns(2)
    col1.metric("P(up) — 3-day", f"{probs.get('buy_3d_pct', 0):.1f}%")
    col2.metric("P(down) — 3-day", f"{probs.get('sell_3d_pct', 0):.1f}%")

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

    # ── Multi-Ticker Manager ──
    st.markdown("---")
    st.subheader("📈 Ticker Watchlist")
    
    # Initialize session state for tickers (global across all pages)
    if 'watchlist' not in st.session_state:
        st.session_state.watchlist = ["NVDA"]
    
    # Add ticker form
    col1, col2 = st.columns([3, 1])
    with col1:
        new_ticker = st.text_input("Add Ticker", value="", placeholder="e.g., AAPL, TSLA", key="new_ticker_input")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("➕ Add", key="add_ticker_btn"):
            if new_ticker.strip():
                ticker = new_ticker.strip().upper()
                if ticker not in st.session_state.watchlist:
                    st.session_state.watchlist.append(ticker)
                    st.session_state.watchlist = st.session_state.watchlist[-5:]  # Max 5 tickers
                    # Clear cache for new ticker
                    st.rerun()
    
    # Display current watchlist with remove buttons
    if st.session_state.watchlist:
        st.markdown("<small style='color:#888'>Click ❌ to remove | First ticker is default for all pages</small>", unsafe_allow_html=True)
        cols = st.columns(len(st.session_state.watchlist))
        for i, t in enumerate(st.session_state.watchlist):
            with cols[i]:
                if st.button(f"❌ {t}", key=f"remove_{t}_{i}"):
                    st.session_state.watchlist.pop(i)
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
    for symbol in st.session_state.watchlist:
        with st.spinner(f"Loading {symbol}..."):
            result = cached_run_pipeline(_symbol=symbol)
            if result:
                summary_rows.append({
                    "Ticker": symbol,
                    "Price": f"${result['price']:.2f}",
                    "Decision": result["decision"],
                    "Score": f"{result['weighted_score']:+.2f}",
                    "Regime": result["regime"].upper(),
                    "Buy %": f"{result['probs'].get('buy_3d_pct', 0):.1f}%",
                    "VaR": f"{result['var']*100:.2f}%",
                })
    if summary_rows:
        summary_df = pd.DataFrame(summary_rows)
        st.subheader("📊 Watchlist Summary")
        st.dataframe(summary_df, width='stretch', hide_index=True)

    # ── Detailed Analysis Selector ──
    if st.session_state.watchlist:
        st.markdown("---")
        selected_ticker = st.selectbox("🔍 Select ticker for detailed analysis:", st.session_state.watchlist)
        _render_single_ticker_dashboard(selected_ticker, account)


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
        df = cached_get_data(_symbol=symbol)
        if df is None:
            st.warning("No data available. Check API keys.")
            return
        import strategies.macd_strategy      # noqa
        import strategies.rsi_strategy       # noqa
        import strategies.bollinger_strategy # noqa
        import strategies.stochastic_strategy# noqa
        import strategies.moving_average_strategy  # noqa
        import strategies.directional_change_strategy  # noqa
        import strategies.obv_filter        # noqa
        from strategies.macd_strategy import generate_signals as macd_gen
        from strategies.rsi_strategy import generate_signals as rsi_gen
        from strategies.bollinger_strategy import generate_signals as bollinger_gen
        from strategies.stochastic_strategy import generate_signals as stoch_gen
        from strategies.moving_average_strategy import generate_signals as sma_gen
        from strategies.directional_change_strategy import generate_signals as dc_gen
        from strategies.adx_filter import add_adx
        from strategies.obv_filter import add_obv

        df = macd_gen(df)
        df = rsi_gen(df)
        df = bollinger_gen(df)
        df = stoch_gen(df)
        df = sma_gen(df)
        df = dc_gen(df)
        df = add_adx(df)
        df = add_obv(df)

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
        result = cached_run_pipeline(_symbol=symbol)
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
        peak = max(equity, 100000)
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
                from strategies.strategy_engine import evaluate_strategies, detect_market_regime
                import strategies.macd_strategy      # noqa
                import strategies.rsi_strategy       # noqa
                import strategies.bollinger_strategy # noqa
                import strategies.stochastic_strategy# noqa
                import strategies.moving_average_strategy  # noqa
                import strategies.directional_change_strategy  # noqa
                import strategies.obv_filter        # noqa
                from strategies.macd_strategy import generate_signals as macd_gen
                from strategies.rsi_strategy import generate_signals as rsi_gen
                from strategies.bollinger_strategy import generate_signals as bollinger_gen
                from strategies.stochastic_strategy import generate_signals as stoch_gen
                from strategies.moving_average_strategy import generate_signals as sma_gen
                from strategies.directional_change_strategy import generate_signals as dc_gen
                from strategies.adx_filter import add_adx
                from strategies.obv_filter import add_obv
                from config.settings import ADX_THRESHOLD

                df = cached_get_data(_symbol=symbol)
                if df is None:
                    st.warning("No data.")
                    return
                df = macd_gen(df)
                df = rsi_gen(df)
                df = bollinger_gen(df)
                df = stoch_gen(df)
                df = sma_gen(df)
                df = dc_gen(df)
                df = add_adx(df)
                df = add_obv(df)
                df = df[df["close"].notna()]

                def engine_strategy_func(df_slice):
                    result = df_slice.copy()
                    regime = detect_market_regime(result, ADX_THRESHOLD)
                    decision, _ = evaluate_strategies(result, regime=regime)
                    if decision == "BUY":
                        result["crossover"] = 1
                    elif decision == "SELL":
                        result["crossover"] = -1
                    else:
                        result["crossover"] = 0
                    return result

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
            import strategies.macd_strategy      # noqa
            import strategies.rsi_strategy       # noqa
            import strategies.bollinger_strategy # noqa
            import strategies.stochastic_strategy# noqa
            import strategies.moving_average_strategy  # noqa
            import strategies.directional_change_strategy  # noqa
            import strategies.obv_filter        # noqa
            from strategies.macd_strategy import generate_signals as macd_gen
            from strategies.rsi_strategy import generate_signals as rsi_gen
            from strategies.bollinger_strategy import generate_signals as bollinger_gen
            from strategies.stochastic_strategy import generate_signals as stoch_gen
            from strategies.moving_average_strategy import generate_signals as sma_gen
            from strategies.directional_change_strategy import generate_signals as dc_gen
            from strategies.adx_filter import add_adx
            from strategies.obv_filter import add_obv
            from config.settings import INITIAL_CAPITAL

            df = cached_get_data(_symbol=symbol)
            if df is not None:
                df = macd_gen(df); df = rsi_gen(df); df = bollinger_gen(df)
                df = stoch_gen(df); df = sma_gen(df); df = dc_gen(df)
                df = add_adx(df); df = add_obv(df)
                df = df[df["close"].notna()]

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


# ══════════════════════════════════════════════════════════════════════
# PAGE: Admin (Config Editor)
# ══════════════════════════════════════════════════════════════════════

def page_admin():
    st.title("⚙️ Admin Settings")

    st.warning(
        "⚠️ **WARNING**: Changing configuration values can significantly affect "
        "trading behavior, risk exposure, and performance. "
        "Changes are saved to `config/settings.py` and take effect on next run. "
        "Always backtest before applying live changes."
    )

    from config import settings as settings_mod

    # ── Reload current module to pick up latest values ──
    import importlib
    importlib.reload(settings_mod)

    # ── Build editable form ──
    # Categorize all config variables
    config_sections = {
        "1️⃣ API & Symbol": [
            "ALPHAVANTAGE_API_KEY", "ALPACA_API_KEY", "ALPACA_SECRET_KEY",
            "SYMBOL", "TICKERS", "TICKER_ALLOC_METHOD",
            "STRATEGY", "ASK_SAME_DAY_CONFIRM",
        ],
        "2️⃣ Strategy Params": [
            "SHORT_WINDOW", "LONG_WINDOW", "RSI_PERIOD", "RSI_OVERSOLD",
            "RSI_OVERBOUGHT", "MACD_FAST", "MACD_SLOW", "MACD_SIGNAL",
            "BB_PERIOD", "BB_STD", "STOCH_K", "STOCH_D",
        ],
        "3️⃣ Filters": [
            "ADX_PERIOD", "ADX_THRESHOLD", "OBV_MA_PERIOD",
            "USE_ADX_FILTER", "USE_OBV_FILTER",
        ],
        "4️⃣ Data Source": [
            "USE_SIMULATED_DATA", "SHOW_ZSCORE_IN_PROB",
        ],
        "5️⃣ Capital & Risk": [
            "INITIAL_CAPITAL", "RISK_PERCENT",
            "VAR_CONFIDENCE", "VAR_LOOKBACK_DAYS", "CVAR_TAIL_PCT",
            "MAX_POSITION_PCT", "MAX_RISK_PER_TRADE_PCT", "VAR_METHOD",
        ],
        "6️⃣ Probability Model": [
            "USE_PROB_MODEL", "PROB_TRAIN_BARS",
            "PROB_BUY_THRESHOLD", "PROB_SELL_THRESHOLD",
        ],
        "7️⃣ Walk-Forward": [
            "USE_WALK_FORWARD", "WF_TRAIN_BARS", "WF_TEST_BARS", "WF_STEP_BARS",
        ],
        "8️⃣ Monte Carlo": [
            "USE_BACKTEST_MC", "MC_SIMULATIONS", "MC_DD_SIMULATIONS",
            "MC_SEED", "MC_HORIZON_DAYS", "MC_ACCEPTABLE_VAR_PCT",
        ],
        "9️⃣ Multi-Ticker": [
            "USE_MULTI_TICKER", "MULTI_TICKER_DELAY_SEC",
            "MULTI_TICKER_MIN_BARS", "MULTI_TICKER_TOP_N",
        ],
        "🔟 MOO3 GP Engine": [
            "USE_MOO3_PLUGIN", "MOO3_POP_SIZE", "MOO3_N_GENS",
            "MOO3_TOURNAMENT", "MOO3_P_CROSSOVER", "MOO3_P_MUTATION",
            "MOO3_MAX_DEPTH", "MOO3_W_TR", "MOO3_W_WR", "MOO3_W_DD",
            "MOO3_PLUGIN_WEIGHT",
        ],
        "1️⃣1️⃣ Circuit Breakers & Stops": [
            "MAX_PORTFOLIO_DRAWDOWN_PCT", "DAILY_LOSS_LIMIT_PCT",
            "USE_STOP_LOSS", "STOP_LOSS_PCT",
            "USE_TAKE_PROFIT", "TAKE_PROFIT_PCT",
        ],
        "1️⃣2️⃣ Live Execution Flags": [
            "MIN_SIGNAL_PROBABILITY", "RUN_STRESS_TEST",
        ],
        "1️⃣3️⃣ Exit Rules": [
            "USE_TRAILING_STOP", "TRAILING_STOP_PCT",
            "USE_TIME_EXIT", "EXIT_MAX_HOLD_DAYS",
        ],
    }

    # Sensitive keys that should be hidden
    SENSITIVE_KEYS = {"ALPHAVANTAGE_API_KEY", "ALPACA_API_KEY", "ALPACA_SECRET_KEY"}

    # ── Collect edits across all sections ──
    edits = {}

    for section, keys in config_sections.items():
        with st.expander(section, expanded=False):
            st.markdown(f"<small style='color:#888'>Editing constants from `config/settings.py`</small>", unsafe_allow_html=True)
            for key in keys:
                current_val = getattr(settings_mod, key, None)
                if current_val is None:
                    continue

                if key in SENSITIVE_KEYS:
                    # Password field
                    new_val = st.text_input(
                        key, value="●●●●●●●●●●" if current_val else "",
                        type="password", key=f"inp_{key}",
                        help="API key from .env — leave blank to keep current",
                    )
                    if new_val and new_val != "●●●●●●●●●●":
                        edits[key] = new_val
                    continue

                if isinstance(current_val, bool):
                    new_val = st.checkbox(key, value=current_val, key=f"inp_{key}")
                    edits[key] = new_val

                elif isinstance(current_val, int):
                    new_label = f"{key} (integer)"
                    if key in ("MC_SIMULATIONS", "MC_DD_SIMULATIONS"):
                        new_val = st.number_input(new_label, value=current_val, step=500, min_value=0, key=f"inp_{key}")
                    else:
                        new_val = st.number_input(new_label, value=current_val, step=1, key=f"inp_{key}")
                    edits[key] = new_val

                elif isinstance(current_val, float):
                    # Percentage or ratio sliders for known keys
                    if key.endswith("_PCT"):
                        new_val = st.slider(
                            f"{key} (fraction)",
                            min_value=0.0, max_value=1.0,
                            value=current_val, step=0.001, key=f"inp_{key}",
                        )
                    else:
                        new_val = st.number_input(
                            f"{key} (float)",
                            value=current_val, step=0.01, key=f"inp_{key}",
                        )
                    edits[key] = new_val

                elif isinstance(current_val, str):
                    if key == "TICKERS":
                        # Display as read-only info — it's loaded from CSV
                        st.info(f"{key} — loaded from `TICKERS.csv` (cannot edit here)")
                    elif current_val == "" or current_val is None:
                        new_val = st.text_input(key, value="", key=f"inp_{key}")
                        edits[key] = new_val
                    else:
                        new_val = st.text_input(key, value=str(current_val), key=f"inp_{key}")
                        edits[key] = new_val

                elif isinstance(current_val, list):
                    st.info(f"{key} — list type, edit in settings.py directly")

                elif current_val is None:
                    new_val = st.text_input(key, value="", key=f"inp_{key}")
                    edits[key] = new_val

    # ── Save button ──
    st.markdown("---")

    if st.button("💾 Save Changes to settings.py", type="primary"):
        # Show explicit confirmation
        confirm = st.warning(
            f"⚠️  You are about to overwrite constants in `config/settings.py`. "
            f"This affects live trading behavior. Proceed?",
            icon="⚠️",
        )
        # Use a form for confirmation
        with st.form(key="confirm_save"):
            st.markdown("Type `CONFIRM` to proceed:")
            confirmation = st.text_input("Confirmation word", "")
            submitted = st.form_submit_button("Confirm & Save")

            if submitted:
                if confirmation.strip().upper() != "CONFIRM":
                    st.error("Confirmation word did not match. Changes NOT saved.")
                else:
                    with st.spinner("Writing configuration..."):
                        try:
                            _save_settings(edits, SENSITIVE_KEYS)
                            # Clear cache so new values take effect
                            cached_run_pipeline.clear()
                            cached_get_data.clear()
                            cached_get_account.clear()
                            st.success("✅ Configuration saved successfully! Reload the page or run `main.py` to apply.")
                        except Exception as e:
                            st.error(f"Failed to save: {e}")

    # ── Reset button ──
    if st.button("🔁 Restore Defaults (from git)"):
        st.info("This would restore from git. Run `git checkout config/settings.py` in terminal.")

    # ── MOO3 Quick Test with Animation ──
    st.markdown("---")
    st.subheader("🧬 MOO3 Quick Test")
    
    # Mathematical explanation
    with st.expander("📊 Math Behind MOO3 GP", expanded=False):
        st.markdown(r"""
        **Fitness Objectives (Long et al. 2026)**
        
        | Objective | Formula | Goal |
        |-----------|---------|------|
        | Total Return (f₁) | $\frac{\sum(s_i - b_i)}{b_0}$ | MAXIMISE |
        | Win Rate (f₂) | $\frac{\text{wins}}{\text{trades}}$ | MAXIMISE |
        | Max Drawdown (f₃) | $\max\frac{\text{peak} - \text{equity}}{\text{peak}}$ | MINIMISE |
        
        **NSGA-II Selection (Deb et al. 2002)**
        - Pareto Rank: non-dominated sorting
        - Crowding Distance: $cd_i = \sum_x \frac{|f_{x,i+1} - f_{x,i-1}|}{f_{x,\max} - f_{x,\min}}$
        - Tournament: pick lowest rank, then highest crowding distance
        
        **Final Selection: Modified Sharpe Ratio**
        $$mSR = w_1 \cdot TR + w_2 \cdot WR - w_3 \cdot DD$$
        """, unsafe_allow_html=True)
    
    st.markdown(
        "<small style='color:#888'>Adjust parameters and run a quick test to see how the evolved strategy reacts to price action.</small>",
        unsafe_allow_html=True
    )
    
    test_symbol = st.selectbox("Test Symbol", options=st.session_state.watchlist if st.session_state.watchlist else ["NVDA"],
                              index=0, key="moo3_test_symbol_select")
    n_generations = st.slider("Test Generations", 5, 100, 10, key="moo3_test_gens")
    pop_size = st.slider("Test Population", 10, 200, 20, key="moo3_test_pop")
    
    if st.button("🚀 Run MOO3 Quick Test"):
        with st.spinner(f"Running MOO3 test (pop={pop_size}, gens={n_generations})..."):
            try:
                from genetic.gp_engine import MOO3Engine
                from data.market_data import get_historical_data
                import strategies.macd_strategy      # noqa
                import strategies.rsi_strategy       # noqa
                import strategies.bollinger_strategy # noqa
                import strategies.stochastic_strategy# noqa
                import strategies.moving_average_strategy  # noqa
                import strategies.directional_change_strategy  # noqa
                import strategies.obv_filter        # noqa
                from strategies.macd_strategy import generate_signals as macd_gen
                from strategies.rsi_strategy import generate_signals as rsi_gen
                from strategies.bollinger_strategy import generate_signals as bollinger_gen
                from strategies.stochastic_strategy import generate_signals as stoch_gen
                from strategies.moving_average_strategy import generate_signals as sma_gen
                from strategies.directional_change_strategy import generate_signals as dc_gen
                from strategies.adx_filter import add_adx
                from strategies.obv_filter import add_obv
                
                df = get_historical_data(symbol=test_symbol)
                if df is None or df.empty:
                    st.error("No data for test symbol")
                else:
                    df = macd_gen(df)
                    df = rsi_gen(df)
                    df = bollinger_gen(df)
                    df = stoch_gen(df)
                    df = sma_gen(df)
                    df = dc_gen(df)
                    df = add_adx(df)
                    df = add_obv(df)
                    df = df[df["close"].notna()].tail(500)
                    
                    engine = MOO3Engine(
                        df,
                        pop_size=pop_size,
                        n_gens=n_generations,
                        verbose=False,
                    )
                    best = engine.run()
                    
                    # Show the evolved tree
                    st.success(f"Best strategy found: {best}")
                    
                    # Animated visualization placeholder
                    from plotly.subplots import make_subplots
                    
                    # Create animation frames showing GP evolution
                    fig = make_subplots(
                        rows=2, cols=1,
                        shared_xaxes=True,
                        vertical_spacing=0.1,
                        subplot_titles=("Price Action", "GP Fitness Progress"),
                        row_heights=[0.7, 0.3],
                    )
                    
                    # Price line
                    fig.add_trace(go.Scatter(
                        x=df.index, y=df["close"],
                        mode="lines", name="Close",
                        line=dict(color=GREEN, width=1.5),
                    ), row=1, col=1)
                    
                    # Add buy signals from best individual
                    from genetic.terminals import build_terminal_matrix, row_to_dict
                    import numpy as np
                    
                    term_matrix, _ = build_terminal_matrix(df)
                    buy_signals = []
                    for i in range(len(df)):
                        row = row_to_dict(term_matrix, i)
                        try:
                            if best.tree.evaluate(row):
                                buy_signals.append(df.index[i])
                        except:
                            pass
                    
                    if buy_signals:
                        buy_prices = [df.loc[t, "close"] for t in buy_signals]
                        fig.add_trace(go.Scatter(
                            x=buy_signals, y=buy_prices,
                            mode="markers", name="GP Buy Signals",
                            marker=dict(color=GOLD, size=10, symbol="star"),
                        ), row=1, col=1)
                    
                    # Fitness progress bar
                    gen_history = engine.gen_history
                    if gen_history:
                        gens = [g["gen"] for g in gen_history]
                        tr_best = [g["tr_best"] for g in gen_history]
                        fig.add_trace(go.Scatter(
                            x=gens, y=tr_best,
                            mode="lines+markers", name="Best TR",
                            line=dict(color=GOLD, width=2),
                            marker=dict(size=6),
                        ), row=2, col=1)
                    
                    fig.update_layout(
                        template="plotly_dark",
                        paper_bgcolor=DARK_NAVY,
                        plot_bgcolor=TEAL,
                        font=dict(color="#cad0d6"),
                        height=500,
                        showlegend=True,
                    )
                    st.plotly_chart(fig, width='stretch')
                    
                    # Animation description
                    if gen_history and len(gen_history) >= 1:
                        st.markdown(
                            f"<div style='background-color:{TEAL}; padding:16px; border-radius:8px; border:1px solid {GREEN};'>"
                            f"<h4 style='color:{GOLD}; margin:0 0 8px 0;'>🎬 Animation Concept: GP vs Price</h4>"
                            f"<p style='margin:4px 0;'>The GP tree ({len(best.tree.children)} nodes) 'fights' the price action by generating buy signals (gold stars) at key inflection points.</p>"
                            f"<p style='margin:4px 0;'>As generations progress, the fitness improves from {gen_history[0]['tr_best']:.2f} to {gen_history[-1]['tr_best']:.2f}.</p>"
                            f"</div>",
                            unsafe_allow_html=True
                        )
            except Exception as e:
                st.error(f"MOO3 test failed: {e}")
                import traceback
                st.code(traceback.format_exc())


def _save_settings(edits: dict, sensitive_keys: set):
    """
    Write only the *changed* keys back to config/settings.py,
    preserving the file's structure, comments, and formatting.
    Sensitive keys go to .env instead.
    """
    settings_path = os.path.join(ROOT, "config", "settings.py")
    env_path = os.path.join(ROOT, ".env")

    # Read the current settings file
    with open(settings_path, "r", encoding="utf-8") as f:
        content = f.read()

    updated_content = content

    for key, new_val in edits.items():
        if key in sensitive_keys:
            # Write to .env instead
            _update_env_file(env_path, key, new_val)
            continue

        # Determine the Python literal representation
        if isinstance(new_val, bool):
            literal = "True" if new_val else "False"
        elif isinstance(new_val, (int, float)):
            # Remove underscores (e.g., 100_000 -> 100000)
            literal = str(int(new_val)) if isinstance(new_val, int) else str(float(new_val))
        elif isinstance(new_val, str):
            literal = f'"{new_val}"'
        elif new_val is None:
            literal = "None"
        else:
            literal = repr(new_val)

        # Regex replace: match the assignment line
        import re
        pattern = rf'^({key}\s*=\s*).*'
        replacement = f'\\1{literal}'

        lines = updated_content.split('\n')
        new_lines = []
        for line in lines:
            stripped = line.lstrip()
            if stripped.startswith(key + ' ') or stripped.startswith(key + '='):
                indent = line[:len(line) - len(stripped)]
                new_lines.append(f'{indent}{key} = {literal}')
            else:
                new_lines.append(line)
        updated_content = '\n'.join(new_lines)

    # Write back
    with open(settings_path, "w", encoding="utf-8") as f:
        f.write(updated_content)


def _update_env_file(env_path: str, key: str, value: str):
    """Update a key in the .env file, preserving other entries."""
    if not os.path.exists(env_path):
        with open(env_path, "w") as f:
            f.write(f"{key}={value}\n")
        return

    lines = []
    found = False
    with open(env_path, "r") as f:
        for line in f:
            if line.strip().startswith(key + "=") or line.strip().startswith(key + "="):
                lines.append(f"{key}={value}\n")
                found = True
            else:
                lines.append(line)

    if not found:
        lines.append(f"{key}={value}\n")

    with open(env_path, "w") as f:
        f.writelines(lines)


# ══════════════════════════════════════════════════════════════════════
# Main Routing
# ══════════════════════════════════════════════════════════════════════

def main():
    # Sidebar navigation
    st.sidebar.markdown(f"<h2 style='color:{GREEN}'>QuantBot</h2>", unsafe_allow_html=True)
    st.sidebar.markdown(f"<p style='color:{GOLD}'>Green/Gold · Dark Teal Navy</p>", unsafe_allow_html=True)

    page = st.sidebar.radio(
        "Navigate",
        options=["🟢 Dashboard", "🧩 Strategies", "🛡️ Risk", "🔬 Backtesting", "⚙️ Admin"],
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
    elif page == "🔬 Backtesting":
        page_backtesting()
    elif page == "⚙️ Admin":
        page_admin()


if __name__ == "__main__":
    main()
