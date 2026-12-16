"""ui/pages/dashboard.py — Multi-Ticker Dashboard Page"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ui.app import cached_get_data, cached_get_account, cached_run_pipeline, GREEN, GOLD, DARK_NAVY, TEAL, DARK_TEAL


def _render_single_ticker_dashboard(symbol, account=None):
    """Render dashboard for a single ticker within a tab."""
    with st.spinner(f"Analyzing {symbol}..."):
        result = cached_run_pipeline(symbol=symbol)

    if result is None:
        st.error(f"Failed to load data for {symbol}. Check ticker symbol and API keys.")
        return

    # ── Price + Decision ──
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

    # Votes breakdown
    st.markdown(f"**Votes:**  BUY={result['buy_votes']}  |  SELL={result['sell_votes']}  |  HOLD={result['hold_votes']}")

    # ── Strategy Signals Table ──
    st.subheader("📈 Strategy Signals (Latest Bar)")
    signal_df = pd.DataFrame(
        list(result["strategy_signals"].items()),
        columns=["Strategy", "Signal"],
    )
    
    def _style_signal(val):
        color = "#00FF7F" if val == "BUY" else ("#FF4444" if val == "SELL" else "#888")
        return f"color: {color}; font-weight: bold"
    
    styled_df = signal_df.style.map(_style_signal, subset=["Signal"])
    st.dataframe(styled_df, width='stretch', hide_index=True)

    # ── Probability Gate ──
    st.subheader("🎯 Signal Quality Gate (Logistic Model)")
    probs = result["probs"]
    col1, col2 = st.columns(2)
    col1.metric("P(up) — 3-day", f"{probs.get('buy_3d_pct', 0):.1f}%")
    col2.metric("P(down) — 3-day", f"{probs.get('sell_3d_pct', 0):.1f}%")

    # ── Price Chart ──
    st.subheader("📉 Price & Indicators")
    df = result["df"]

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.5, 0.25, 0.25],
    )
    # Price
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

    # RSI
    if "rsi" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["rsi"],
            mode="lines", name="RSI",
            line=dict(color="#00B4D8", width=0.8),
        ), row=2, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color=GOLD, row=2, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color=GOLD, row=2, col=1)

    # MACD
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


def page_dashboard():
    """Main dashboard page with multi-ticker support."""
    from datetime import datetime
    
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
    
    # Initialize session state for tickers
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
                st.session_state.watchlist = st.session_state.watchlist[-5:]  # Max 5 tickers
                st.rerun()
    
    # Display current watchlist with remove buttons
    if st.session_state.watchlist:
        st.markdown("<small style='color:#888'>Click ❌ to remove, drag to reorder (coming soon)</small>", unsafe_allow_html=True)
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

    # ── Multi-Ticker Tabs ──
    st.markdown("---")
    if st.session_state.watchlist:
        tabs = st.tabs(st.session_state.watchlist)
        
        for i, symbol in enumerate(st.session_state.watchlist):
            with tabs[i]:
                _render_single_ticker_dashboard(symbol, account)