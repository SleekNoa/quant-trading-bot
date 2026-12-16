"""ui/pages/strategies.py — Strategy Performance Page"""

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.app import cached_get_data, GREEN, DARK_NAVY, TEAL


def page_strategies():
    st.title("🧩 Strategy Performance")
    symbol = st.text_input("Symbol", value="NVDA", key="strat_sym")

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