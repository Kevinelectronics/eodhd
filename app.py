import os
import math
import json
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import date, datetime
from dotenv import load_dotenv

load_dotenv()
EODHD_API_KEY = os.getenv("EODHD_API_KEY", "your_api_key_here")
# ----------------------------
# Helpers
# ----------------------------
TRADING_DAYS = 252

@st.cache_data(ttl=3600)
def fetch_eodhd_eod(symbol: str, start: str, end: str) -> pd.DataFrame:
    """
    Fetch daily OHLCV from EODHD: /api/eod/{symbol}
    symbol example: AAPL.US
    """
    url = f"https://eodhd.com/api/eod/{symbol}"
    params = {"from": start, "to": end, "fmt": "json", "api_token": EODHD_API_KEY, "period": "d"}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    df = pd.DataFrame(data)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").set_index("date")
    return df[["open", "high", "low", "close", "volume"]].copy()

def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def bollinger(series: pd.Series, window: int = 20, n_std: float = 2.0):
    ma = series.rolling(window).mean()
    sd = series.rolling(window).std()
    upper = ma + n_std * sd
    lower = ma - n_std * sd
    return ma, upper, lower

# ----------------------------
# Strategy signal generators
# position: 1 (long) or 0 (flat)
# ----------------------------
def signals_sma_cross(close: pd.Series, fast: int, slow: int) -> pd.Series:
    sma_fast = close.rolling(fast).mean()
    sma_slow = close.rolling(slow).mean()
    return (sma_fast > sma_slow).astype(int)

def signals_rsi_meanrev(close: pd.Series, period: int, buy_below: int, sell_above: int) -> pd.Series:
    r = rsi(close, period)
    sig = pd.Series(0, index=close.index, dtype=int)
    in_pos = 0
    for i in range(len(close)):
        if np.isnan(r.iat[i]):
            sig.iat[i] = in_pos
            continue
        if in_pos == 0 and r.iat[i] <= buy_below:
            in_pos = 1
        elif in_pos == 1 and r.iat[i] >= sell_above:
            in_pos = 0
        sig.iat[i] = in_pos
    return sig

def signals_bollinger_meanrev(close: pd.Series, window: int, n_std: float) -> pd.Series:
    ma, upper, lower = bollinger(close, window, n_std)
    sig = pd.Series(0, index=close.index, dtype=int)
    in_pos = 0
    for i in range(len(close)):
        if np.isnan(lower.iat[i]) or np.isnan(upper.iat[i]) or np.isnan(ma.iat[i]):
            sig.iat[i] = in_pos
            continue
        # entry: price below lower band
        if in_pos == 0 and close.iat[i] < lower.iat[i]:
            in_pos = 1
        # exit: revert above moving average
        elif in_pos == 1 and close.iat[i] > ma.iat[i]:
            in_pos = 0
        sig.iat[i] = in_pos
    return sig

# ----------------------------
# Backtesting engine (long-only, daily bars)
# Features:
# - position sizing (% of equity)
# - fees + slippage (bps)
# - stop-loss and take-profit (%)
# - max holding days (optional)
# - entries/exits executed at next open (more realistic than close)
# ----------------------------
def backtest_long_only(
    df: pd.DataFrame,
    raw_position: pd.Series,
    initial_capital: float,
    position_pct: float,
    fee_bps: float,
    slippage_bps: float,
    stop_loss_pct: float | None,
    take_profit_pct: float | None,
    max_hold_days: int | None,
) -> dict:
    """
    raw_position: signal at time t (based on t close). We will trade on t+1 open.
    """
    df = df.copy()
    df["signal"] = raw_position.astype(int)

    # Trade on next day open
    df["signal_exec"] = df["signal"].shift(1).fillna(0).astype(int)

    open_ = df["open"]
    high_ = df["high"]
    low_ = df["low"]
    close_ = df["close"]

    fee = fee_bps / 10000.0
    slip = slippage_bps / 10000.0

    equity = initial_capital
    equity_curve = []
    dd_curve = []

    in_pos = False
    entry_price = None
    entry_date = None
    entry_equity = None
    hold_days = 0

    trades = []

    peak = initial_capital

    for i in range(len(df)):
        t = df.index[i]
        sig = int(df["signal_exec"].iat[i])

        # mark-to-market equity at close
        m2m_equity = equity
        if in_pos and entry_price is not None:
            # position value changes based on close-to-entry
            # Using full allocation: position_pct of equity at entry (simplified)
            # We track via entry_equity allocation and price ratio
            alloc = entry_equity * position_pct
            m2m_equity = entry_equity - alloc + alloc * (close_.iat[i] / entry_price)

        equity_curve.append(m2m_equity)

        # drawdown on marked equity
        peak = max(peak, m2m_equity)
        dd = (m2m_equity / peak) - 1.0
        dd_curve.append(dd)

        # Determine exits/entries at today's open price (execution)
        today_open = open_.iat[i]

        # If we are in a position, check risk exits using intraday high/low (approx)
        if in_pos and entry_price is not None:
            hold_days += 1

            stop_hit = False
            tp_hit = False
            time_exit = False

            if stop_loss_pct is not None and stop_loss_pct > 0:
                stop_level = entry_price * (1 - stop_loss_pct / 100.0)
                # stop triggered if low <= stop_level
                if low_.iat[i] <= stop_level:
                    stop_hit = True

            if take_profit_pct is not None and take_profit_pct > 0:
                tp_level = entry_price * (1 + take_profit_pct / 100.0)
                # tp triggered if high >= tp_level
                if high_.iat[i] >= tp_level:
                    tp_hit = True

            if max_hold_days is not None and max_hold_days > 0 and hold_days >= max_hold_days:
                time_exit = True

            # Strategy exit signal (go flat)
            signal_exit = (sig == 0)

            # If any exit condition triggers, we exit at today's open with slippage+fees (simple)
            if stop_hit or tp_hit or time_exit or signal_exit:
                exit_price = today_open * (1 - slip)
                # Apply fees on exit
                exit_price_net = exit_price * (1 - fee)

                alloc = entry_equity * position_pct
                # Realized equity after exit
                equity = entry_equity - alloc + alloc * (exit_price_net / entry_price)

                trades.append({
                    "entry_date": entry_date,
                    "exit_date": t,
                    "entry_price": float(entry_price),
                    "exit_price": float(exit_price_net),
                    "holding_days": int(hold_days),
                    "return_%": float((exit_price_net / entry_price - 1) * 100),
                    "exit_reason": "stop" if stop_hit else "take_profit" if tp_hit else "time" if time_exit else "signal"
                })

                in_pos = False
                entry_price = None
                entry_date = None
                entry_equity = None
                hold_days = 0

        # Entry condition: not in position and signal says long
        if (not in_pos) and sig == 1:
            # enter at today's open with slippage+fees
            buy_price = today_open * (1 + slip)
            buy_price_net = buy_price * (1 + fee)

            in_pos = True
            entry_price = float(buy_price_net)
            entry_date = t
            entry_equity = equity
            hold_days = 0

    equity_series = pd.Series(equity_curve, index=df.index, name="equity")
    dd_series = pd.Series(dd_curve, index=df.index, name="drawdown")
    strat_ret = equity_series.pct_change().fillna(0.0)

    # Metrics
    total_return = equity_series.iloc[-1] / initial_capital - 1.0

    # CAGR (based on calendar days)
    days = (equity_series.index[-1] - equity_series.index[0]).days
    years = days / 365.25 if days > 0 else np.nan
    cagr = (equity_series.iloc[-1] / initial_capital) ** (1 / years) - 1 if years and years > 0 else np.nan

    max_dd = dd_series.min()

    sharpe = np.nan
    if strat_ret.std() != 0:
        sharpe = (strat_ret.mean() / strat_ret.std()) * math.sqrt(TRADING_DAYS)

    trades_df = pd.DataFrame(trades)
    win_rate = float((trades_df["return_%"] > 0).mean()) if not trades_df.empty else np.nan

    # Exposure: % days in market (based on signal_exec)
    exposure = float((df["signal_exec"] == 1).mean())

    return {
        "equity": equity_series,
        "drawdown": dd_series,
        "returns": strat_ret,
        "trades": trades_df,
        "metrics": {
            "Total return": total_return,
            "CAGR": cagr,
            "Max drawdown": max_dd,
            "Sharpe (approx)": sharpe,
            "Win rate": win_rate,
            "# Trades": int(len(trades_df)),
            "Exposure": exposure
        }
    }

def buy_and_hold_equity(df: pd.DataFrame, initial_capital: float) -> pd.Series:
    close = df["close"]
    ret = close.pct_change().fillna(0.0)
    equity = (1 + ret).cumprod() * initial_capital
    equity.name = "buy_and_hold"
    return equity

# ----------------------------
# UI
# ----------------------------
st.set_page_config(page_title="EODHD Backtesting Dashboard", layout="wide")
st.title("Backtesting Dashboard (EODHD APIs) — TradingView-like, but yours")

# Session presets
if "presets" not in st.session_state:
    st.session_state["presets"] = {}

with st.sidebar:
    st.header("Inputs")

    symbol = st.text_input("Symbol (e.g., AAPL.US, TSLA.US)", value="AAPL.US")

    c1, c2 = st.columns(2)
    with c1:
        start = st.date_input("Start date", value=date(2020, 1, 1))
    with c2:
        end = st.date_input("End date", value=date.today())

    strategy = st.selectbox("Strategy", ["SMA Crossover", "RSI Mean Reversion", "Bollinger Mean Reversion"])

    st.divider()
    st.subheader("Backtest settings")
    initial_capital = st.number_input("Initial capital", min_value=100.0, value=10_000.0, step=100.0)
    position_pct = st.slider("Position size (% of equity)", 1, 100, 100) / 100.0
    fee_bps = st.slider("Fees (bps per trade)", 0.0, 50.0, 5.0, 0.5)
    slippage_bps = st.slider("Slippage (bps)", 0.0, 50.0, 2.0, 0.5)

    st.divider()
    st.subheader("Risk management")
    use_sl = st.checkbox("Stop-loss enabled", value=True)
    stop_loss_pct = st.slider("Stop-loss (%)", 0.0, 50.0, 8.0, 0.5) if use_sl else None

    use_tp = st.checkbox("Take-profit enabled", value=False)
    take_profit_pct = st.slider("Take-profit (%)", 0.0, 100.0, 15.0, 0.5) if use_tp else None

    use_time_exit = st.checkbox("Max holding days enabled", value=False)
    max_hold_days = st.slider("Max holding days", 1, 252, 30) if use_time_exit else None

    st.divider()
    st.subheader("Strategy parameters")

    params = {}
    if strategy == "SMA Crossover":
        params["fast"] = st.slider("Fast SMA", 5, 100, 20)
        params["slow"] = st.slider("Slow SMA", 10, 300, 50)
        if params["fast"] >= params["slow"]:
            st.warning("Fast SMA should be smaller than Slow SMA.")
    elif strategy == "RSI Mean Reversion":
        params["period"] = st.slider("RSI period", 5, 30, 14)
        params["buy_below"] = st.slider("Buy if RSI <=", 5, 50, 30)
        params["sell_above"] = st.slider("Sell if RSI >=", 50, 95, 70)
    else:
        params["window"] = st.slider("BB window", 10, 100, 20)
        params["n_std"] = st.slider("Std dev", 1.0, 4.0, 2.0, 0.1)

    st.divider()
    st.subheader("Benchmark")
    benchmark_symbol = st.text_input("Optional benchmark (e.g., SPY.US, QQQ.US)", value="SPY.US")

    st.divider()
    st.subheader("Presets")
    preset_name = st.text_input("Preset name", value="")
    colp1, colp2 = st.columns(2)
    with colp1:
        if st.button("Save preset"):
            if preset_name.strip():
                st.session_state["presets"][preset_name.strip()] = {
                    "symbol": symbol, "start": str(start), "end": str(end),
                    "strategy": strategy, "params": params,
                    "initial_capital": initial_capital, "position_pct": position_pct,
                    "fee_bps": fee_bps, "slippage_bps": slippage_bps,
                    "stop_loss_pct": stop_loss_pct, "take_profit_pct": take_profit_pct,
                    "max_hold_days": max_hold_days, "benchmark_symbol": benchmark_symbol
                }
                st.success("Preset saved.")
            else:
                st.warning("Enter a preset name.")
    with colp2:
        preset_to_load = st.selectbox("Load preset", ["(none)"] + sorted(st.session_state["presets"].keys()))
        if st.button("Load"):
            if preset_to_load != "(none)":
                st.info("Preset loaded into session (re-run manually to apply UI values).")

    run = st.button("Run backtest", type="primary")

# Apply loaded preset (best-effort; Streamlit widgets won't auto-update cleanly without rerun)
loaded = None
if preset_to_load != "(none)":
    loaded = st.session_state["presets"].get(preset_to_load)

if run:
    # Fetch main symbol
    df = fetch_eodhd_eod(symbol, str(start), str(end))
    if df.empty:
        st.error("No data returned. Check symbol format (e.g., AAPL.US) and date range.")
        st.stop()

    close = df["close"]

    # Create signals
    if strategy == "SMA Crossover":
        position = signals_sma_cross(close, params["fast"], params["slow"])
    elif strategy == "RSI Mean Reversion":
        position = signals_rsi_meanrev(close, params["period"], params["buy_below"], params["sell_above"])
    else:
        position = signals_bollinger_meanrev(close, params["window"], params["n_std"])

    # Backtest
    results = backtest_long_only(
        df=df,
        raw_position=position,
        initial_capital=initial_capital,
        position_pct=position_pct,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        max_hold_days=max_hold_days
    )

    # Buy & hold
    bh = buy_and_hold_equity(df, initial_capital)

    # Benchmark
    bench = None
    if benchmark_symbol.strip():
        try:
            bench_df = fetch_eodhd_eod(benchmark_symbol.strip(), str(start), str(end))
            if not bench_df.empty:
                bench = buy_and_hold_equity(bench_df, initial_capital)
                bench.name = f"benchmark_{benchmark_symbol.strip()}"
        except Exception:
            bench = None

    # Layout
    top_left, top_right = st.columns([1.35, 1])

    trades_df = results["trades"]

    with top_left:
        # --- Chart 1: Candlestick + entries/exits ---
        fig1 = make_subplots(rows=1, cols=1)
        fig1.add_trace(go.Candlestick(
            x=df.index,
            open=df["open"], high=df["high"],
            low=df["low"], close=df["close"],
            name="OHLCV",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
            increasing_fillcolor="#26a69a",
            decreasing_fillcolor="#ef5350",
        ))
        if not trades_df.empty:
            entry_dates = pd.to_datetime(trades_df["entry_date"])
            exit_dates  = pd.to_datetime(trades_df["exit_date"])
            entry_prices = [df["close"].get(d) for d in entry_dates]
            exit_prices  = [df["close"].get(d) for d in exit_dates]
            fig1.add_trace(go.Scatter(
                x=entry_dates, y=entry_prices, mode="markers", name="Entry",
                marker=dict(symbol="triangle-up", size=12, color="#26a69a",
                            line=dict(color="#fff", width=1)),
            ))
            fig1.add_trace(go.Scatter(
                x=exit_dates, y=exit_prices, mode="markers", name="Exit",
                marker=dict(symbol="triangle-down", size=12, color="#ef5350",
                            line=dict(color="#fff", width=1)),
            ))
        fig1.update_layout(
            title="Price + Entries / Exits",
            xaxis_rangeslider_visible=False,
            template="plotly_dark",
            height=420,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig1, use_container_width=True)

        # --- Chart 2: Equity curve ---
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=results["equity"].index, y=results["equity"].values,
            name="Strategy", line=dict(color="#2196f3", width=2),
        ))
        fig2.add_trace(go.Scatter(
            x=bh.index, y=bh.values,
            name="Buy & Hold", line=dict(color="#ff9800", width=2, dash="dash"),
        ))
        if bench is not None:
            aligned = pd.concat([bench, results["equity"]], axis=1).dropna()
            fig2.add_trace(go.Scatter(
                x=aligned.index, y=aligned[bench.name].values,
                name=f"Benchmark ({benchmark_symbol.strip()})",
                line=dict(color="#ab47bc", width=2, dash="dot"),
            ))
        fig2.update_layout(
            title="Equity Curve",
            template="plotly_dark",
            height=320,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
            margin=dict(l=0, r=0, t=40, b=0),
            yaxis_tickprefix="$",
        )
        st.plotly_chart(fig2, use_container_width=True)

        # --- Chart 3: Drawdown ---
        dd_pct = results["drawdown"] * 100
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=dd_pct.index, y=dd_pct.values,
            name="Drawdown",
            fill="tozeroy",
            fillcolor="rgba(239,83,80,0.25)",
            line=dict(color="#ef5350", width=1.5),
        ))
        fig3.update_layout(
            title="Drawdown",
            template="plotly_dark",
            height=220,
            hovermode="x unified",
            margin=dict(l=0, r=0, t=40, b=0),
            yaxis=dict(ticksuffix="%"),
        )
        st.plotly_chart(fig3, use_container_width=True)

    with top_right:
        st.subheader("Performance Metrics")
        m = results["metrics"]

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Total Return", f"{m['Total return']*100:.2f}%")
            st.metric("CAGR", f"{m['CAGR']*100:.2f}%" if not np.isnan(m["CAGR"]) else "n/a")
            st.metric("Max Drawdown", f"{m['Max drawdown']*100:.2f}%")
        with c2:
            st.metric("Sharpe (approx)", f"{m['Sharpe (approx)']:.2f}" if not np.isnan(m["Sharpe (approx)"]) else "n/a")
            st.metric("Win Rate", f"{m['Win rate']*100:.1f}%" if not np.isnan(m["Win rate"]) else "n/a")
            st.metric("# Trades", f"{m['# Trades']}")

        st.metric("Exposure (time in market)", f"{m['Exposure']*100:.1f}%")

        st.divider()
        st.subheader("Trades")
        st.dataframe(results["trades"], use_container_width=True)

        # Export
        if not results["trades"].empty:
            csv = results["trades"].to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download trades CSV",
                data=csv,
                file_name=f"trades_{symbol}_{strategy.replace(' ', '_')}.csv",
                mime="text/csv"
            )

    st.success("Backtest completed.")

else:
    st.info("Set inputs on the left and click **Run backtest**.")