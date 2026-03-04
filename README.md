# Backtesting Dashboard — Python + Streamlit + EODHD API

A professional, interactive backtesting dashboard built with **Python**, **Streamlit**, and **Plotly**, powered by real financial data from [EODHD](https://eodhd.com/?via=kmg&ref1=Meneses&utm_source=medium&utm_medium=post&utm_campaign=build-a-professional-backtesting-dashboard-in-python-using-a-financial-data-api&utm_content=Meneses).

Test trading strategies on historical stock data with realistic execution simulation — stop-loss, take-profit, fees, slippage — all in your browser.

---

## Features

- **3 built-in strategies** — SMA Crossover, RSI Mean Reversion, Bollinger Bands Mean Reversion
- **Realistic backtesting engine** — next-open execution, position sizing, fees + slippage in basis points
- **Risk management** — stop-loss, take-profit, max holding days per trade
- **Interactive Plotly charts** — candlestick with entry/exit markers, equity curve, drawdown area
- **Benchmark comparison** — compare strategy vs Buy & Hold vs any benchmark (SPY, QQQ…)
- **Performance metrics** — Total Return, CAGR, Max Drawdown, Sharpe Ratio, Win Rate, Exposure
- **Trade log + CSV export** — download every trade with entry/exit price, holding days, return %
- **Preset system** — save and load parameter configurations per session

---

## Live Data via EODHD API

This project uses [EODHD](https://eodhd.com/?via=kmg&ref1=Meneses&utm_source=medium&utm_medium=post&utm_campaign=build-a-professional-backtesting-dashboard-in-python-using-a-financial-data-api&utm_content=Meneses) to fetch daily OHLCV data for 70,000+ tickers across global exchanges (US, EU, Asia, Crypto).

> Get your free API key at [eodhd.com](https://eodhd.com/?via=kmg&ref1=Meneses&utm_source=medium&utm_medium=post&utm_campaign=build-a-professional-backtesting-dashboard-in-python-using-a-financial-data-api&utm_content=Meneses)

Supported symbol formats: `AAPL.US`, `TSLA.US`, `BTCUSD.CC`, `VOW.XETRA`

---

## Tech Stack

| Layer | Library |
|---|---|
| UI / App | Streamlit |
| Charts | Plotly |
| Data | Pandas, NumPy |
| API client | Requests |
| Data source | EODHD Financial API |

---

## Installation

```bash
# 1. Clone the repo
git clone https://github.com/Kevinelectronics/eodhd.git
cd eodhd

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API key
cp .env.example .env
# Edit .env and add your EODHD API key

# 4. Run the app
streamlit run app.py
```

---

## Configuration

Create a `.env` file in the project root:

```env
EODHD_API_KEY=your_api_key_here
```

Get your API key for free at [eodhd.com](https://eodhd.com/?via=kmg&ref1=Meneses&utm_source=medium&utm_medium=post&utm_campaign=build-a-professional-backtesting-dashboard-in-python-using-a-financial-data-api&utm_content=Meneses).

---

## Usage

1. Enter a **symbol** (e.g. `AAPL.US`, `SPY.US`)
2. Select a **date range** and **strategy**
3. Tune **risk management** parameters (stop-loss, take-profit, max holding days)
4. Set **fees and slippage** in basis points
5. Optionally add a **benchmark** symbol for comparison
6. Click **Run backtest**

---

## Strategy Reference

| Strategy | Entry signal | Exit signal |
|---|---|---|
| SMA Crossover | Fast SMA crosses above Slow SMA | Fast SMA crosses below Slow SMA |
| RSI Mean Reversion | RSI drops below buy threshold | RSI rises above sell threshold |
| Bollinger Mean Reversion | Price closes below lower band | Price closes above moving average |

---

## Requirements

```
streamlit>=1.35.0
pandas>=2.0.0
numpy>=1.26.0
requests>=2.31.0
plotly>=5.22.0
python-dotenv>=1.0.0
```

---

## License

MIT — free to use, modify, and distribute.
