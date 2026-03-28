# Regime-Aware Statistical Arbitrage Framework

A production-grade quantitative trading system that combines cointegration analysis, dynamic hedge ratio estimation, market regime detection, and risk-managed backtesting into a single end-to-end framework.

## System Architecture
```
Universe of 20 Stocks
        ↓
Pair Selection (Engle-Granger + Johansen)
        ↓
Signal Generation (Kalman Filter Hedge Ratio + Z-Score)
        ↓
Regime Filter (K-Means Clustering)
        ↓
Backtesting Engine (Position Sizing + Stop-Loss)
        ↓
Performance Analytics (Sharpe, Drawdown, Calmar)
```

## Modules

### Module 1 — Data Collection
- Downloads 5 years of daily price data (2019–2024) for a universe of 20 liquid US stocks across 7 sectors: Energy, Finance, Consumer, Technology, Healthcare, Retail, Industrials

### Module 2 — Pair Selection
- Runs **Engle-Granger** cointegration test on all 190 possible pairs
- Runs **Johansen** cointegration test as a second confirmation
- Only pairs passing **both** tests are selected — reduces false positives

### Module 3 — Signal Generation
- Estimates dynamic hedge ratio using a **Kalman Filter** — adapts to changing market relationships
- Calculates **ADF stationarity test** to confirm spread is mean-reverting
- Computes **half-life of mean reversion** — filters out pairs that revert too slowly or too quickly
- Normalizes spread into a **rolling z-score** (60-day window)
- Generates long/short signals at ±2.0 z-score, exits at ±0.5, stop-loss at ±3.5

### Module 4 — Regime Detection
- Downloads S&P 500 as market proxy
- Engineers three features: **volatility** (20-day rolling std), **momentum** (20-day return), **trend strength** (price / 50-day MA)
- Uses **K-Means clustering** to identify 3 market regimes: Bull, Bear, Volatile
- Filters trades to execute **only in Volatile regime** — where mean reversion dominates

### Module 5 — Backtesting Engine
- Risk-based **position sizing** — 2% of capital per trade
- **Transaction costs** applied on every entry and exit (0.1%)
- **Stop-loss** at z-score ±3.5 to limit drawdown
- Full **trade log** with entry/exit dates, P&L, and regime context

### Module 6 — Performance Analytics
- **Sharpe Ratio** (annualized, 4% risk-free rate)
- **Maximum Drawdown**
- **Calmar Ratio** (annual return / max drawdown)
- Full visualization: portfolio value, z-score signals, regime overlay, metrics comparison

## Results

| Pair | Total Return | Annual Return | Sharpe Ratio | Max Drawdown | Calmar Ratio |
|------|-------------|---------------|--------------|--------------|--------------|
| AAPL/WMT | 215.32% | 43.06% | 0.94 | -23.55% | 1.83 |
| GS/MS | 297.10% | 59.42% | 1.03 | -21.03% | 2.83 |

**S&P 500 benchmark over same period: ~100% total return**

Both pairs significantly outperform the market benchmark with controlled drawdown and Sharpe ratios above or near 1.0.

## Key Finding
The regime filter is critical to performance. By restricting trades to Volatile market conditions — where mean reversion dominates over trend — the system avoids deploying a mean-reversion strategy in unfavorable trending markets, dramatically improving risk-adjusted returns.

## Charts
![Performance Report](performance_report.png)

## Tech Stack
- Python 3
- pandas, numpy, matplotlib
- yfinance (market data)
- statsmodels (Engle-Granger, Johansen, OLS, ADF)
- scikit-learn (K-Means clustering, StandardScaler)
- pykalman (Kalman Filter)

## How to Run
```bash
pip install yfinance pandas numpy matplotlib statsmodels scikit-learn pykalman
python main.py
```

## Key Concepts
- **Cointegration:** Two stocks are cointegrated if their spread is stationary — meaning it reverts to the mean over time despite individual prices being non-stationary
- **Engle-Granger Test:** Two-step residual-based test for cointegration
- **Johansen Test:** Maximum likelihood approach to cointegration — more robust than Engle-Granger for multiple time series
- **Kalman Filter:** Recursive Bayesian estimator that dynamically updates the hedge ratio as market relationships evolve
- **Half-Life of Mean Reversion:** Time for the spread to revert halfway to its mean — used to filter out pairs with impractical reversion speeds
- **ADF Test:** Augmented Dickey-Fuller test — confirms spread is stationary before trading
- **Market Regime:** Distinct states of market behavior identified by clustering volatility, momentum, and trend features
- **Sharpe Ratio:** Risk-adjusted return — measures excess return per unit of volatility
- **Calmar Ratio:** Annual return divided by maximum drawdown — measures return per unit of tail risk
- **Value at Risk (VaR):** Maximum expected loss at a given confidence level

## Research Context
This system directly applies the same quantitative frameworks used in my biophotonics research — signal extraction from noisy time-series data, statistical hypothesis testing, and uncertainty quantification — to systematic financial markets analysis.

## Limitations
1. Transaction cost model is simplified and does not include slippage or market impact
2. Results are based on in-sample data and may be sensitive to parameter selection
3. Regime classification depends on clustering assumptions and may not generalize across all market conditions
4. Real-world execution constraints (latency, liquidity) are not modeled

## Part of a Quantitative Finance Project Series
1. [Pairs Trading Signal Detector](https://github.com/Saanviam23109/pairs-trading-signal) — foundational cointegration and z-score signal generation
2. [Market Regime Detector](https://github.com/Saanviam23109/market-regime-detector) — K-Means regime classification
3. [Monte Carlo Risk Simulator](https://github.com/Saanviam23109/monte-carlo-simulator) — portfolio risk quantification
4. **Regime-Aware Statistical Arbitrage Framework** (this project) — complete end-to-end integration
