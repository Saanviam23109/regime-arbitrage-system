import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import itertools
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from pykalman import KalmanFilter

# ══════════════════════════════════════════════════════════════════════
# MODULE 1 — DATA COLLECTION
# ══════════════════════════════════════════════════════════════════════

# Universe of 20 liquid US stocks across sectors
TICKERS = [
    "XOM", "CVX", "COP",           # Energy
    "JPM", "BAC", "GS", "MS",      # Finance
    "KO", "PEP", "MCD",            # Consumer
    "AAPL", "MSFT", "GOOG",        # Technology
    "JNJ", "PFE", "MRK",           # Healthcare
    "WMT", "TGT",                  # Retail
    "CAT", "HON"                   # Industrials
]

START = "2019-01-01"
END   = "2024-01-01"

print("═" * 60)
print("  REGIME-AWARE STATISTICAL ARBITRAGE SYSTEM")
print("═" * 60)
print(f"\n Downloading data for {len(TICKERS)} stocks...")

raw = yf.download(TICKERS, start=START, end=END)["Close"]
raw.dropna(axis=1, how="any")
prices = raw.dropna()

# Flatten column names if MultiIndex
prices.columns = [c[0] if isinstance(c, tuple) else c for c in prices.columns]
prices = prices[[t for t in TICKERS if t in prices.columns]]

print(f" Downloaded {len(prices)} trading days × {len(prices.columns)} stocks")
print(f"   Date range: {prices.index[0].date()} → {prices.index[-1].date()}")
print(f"\nSample data:")
print(prices.head(3).round(2))

# ══════════════════════════════════════════════════════════════════════
# MODULE 2 — PAIR SELECTION
# ══════════════════════════════════════════════════════════════════════

print("\n" + "═" * 60)
print("  MODULE 2 — PAIR SELECTION")
print("═" * 60)

def engle_granger_test(s1, s2, significance=0.05):
    """Test cointegration using Engle-Granger method"""
    score, pvalue, _ = coint(s1, s2)
    return pvalue < significance, pvalue

def johansen_test(s1, s2, significance=0.05):
    """Test cointegration using Johansen method"""
    try:
        df = pd.DataFrame({"s1": s1, "s2": s2})
        result = coint_johansen(df, det_order=0, k_ar_diff=1)
        # Check trace statistic against 95% critical value
        trace_stat = result.lr1[0]
        critical_value = result.cvt[0, 1]  # 95% critical value
        return trace_stat > critical_value
    except:
        return False

print("\n Scanning all pairs for cointegration...")
print("   Running Engle-Granger + Johansen tests...\n")

valid_pairs = []

for s1, s2 in itertools.combinations(prices.columns, 2):
    eg_pass, eg_pvalue = engle_granger_test(prices[s1], prices[s2])
    joh_pass = johansen_test(prices[s1], prices[s2])
    
    # Only keep pairs that pass BOTH tests — higher confidence
    if eg_pass and joh_pass:
        valid_pairs.append({
            "s1": s1,
            "s2": s2,
            "eg_pvalue": round(eg_pvalue, 4),
            "johansen": joh_pass
        })

pairs_df = pd.DataFrame(valid_pairs).sort_values("eg_pvalue")

print(f"✅ Found {len(pairs_df)} pairs passing both tests:\n")
print(pairs_df.to_string(index=False))

# Select top 3 pairs for trading
TOP_N = 3
top_pairs = pairs_df.head(TOP_N)
print(f"\n Top {TOP_N} pairs selected for trading:")
for _, row in top_pairs.iterrows():
    print(f"   {row['s1']} / {row['s2']} — EG p-value: {row['eg_pvalue']}")

    # ══════════════════════════════════════════════════════════════════════
# MODULE 3 — SIGNAL GENERATION
# ══════════════════════════════════════════════════════════════════════

print("\n" + "═" * 60)
print("  MODULE 3 — SIGNAL GENERATION")
print("═" * 60)

def kalman_hedge_ratio(s1, s2):
    """Estimate dynamic hedge ratio using Kalman Filter"""
    kf = KalmanFilter(
        transition_matrices=[1],
        observation_matrices=[[1]],
        initial_state_mean=1,
        initial_state_covariance=1,
        observation_covariance=1,
        transition_covariance=0.01
    )
    # Use s2 prices to estimate dynamic beta
    obs = (s1.values / s2.values).reshape(-1, 1)
    state_means, _ = kf.filter(obs)
    return pd.Series(state_means.flatten(), index=s1.index)

def compute_zscore(spread, window=60):
    """Compute rolling z-score of spread"""
    mean = spread.rolling(window).mean()
    std  = spread.rolling(window).std()
    return (spread - mean) / std

def calculate_half_life(spread):
    """
    Estimate half-life of mean reversion for a spread.
    Lower half-life = faster mean reversion.
    """
    spread = spread.dropna()
    lagged_spread = spread.shift(1).dropna()
    delta_spread = spread.diff().dropna()

    aligned = pd.concat([lagged_spread, delta_spread], axis=1).dropna()
    aligned.columns = ["lagged_spread", "delta_spread"]

    X = add_constant(aligned["lagged_spread"])
    y = aligned["delta_spread"]

    model = OLS(y, X).fit()
    beta = model.params["lagged_spread"]

    if beta >= 0:
        return np.inf  # no mean reversion
    return -np.log(2) / beta

def adf_stationarity_test(spread, significance=0.05):
    """
    Check whether spread is stationary using ADF test.
    """
    spread = spread.dropna()
    stat, pvalue, _, _, _, _ = adfuller(spread)
    return pvalue < significance, pvalue

def generate_signals(s1, s2, entry_z=2.0, exit_z=0.5, stop_z=3.5,
                     min_half_life=2, max_half_life=60):
    """
    Generate trading signals with:
    - dynamic hedge ratio
    - rolling z-score
    - ADF stationarity check
    - half-life filter
    """
    hedge_ratio = kalman_hedge_ratio(prices[s1], prices[s2])

    spread = prices[s1] - hedge_ratio * prices[s2]
    zscore = compute_zscore(spread)

    # ADF stationarity test
    adf_pass, adf_pvalue = adf_stationarity_test(spread)

    # Half-life calculation
    half_life = calculate_half_life(spread)
    half_life_pass = min_half_life <= half_life <= max_half_life

    signals = pd.DataFrame(index=prices.index)
    signals["s1_price"] = prices[s1]
    signals["s2_price"] = prices[s2]
    signals["hedge_ratio"] = hedge_ratio
    signals["spread"] = spread
    signals["zscore"] = zscore

    signals["adf_pass"] = adf_pass
    signals["adf_pvalue"] = adf_pvalue
    signals["half_life"] = half_life
    signals["half_life_pass"] = half_life_pass

    # Only allow trading if spread is stationary and half-life is reasonable
    tradable = adf_pass and half_life_pass

    signals["long_entry"] = (zscore < -entry_z) & tradable
    signals["short_entry"] = (zscore > entry_z) & tradable
    signals["exit"] = abs(zscore) < exit_z
    signals["stop_loss"] = abs(zscore) > stop_z

    return signals.dropna()

# Generate signals for all pairs
pair_signals = {}
for _, row in top_pairs.iterrows():
    pair = f"{row['s1']}/{row['s2']}"
    print(f"\n Generating signals for {pair}...")
    sig = generate_signals(row["s1"], row["s2"])
    pair_signals[pair] = sig

    adf_pass = sig["adf_pass"].iloc[0]
    adf_pvalue = sig["adf_pvalue"].iloc[0]
    half_life = sig["half_life"].iloc[0]
    half_life_pass = sig["half_life_pass"].iloc[0]

    print(f"   ADF Stationary: {adf_pass} (p-value = {adf_pvalue:.4f})")
    print(f"   Half-life:      {half_life:.2f} days")
    print(f"   Half-life pass: {half_life_pass}")
    print(f"   Long entries:   {sig['long_entry'].sum()}")
    print(f"   Short entries:  {sig['short_entry'].sum()}")
    print(f"   Exit signals:   {sig['exit'].sum()}")
    print(f"   Stop losses:    {sig['stop_loss'].sum()}")

    # ══════════════════════════════════════════════════════════════════════
# MODULE 4 — REGIME DETECTION & FILTER
# ══════════════════════════════════════════════════════════════════════

print("\n" + "═" * 60)
print("  MODULE 4 — REGIME DETECTION")
print("═" * 60)

def detect_regimes(prices, n_regimes=3):
    """Detect market regimes using K-Means clustering"""
    # Use S&P 500 as market proxy
    print("\n Downloading S&P 500 for regime detection...")
    spy = yf.download("^GSPC", start=START, end=END)["Close"]
    spy.columns = [c[0] if isinstance(c, tuple) else c for c in spy.columns] if isinstance(spy.columns, pd.MultiIndex) else spy.columns
    spy = spy.squeeze()
    spy = spy.reindex(prices.index).ffill()

    # Engineer features
    df = pd.DataFrame(index=prices.index)
    df["returns"]    = spy.pct_change()
    df["volatility"] = df["returns"].rolling(20).std()
    df["momentum"]   = spy.pct_change(20)
    df["trend"]      = spy / spy.rolling(50).mean()
    df.dropna(inplace=True)

    # Scale and cluster
    scaler = StandardScaler()
    X = scaler.fit_transform(df[["volatility", "momentum", "trend"]])
    kmeans = KMeans(n_clusters=n_regimes, random_state=42, n_init=10)
    df["regime"] = kmeans.fit_predict(X)

    # Label regimes by momentum
    regime_momentum = df.groupby("regime")["momentum"].mean().sort_values()
    label_map = {
        regime_momentum.index[0]: "Bear",
        regime_momentum.index[1]: "Volatile",
        regime_momentum.index[2]: "Bull"
    }
    df["regime_label"] = df["regime"].map(label_map)

    return df[["regime_label"]]

regimes = detect_regimes(prices)

# Print regime summary
print("\n Regime Distribution:")
print(regimes["regime_label"].value_counts())

# Filter signals — only trade in Volatile regime
print("\n Applying regime filter (trade only in Volatile regime)...")
for pair in pair_signals:
    before = pair_signals[pair]["long_entry"].sum() + pair_signals[pair]["short_entry"].sum()
    
    # Align regime labels with signals
    pair_signals[pair] = pair_signals[pair].join(regimes, how="left")
    pair_signals[pair]["regime_label"].fillna("Bull", inplace=True)
    
    # Only allow trades in Volatile regime
    pair_signals[pair]["regime_filter"] = pair_signals[pair]["regime_label"] == "Volatile"
    pair_signals[pair]["long_entry"]  = pair_signals[pair]["long_entry"]  & pair_signals[pair]["regime_filter"]
    pair_signals[pair]["short_entry"] = pair_signals[pair]["short_entry"] & pair_signals[pair]["regime_filter"]
    
    after = pair_signals[pair]["long_entry"].sum() + pair_signals[pair]["short_entry"].sum()
    print(f"\n   {pair}:")
    print(f"   Signals before filter: {before}")
    print(f"   Signals after filter:  {after}")
    print(f"   Filtered out:          {before - after} trades in non-volatile regimes")

    # ══════════════════════════════════════════════════════════════════════
# MODULE 5 — BACKTESTING ENGINE
# ══════════════════════════════════════════════════════════════════════

print("\n" + "═" * 60)
print("  MODULE 5 — BACKTESTING ENGINE")
print("═" * 60)

def backtest_pair(signals, pair_name, initial_capital=10000, transaction_cost_rate=0.001):
    """
    Backtest a pair trading strategy with:
    - position sizing
    - stop-loss logic
    - transaction costs
    """
    capital = initial_capital
    position = 0  # 1 = long spread, -1 = short spread, 0 = flat
    portfolio_values = []
    trade_log = []
    entry_price = None

    for i in range(len(signals)):
        row = signals.iloc[i]

        # Risk 2% of capital per trade
        position_size = capital * 0.02

        # Entry logic
        if position == 0:
            if row["long_entry"]:
                entry_cost = position_size * transaction_cost_rate
                capital -= entry_cost

                position = 1
                entry_price = row["spread"]

                trade_log.append({
                    "date": signals.index[i],
                    "action": "LONG",
                    "zscore": round(row["zscore"], 2),
                    "regime": row["regime_label"],
                    "cost": round(entry_cost, 2)
                })

            elif row["short_entry"]:
                entry_cost = position_size * transaction_cost_rate
                capital -= entry_cost

                position = -1
                entry_price = row["spread"]

                trade_log.append({
                    "date": signals.index[i],
                    "action": "SHORT",
                    "zscore": round(row["zscore"], 2),
                    "regime": row["regime_label"],
                    "cost": round(entry_cost, 2)
                })

        # Exit logic
        elif position != 0:
            if row["exit"] or row["stop_loss"]:
                exit_type = "STOP" if row["stop_loss"] else "EXIT"

                gross_pnl = position * (row["spread"] - entry_price) * position_size
                exit_cost = position_size * transaction_cost_rate
                net_pnl = gross_pnl - exit_cost
                capital += net_pnl

                trade_log.append({
                    "date": signals.index[i],
                    "action": exit_type,
                    "zscore": round(row["zscore"], 2),
                    "gross_pnl": round(gross_pnl, 2),
                    "cost": round(exit_cost, 2),
                    "net_pnl": round(net_pnl, 2),
                    "regime": row["regime_label"]
                })

                position = 0
                entry_price = None

        # Portfolio tracking
        if position != 0 and entry_price is not None:
            unrealized = position * (row["spread"] - entry_price) * position_size
            portfolio_values.append(capital + unrealized)
        else:
            portfolio_values.append(capital)

    signals = signals.copy()
    signals["portfolio_value"] = portfolio_values
    signals["portfolio_value"] = signals["portfolio_value"].fillna(initial_capital)

    trade_df = pd.DataFrame(trade_log)

    return signals, trade_df, capital

# Run backtest for all pairs
backtest_results = {}
print()
for pair, signals in pair_signals.items():
    signals, trades, final_capital = backtest_pair(signals, pair)
    backtest_results[pair] = {
        "signals": signals,
        "trades": trades,
        "final_capital": final_capital
    }

    total_return = (final_capital - 10000) / 10000 * 100
    n_trades = len(trades[trades["action"].isin(["LONG", "SHORT"])]) if len(trades) > 0 else 0
    total_cost = trades["cost"].sum() if "cost" in trades.columns and len(trades) > 0 else 0

    print(f" {pair}:")
    print(f"   Initial Capital:   $10,000")
    print(f"   Final Capital:     ${final_capital:,.2f}")
    print(f"   Total Return:      {total_return:.2f}%")
    print(f"   Number of Trades:  {n_trades}")
    print(f"   Transaction Costs: ${total_cost:,.2f}")

    # ══════════════════════════════════════════════════════════════════════
# MODULE 6 — PERFORMANCE ANALYTICS & VISUALIZATION
# ══════════════════════════════════════════════════════════════════════

print("\n" + "═" * 60)
print("  MODULE 6 — PERFORMANCE ANALYTICS")
print("═" * 60)

def calculate_metrics(signals, initial_capital=10000):
    """Calculate Sharpe ratio, max drawdown, and other metrics"""
    portfolio = signals["portfolio_value"]
    
    # Daily returns
    daily_returns = portfolio.pct_change().dropna()
    
    # Sharpe Ratio (annualized, risk-free rate 4%)
    risk_free = 0.04 / 252
    excess_returns = daily_returns - risk_free
    sharpe = np.sqrt(252) * excess_returns.mean() / excess_returns.std()
    
    # Maximum Drawdown
    rolling_max = portfolio.cummax()
    drawdown = (portfolio - rolling_max) / rolling_max
    max_drawdown = drawdown.min()
    
    # Win rate
    total_return = (portfolio.iloc[-1] - initial_capital) / initial_capital * 100
    
    # Calmar Ratio
    annual_return = total_return / 5  # 5 year period
    calmar = annual_return / abs(max_drawdown * 100) if max_drawdown != 0 else 0
    
    return {
        "Total Return (%)":     round(total_return, 2),
        "Annual Return (%)":    round(annual_return, 2),
        "Sharpe Ratio":         round(sharpe, 2),
        "Max Drawdown (%)":     round(max_drawdown * 100, 2),
        "Calmar Ratio":         round(calmar, 2),
        "Final Capital ($)":    round(portfolio.iloc[-1], 2)
    }

# Print metrics for all pairs
print()
all_metrics = {}
for pair, result in backtest_results.items():
    metrics = calculate_metrics(result["signals"])
    all_metrics[pair] = metrics
    print(f" {pair} Performance Metrics:")
    for k, v in metrics.items():
        print(f"   {k:<25} {v}")
    print()

# ── Visualization ─────────────────────────────────────────────────────
print(" Generating visualizations...")

fig = plt.figure(figsize=(18, 14))
fig.suptitle("Regime-Aware Statistical Arbitrage System — Performance Report",
             fontsize=14, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.4, wspace=0.3)

colors = ["royalblue", "darkorange"]
regime_colors = {"Bull": "green", "Bear": "red", "Volatile": "orange"}

for idx, (pair, result) in enumerate(backtest_results.items()):
    signals = result["signals"]
    color = colors[idx]

    # ── Row 1: Portfolio Value ────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, idx])
    ax1.plot(signals["portfolio_value"], color=color, linewidth=1.5)
    ax1.axhline(10000, color="gray", linestyle="--", linewidth=1)
    ax1.fill_between(signals.index, 10000, signals["portfolio_value"],
                     where=signals["portfolio_value"] >= 10000,
                     alpha=0.1, color="green")
    ax1.fill_between(signals.index, 10000, signals["portfolio_value"],
                     where=signals["portfolio_value"] < 10000,
                     alpha=0.1, color="red")
    ax1.set_title(f"{pair} — Portfolio Value", fontweight="bold")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.grid(alpha=0.3)

    # ── Row 2: Z-Score with signals ───────────────────────────────────
    ax2 = fig.add_subplot(gs[1, idx])
    ax2.plot(signals["zscore"], color="purple", linewidth=0.8, alpha=0.7)
    ax2.axhline(2,    color="red",   linestyle="--", linewidth=1, label="Entry (+2)")
    ax2.axhline(-2,   color="green", linestyle="--", linewidth=1, label="Entry (-2)")
    ax2.axhline(0.5,  color="gray",  linestyle=":",  linewidth=0.8)
    ax2.axhline(-0.5, color="gray",  linestyle=":",  linewidth=0.8, label="Exit (±0.5)")
    ax2.axhline(3.5,  color="darkred", linestyle="-.", linewidth=1, label="Stop (±3.5)")
    ax2.axhline(-3.5, color="darkred", linestyle="-.", linewidth=1)

    # Color background by regime
    for i in range(len(signals) - 1):
        regime = signals["regime_label"].iloc[i]
        ax2.axvspan(signals.index[i], signals.index[i+1],
                   alpha=0.05, color=regime_colors.get(regime, "gray"))

    # Plot entry signals
    long_signals = signals[signals["long_entry"]]
    short_signals = signals[signals["short_entry"]]
    ax2.scatter(long_signals.index, long_signals["zscore"],
               color="green", marker="^", s=60, zorder=5, label="Long")
    ax2.scatter(short_signals.index, short_signals["zscore"],
               color="red", marker="v", s=60, zorder=5, label="Short")

    ax2.set_title(f"{pair} — Z-Score & Trading Signals", fontweight="bold")
    ax2.set_ylabel("Z-Score")
    ax2.legend(fontsize=7, loc="upper right")
    ax2.grid(alpha=0.3)

# ── Row 3: Metrics comparison bar chart ──────────────────────────────
ax3 = fig.add_subplot(gs[2, :])
metrics_comparison = pd.DataFrame(all_metrics).T
metrics_to_plot = ["Total Return (%)", "Sharpe Ratio", "Max Drawdown (%)"]
x = np.arange(len(metrics_to_plot))
width = 0.35

for i, (pair, color) in enumerate(zip(backtest_results.keys(), colors)):
    values = [all_metrics[pair][m] for m in metrics_to_plot]
    bars = ax3.bar(x + i * width, values, width, label=pair,
                  color=color, alpha=0.8, edgecolor="black")
    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                f"{val}", ha="center", fontsize=9, fontweight="bold")

ax3.set_title("Performance Metrics Comparison", fontweight="bold")
ax3.set_xticks(x + width/2)
ax3.set_xticklabels(metrics_to_plot)
ax3.legend()
ax3.grid(alpha=0.3, axis="y")

plt.savefig("performance_report.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n Performance report saved as performance_report.png")

# ── Final Summary ─────────────────────────────────────────────────────
print("\n" + "═" * 60)
print("  SYSTEM SUMMARY")
print("═" * 60)
print(f"\n  Universe:        {len(TICKERS)} stocks")
print(f"  Valid pairs:     {len(pairs_df)} (passed EG + Johansen)")
print(f"  Date range:      {START} → {END}")
print(f"  Regime filter:   Trade only in Volatile regime")
print(f"\n  {'Pair':<12} {'Return':>10} {'Sharpe':>10} {'Drawdown':>12}")
print(f"  {'─'*44}")
for pair, metrics in all_metrics.items():
    print(f"  {pair:<12} "
          f"{metrics['Total Return (%)']:>9}% "
          f"{metrics['Sharpe Ratio']:>10} "
          f"{metrics['Max Drawdown (%)']:>11}%")
print("\n" + "═" * 60)