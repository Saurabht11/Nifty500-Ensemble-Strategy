#!/usr/bin/env python3
"""Generate publication-quality PNG plots for the ensemble strategy backtest."""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from pathlib import Path
from datetime import timedelta

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FAFBFC",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.6,
    "savefig.dpi": 180,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.2,
})

# Colors
C_PORT = "#2962FF"
C_BENCH = "#FF6D00"
C_GREEN = "#00C853"
C_RED = "#E53935"
C_GREY = "#90A4AE"
C_VP = "#7C4DFF"
C_TEAL = "#00BFA5"
C_AMBER = "#FFB300"

RESULTS = Path("ensemble_results")
PLOTS = RESULTS / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

# ── Load Data ───────────────────────────────────────────────────────────────
history = pd.read_csv(RESULTS / "full_portfolio_history.csv", parse_dates=["date"]).set_index("date")
trades = pd.read_csv(RESULTS / "full_trades.csv", parse_dates=["date"])
signals = pd.read_csv(RESULTS / "full_signals.csv", parse_dates=["date"])
metrics = pd.read_csv(RESULTS / "full_metrics.csv").iloc[0]
sym_summary = pd.read_csv(RESULTS / "full_symbol_summary.csv")

equity = history["equity"]
initial = equity.iloc[0]
port_ret = equity.pct_change().fillna(0)
cum_ret = (1 + port_ret).cumprod()

pivot_close = signals.pivot_table(index="date", columns="symbol", values="close")
bench_ret = pivot_close.pct_change().mean(axis=1).fillna(0)
bench_ret = bench_ret.reindex(equity.index).fillna(0)
bench_cum = (1 + bench_ret).cumprod()

running_max = equity.cummax()
drawdown = (equity - running_max) / running_max

buys = trades[trades["action"] == "BUY"]
sells = trades[trades["action"] == "SELL"]
closed = sells[sells["realized_pnl"] != 0].copy() if not sells.empty else pd.DataFrame()

daily_sig = signals.groupby("date").agg(
    buy_count=("final_signal", lambda s: (s >= 0.5).sum()),
    sell_count=("final_signal", lambda s: (s <= -0.5).sum()),
    avg_consensus=("consensus_score", "mean"),
    avg_fundamental=("fundamental_score", "mean"),
)
vp_daily = signals.groupby("date")["volume_price_signal"].agg(
    vp_buy=lambda s: (s > 0).sum(),
    vp_sell=lambda s: (s < 0).sum(),
    vp_hold=lambda s: (s == 0).sum(),
)

rolling_sharpe = (
    port_ret.rolling(20, min_periods=10).mean()
    / port_ret.rolling(20, min_periods=10).std()
) * np.sqrt(252)

ok_summary = sym_summary[sym_summary["status"] == "ok"]

def save(fig, name):
    fig.savefig(PLOTS / name)
    plt.close(fig)
    print(f"  ✓ {name}")

print("Generating plots...")

# ═══════════════════════════════════════════════════════════════════════════
# 1. EQUITY CURVE  vs BENCHMARK
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(equity.index, equity / 1000, color=C_PORT, linewidth=2.2, label="Portfolio", zorder=3)
ax.plot(bench_cum.index, bench_cum * initial / 1000, color=C_BENCH, linewidth=1.8,
        linestyle="--", label="Benchmark (EW Nifty500)", zorder=2)
ax.axhline(initial / 1000, color=C_GREY, linewidth=0.8, linestyle=":", alpha=0.6)
if not buys.empty:
    bx = buys["date"].values
    by = [equity.asof(d) / 1000 for d in buys["date"]]
    ax.scatter(bx, by, marker="^", s=50, color=C_GREEN, edgecolors="white",
               linewidths=0.6, zorder=4, label="Buy")
if not sells.empty:
    sx = sells["date"].values
    sy = [equity.asof(d) / 1000 for d in sells["date"]]
    ax.scatter(sx, sy, marker="v", s=50, color=C_RED, edgecolors="white",
               linewidths=0.6, zorder=4, label="Sell")
ax.fill_between(equity.index, equity / 1000, initial / 1000,
                where=equity >= initial, color=C_GREEN, alpha=0.08)
ax.fill_between(equity.index, equity / 1000, initial / 1000,
                where=equity < initial, color=C_RED, alpha=0.08)
ax.set_title("Portfolio Equity vs Benchmark")
ax.set_ylabel("Value (₹ '000)")
ax.legend(loc="upper left", framealpha=0.9, fontsize=10)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f"))
# Add annotation for final values
final_port = equity.iloc[-1]
final_bench = bench_cum.iloc[-1] * initial
ax.annotate(f"₹{final_port:,.0f} ({(final_port/initial-1):+.1%})",
            xy=(equity.index[-1], final_port/1000), fontsize=9, color=C_PORT,
            ha="right", va="bottom", fontweight="bold")
save(fig, "equity_curve.png")

# ═══════════════════════════════════════════════════════════════════════════
# 2. CUMULATIVE ALPHA
# ═══════════════════════════════════════════════════════════════════════════
alpha_cum = (cum_ret - bench_cum.reindex(cum_ret.index, method="ffill").fillna(1)) * 100
fig, ax = plt.subplots(figsize=(12, 4))
ax.fill_between(alpha_cum.index, alpha_cum, 0,
                where=alpha_cum >= 0, color=C_GREEN, alpha=0.25)
ax.fill_between(alpha_cum.index, alpha_cum, 0,
                where=alpha_cum < 0, color=C_RED, alpha=0.25)
ax.plot(alpha_cum.index, alpha_cum, color=C_PORT, linewidth=1.8)
ax.axhline(0, color=C_GREY, linewidth=0.8)
ax.set_title("Cumulative Alpha vs Benchmark")
ax.set_ylabel("Alpha (%)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.annotate(f"{alpha_cum.iloc[-1]:+.1f}%", xy=(alpha_cum.index[-1], alpha_cum.iloc[-1]),
            fontsize=11, color=C_PORT, fontweight="bold", ha="right")
save(fig, "cumulative_alpha.png")

# ═══════════════════════════════════════════════════════════════════════════
# 3. DRAWDOWN
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.fill_between(drawdown.index, drawdown * 100, 0, color=C_RED, alpha=0.3)
ax.plot(drawdown.index, drawdown * 100, color=C_RED, linewidth=1.3)
ax.set_title("Drawdown from Peak")
ax.set_ylabel("Drawdown (%)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
# Annotate max drawdown
idx_max_dd = drawdown.idxmin()
ax.annotate(f"Max DD: {drawdown.min():.1%}",
            xy=(idx_max_dd, drawdown.min() * 100),
            xytext=(idx_max_dd + timedelta(days=10), drawdown.min() * 100 + 2),
            arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2),
            fontsize=10, color=C_RED, fontweight="bold")
save(fig, "drawdown.png")

# ═══════════════════════════════════════════════════════════════════════════
# 4. DAILY RETURNS HISTOGRAM
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4.5))
pr = port_ret.values * 100
colors = [C_GREEN if x >= 0 else C_RED for x in np.histogram_bin_edges(pr, bins=35)[:-1]]
n, bins, patches = ax.hist(pr, bins=35, color=C_PORT, alpha=0.7, edgecolor="white", linewidth=0.5)
for patch, left in zip(patches, bins[:-1]):
    patch.set_facecolor(C_GREEN if left >= 0 else C_RED)
    patch.set_alpha(0.65)
ax.axvline(np.mean(pr), color=C_PORT, linewidth=2, linestyle="--",
           label=f"Mean: {np.mean(pr):.3f}%")
ax.axvline(0, color=C_GREY, linewidth=0.8, linestyle=":")
ax.set_title("Daily Returns Distribution")
ax.set_xlabel("Daily Return (%)")
ax.set_ylabel("Frequency")
ax.legend(fontsize=10)
save(fig, "returns_distribution.png")

# ═══════════════════════════════════════════════════════════════════════════
# 5. ROLLING SHARPE
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(rolling_sharpe.index, rolling_sharpe, color=C_PORT, linewidth=1.8)
ax.fill_between(rolling_sharpe.index, rolling_sharpe, 0,
                where=rolling_sharpe >= 0, color=C_GREEN, alpha=0.15)
ax.fill_between(rolling_sharpe.index, rolling_sharpe, 0,
                where=rolling_sharpe < 0, color=C_RED, alpha=0.15)
ax.axhline(0, color=C_GREY, linewidth=0.8)
ax.axhline(float(metrics["sharpe"]), color=C_TEAL, linewidth=1.5, linestyle="--",
           label=f"Overall Sharpe: {float(metrics['sharpe']):.2f}")
ax.set_title("Rolling 20-Day Sharpe Ratio")
ax.set_ylabel("Sharpe Ratio")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.legend(fontsize=10, loc="upper left")
save(fig, "rolling_sharpe.png")

# ═══════════════════════════════════════════════════════════════════════════
# 6. POSITIONS & CASH
# ═══════════════════════════════════════════════════════════════════════════
fig, ax1 = plt.subplots(figsize=(12, 4))
ax1.bar(history.index, history["positions"], color=C_PORT, alpha=0.5, width=1.2, label="Positions")
ax1.set_ylabel("# Active Positions", color=C_PORT)
ax1.tick_params(axis="y", labelcolor=C_PORT)
ax2 = ax1.twinx()
ax2.plot(history.index, history["cash"] / 1000, color=C_BENCH, linewidth=1.8, label="Cash")
ax2.set_ylabel("Cash (₹ '000)", color=C_BENCH)
ax2.tick_params(axis="y", labelcolor=C_BENCH)
ax1.set_title("Active Positions & Cash Balance")
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=10)
save(fig, "positions_cash.png")

# ═══════════════════════════════════════════════════════════════════════════
# 7. TRADE PnL WATERFALL
# ═══════════════════════════════════════════════════════════════════════════
if not closed.empty:
    fig, ax = plt.subplots(figsize=(12, 4.5))
    colors7 = [C_GREEN if p > 0 else C_RED for p in closed["realized_pnl"]]
    bars = ax.bar(range(len(closed)), closed["realized_pnl"], color=colors7, alpha=0.8,
                  edgecolor="white", linewidth=0.5)
    # Label top 5 biggest wins/losses
    sorted_idx = closed["realized_pnl"].abs().nlargest(8).index
    for i, idx in enumerate(sorted_idx):
        pos = closed.index.get_loc(idx)
        row = closed.loc[idx]
        ax.annotate(f"{row['symbol']}\n{row['pnl_pct']:.0%}",
                    xy=(pos, row["realized_pnl"]),
                    fontsize=7.5, ha="center",
                    va="bottom" if row["realized_pnl"] > 0 else "top",
                    color=C_GREEN if row["realized_pnl"] > 0 else C_RED,
                    fontweight="bold")
    ax.axhline(0, color=C_GREY, linewidth=0.8)
    ax.set_title("Closed Trade P&L")
    ax.set_xlabel("Trade #")
    ax.set_ylabel("Realized P&L (₹)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{x:,.0f}"))
    wins = (closed["realized_pnl"] > 0).sum()
    losses = (closed["realized_pnl"] <= 0).sum()
    ax.text(0.98, 0.95, f"Wins: {wins}  Losses: {losses}  Win Rate: {wins/(wins+losses):.0%}",
            transform=ax.transAxes, ha="right", va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=C_GREY, alpha=0.9))
    save(fig, "trade_pnl.png")

# ═══════════════════════════════════════════════════════════════════════════
# 8. SIGNAL DISTRIBUTION (BUY vs SELL counts per day)
# ═══════════════════════════════════════════════════════════════════════════
fig, ax1 = plt.subplots(figsize=(12, 4))
ax1.bar(daily_sig.index, daily_sig["buy_count"], color=C_GREEN, alpha=0.6, width=1.2, label="Buy Signals")
ax1.bar(daily_sig.index, -daily_sig["sell_count"], color=C_RED, alpha=0.6, width=1.2, label="Sell Signals")
ax1.axhline(0, color=C_GREY, linewidth=0.8)
ax1.set_ylabel("Signal Count")
ax2 = ax1.twinx()
ax2.plot(daily_sig.index, daily_sig["avg_consensus"], color=C_PORT, linewidth=1.5,
         linestyle="--", label="Avg Consensus")
ax2.set_ylabel("Avg Consensus", color=C_PORT)
ax2.tick_params(axis="y", labelcolor=C_PORT)
ax1.set_title("Daily Signal Distribution")
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)
save(fig, "signal_distribution.png")

# ═══════════════════════════════════════════════════════════════════════════
# 9. VOLUME-PRICE SIGNAL DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(12, 4))
ax.fill_between(vp_daily.index, vp_daily["vp_buy"], 0, color=C_GREEN, alpha=0.3, label="Accumulation (VP Buy)")
ax.plot(vp_daily.index, vp_daily["vp_buy"], color=C_GREEN, linewidth=1.3)
ax.fill_between(vp_daily.index, -vp_daily["vp_sell"], 0, color=C_RED, alpha=0.3, label="Distribution (VP Sell)")
ax.plot(vp_daily.index, -vp_daily["vp_sell"], color=C_RED, linewidth=1.3)
ax.axhline(0, color=C_GREY, linewidth=0.8)
ax.set_title("Volume-Price Signal: Accumulation vs Distribution")
ax.set_ylabel("# Symbols (sell shown negative)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
ax.legend(fontsize=10, loc="upper left")
save(fig, "volume_price_signal.png")

# ═══════════════════════════════════════════════════════════════════════════
# 10. FUNDAMENTAL SCORE vs PREDICTED RETURN SCATTER (latest day)
# ═══════════════════════════════════════════════════════════════════════════
latest_day = signals["date"].max()
latest = signals[signals["date"] == latest_day].copy()
fig, ax = plt.subplots(figsize=(9, 6))
scatter = ax.scatter(
    latest["fundamental_score"], latest["predicted_return"] * 100,
    c=latest["final_signal"], cmap="RdYlGn", vmin=-1.25, vmax=1.25,
    s=25, alpha=0.7, edgecolors="white", linewidths=0.3,
)
plt.colorbar(scatter, ax=ax, label="Final Signal", shrink=0.8)
# Label top buys
top_buys = latest.nlargest(6, "final_signal")
for _, r in top_buys.iterrows():
    ax.annotate(r["symbol"], (r["fundamental_score"], r["predicted_return"] * 100),
                fontsize=7, color=C_PORT, fontweight="bold",
                xytext=(5, 5), textcoords="offset points")
ax.axhline(0, color=C_GREY, linewidth=0.6, linestyle=":")
ax.axvline(0.5, color=C_GREY, linewidth=0.6, linestyle=":")
ax.set_title(f"Fundamental Score vs Predicted Return ({latest_day.strftime('%d %b %Y')})")
ax.set_xlabel("Fundamental Score")
ax.set_ylabel("Predicted Next-Day Return (%)")
save(fig, "fundamental_vs_return.png")

# ═══════════════════════════════════════════════════════════════════════════
# 11. UPDATED: FEATURE FREQUENCY (better styling)
# ═══════════════════════════════════════════════════════════════════════════
feat_counts = {}
for feats in ok_summary["selected_features"].dropna():
    for f in str(feats).split(";"):
        f = f.strip()
        if f:
            feat_counts[f] = feat_counts.get(f, 0) + 1
feat_df = pd.Series(feat_counts).sort_values(ascending=True).tail(9)
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(feat_df.index, feat_df.values, color=C_PORT, alpha=0.8, edgecolor="white", height=0.6)
for bar, val in zip(bars, feat_df.values):
    ax.text(val + 2, bar.get_y() + bar.get_height()/2, str(val),
            va="center", fontsize=10, fontweight="bold", color=C_PORT)
ax.set_title("Technical Feature Selection Frequency")
ax.set_xlabel("# Stocks Using Feature")
save(fig, "feature_frequency.png")

# ═══════════════════════════════════════════════════════════════════════════
# 12. UPDATED: FEATURE COUNT DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4.5))
counts = ok_summary["selected_feature_count"].dropna().astype(int)
vc = counts.value_counts().sort_index()
bars = ax.bar(vc.index, vc.values, color=C_TEAL, alpha=0.75, edgecolor="white", width=0.7)
for bar, val in zip(bars, vc.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 2, str(val),
            ha="center", fontsize=10, fontweight="bold", color=C_TEAL)
ax.set_title("Selected Feature Count Per Stock")
ax.set_xlabel("Number of Features Selected")
ax.set_ylabel("# Stocks")
save(fig, "feature_count_distribution.png")

# ═══════════════════════════════════════════════════════════════════════════
# 13. UPDATED: TECHNICAL ALPHA DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4.5))
alphas = ok_summary["technical_alpha"].dropna() * 100
ax.hist(alphas, bins=25, color=C_AMBER, alpha=0.75, edgecolor="white", linewidth=0.5)
ax.axvline(alphas.mean(), color=C_PORT, linewidth=2, linestyle="--",
           label=f"Mean: {alphas.mean():.3f}%")
ax.set_title("Technical LASSO Alpha Distribution")
ax.set_xlabel("Alpha (%)")
ax.set_ylabel("# Stocks")
ax.legend(fontsize=10)
save(fig, "technical_alpha_distribution.png")

# ═══════════════════════════════════════════════════════════════════════════
# 14. UPDATED: FEATURE SELECTION METHOD
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(6, 4.5))
method_counts = ok_summary["feature_selection_method"].value_counts()
wedges, texts, autotexts = ax.pie(
    method_counts.values, labels=method_counts.index,
    autopct="%1.0f%%", startangle=90,
    colors=[C_VP, C_TEAL, C_AMBER, C_PORT][:len(method_counts)],
    textprops={"fontsize": 11},
    wedgeprops={"edgecolor": "white", "linewidth": 2},
)
for t in autotexts:
    t.set_fontweight("bold")
    t.set_color("white")
ax.set_title("Feature Selection Method Breakdown")
save(fig, "feature_selection_methods.png")

# ═══════════════════════════════════════════════════════════════════════════
# 15. FUNDAMENTAL SCORE DISTRIBUTION
# ═══════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(8, 4.5))
fund_scores = ok_summary["fundamental_score"].dropna()
ax.hist(fund_scores, bins=30, color=C_VP, alpha=0.7, edgecolor="white", linewidth=0.5)
ax.axvline(fund_scores.mean(), color=C_PORT, linewidth=2, linestyle="--",
           label=f"Mean: {fund_scores.mean():.3f}")
ax.axvline(0.5, color=C_GREY, linewidth=1, linestyle=":", label="Neutral (0.5)")
ax.set_title("Fundamental Score Distribution Across Universe")
ax.set_xlabel("Fundamental Score")
ax.set_ylabel("# Stocks")
ax.legend(fontsize=10)
save(fig, "fundamental_score_distribution.png")

# ═══════════════════════════════════════════════════════════════════════════
# 16. MONTHLY RETURNS HEATMAP
# ═══════════════════════════════════════════════════════════════════════════
monthly = port_ret.resample("ME").apply(lambda x: (1 + x).prod() - 1)
if len(monthly) >= 2:
    fig, ax = plt.subplots(figsize=(10, 2.5))
    months = monthly.index.strftime("%b %Y")
    colors16 = [C_GREEN if v >= 0 else C_RED for v in monthly.values]
    bars = ax.bar(range(len(monthly)), monthly.values * 100, color=colors16, alpha=0.75,
                  edgecolor="white", width=0.7)
    for i, (bar, val) in enumerate(zip(bars, monthly.values)):
        ax.text(i, val * 100 + (0.3 if val >= 0 else -0.3), f"{val:.1%}",
                ha="center", va="bottom" if val >= 0 else "top",
                fontsize=9, fontweight="bold", color=colors16[i])
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(months, fontsize=9, rotation=30)
    ax.axhline(0, color=C_GREY, linewidth=0.8)
    ax.set_title("Monthly Returns")
    ax.set_ylabel("Return (%)")
    save(fig, "monthly_returns.png")

# ═══════════════════════════════════════════════════════════════════════════
# 17. HOLDING PERIOD ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
if not closed.empty and "hold_days" in closed.columns:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(closed["hold_days"], closed["pnl_pct"] * 100,
               c=[C_GREEN if p > 0 else C_RED for p in closed["realized_pnl"]],
               s=50, alpha=0.7, edgecolors="white", linewidths=0.5)
    ax.axhline(0, color=C_GREY, linewidth=0.8)
    ax.axvline(31, color=C_GREY, linewidth=0.8, linestyle="--", label="Min hold (31d)")
    ax.set_title("Trade P&L vs Holding Period")
    ax.set_xlabel("Holding Period (days)")
    ax.set_ylabel("P&L (%)")
    ax.legend(fontsize=10)
    save(fig, "holding_period_vs_pnl.png")

# ═══════════════════════════════════════════════════════════════════════════
# 18. SIGNAL CONSENSUS HEATMAP (daily consensus scores over time for top stocks)
# ═══════════════════════════════════════════════════════════════════════════
# Get the stocks that were actually traded
traded_symbols = trades["symbol"].unique()
if len(traded_symbols) > 0:
    traded_sig = signals[signals["symbol"].isin(traded_symbols[:20])].copy()
    pivot_consensus = traded_sig.pivot_table(index="date", columns="symbol", values="consensus_score")
    # Sort columns by mean consensus
    col_order = pivot_consensus.mean().sort_values(ascending=False).index[:15]
    pivot_consensus = pivot_consensus[col_order]
    
    fig, ax = plt.subplots(figsize=(14, 6))
    im = ax.pcolormesh(
        range(len(pivot_consensus.index)), range(len(pivot_consensus.columns)),
        pivot_consensus.T.values,
        cmap="RdYlGn", vmin=-4, vmax=4, shading="auto",
    )
    ax.set_yticks(range(len(pivot_consensus.columns)))
    ax.set_yticklabels(pivot_consensus.columns, fontsize=9)
    # Show every 10th date
    tick_positions = range(0, len(pivot_consensus.index), max(1, len(pivot_consensus.index) // 8))
    ax.set_xticks(list(tick_positions))
    ax.set_xticklabels([pivot_consensus.index[i].strftime("%d %b") for i in tick_positions],
                       fontsize=9, rotation=30)
    plt.colorbar(im, ax=ax, label="Consensus Score", shrink=0.8)
    ax.set_title("Signal Consensus Heatmap (Traded Stocks)")
    save(fig, "consensus_heatmap.png")

# ═══════════════════════════════════════════════════════════════════════════
# 19. KPI SUMMARY CARD
# ═══════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(12, 3))
fig.patch.set_facecolor("#FAFBFC")
gs = GridSpec(2, 6, figure=fig, hspace=0.5, wspace=0.4)

kpis = [
    ("Total Return", f"{float(metrics['total_return']):+.2%}", C_GREEN if float(metrics['total_return']) > 0 else C_RED),
    ("Alpha", f"{float(metrics['alpha_vs_benchmark']):+.2%}", C_GREEN),
    ("Sharpe", f"{float(metrics['sharpe']):.3f}", C_PORT),
    ("Max DD", f"{float(metrics['max_drawdown']):.2%}", C_RED),
    ("Win Rate", f"{float(metrics['win_rate']):.1%}", C_AMBER),
    ("Trades", f"{int(metrics['trades'])}", C_TEAL),
    ("Ann. Return", f"{float(metrics['annualized_return']):+.2%}", C_GREEN if float(metrics['annualized_return']) > 0 else C_RED),
    ("Volatility", f"{float(metrics['volatility']):.2%}", C_PORT),
    ("Bench Return", f"{float(metrics['benchmark_total_return']):+.2%}", C_BENCH),
    ("Bench Sharpe", f"{float(metrics['benchmark_sharpe']):.3f}", C_BENCH),
    ("Period", f"{equity.index[0].strftime('%d %b %y')} – {equity.index[-1].strftime('%d %b %y')}", C_GREY),
    ("Universe", f"{len(ok_summary)} stocks", C_GREY),
]

for i, (label, val, color) in enumerate(kpis):
    row, col = divmod(i, 6)
    ax = fig.add_subplot(gs[row, col])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.5, 0.65, val, ha="center", va="center", fontsize=16, fontweight="bold", color=color)
    ax.text(0.5, 0.2, label, ha="center", va="center", fontsize=9, color=C_GREY)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#E0E0E0")
        spine.set_linewidth(1)
    ax.patch.set_facecolor("white")

fig.suptitle("Strategy Performance Summary", fontsize=14, fontweight="bold", y=1.02)
save(fig, "kpi_summary.png")

print(f"\nAll plots saved to {PLOTS.resolve()}/")
