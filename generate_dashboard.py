#!/usr/bin/env python3
"""Generate an interactive HTML dashboard for the ensemble strategy backtest."""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
from pathlib import Path
from datetime import timedelta

# ── Data Loading ────────────────────────────────────────────────────────────
RESULTS = Path("ensemble_results")

history = pd.read_csv(RESULTS / "full_portfolio_history.csv", parse_dates=["date"]).set_index("date")
trades = pd.read_csv(RESULTS / "full_trades.csv", parse_dates=["date"])
signals = pd.read_csv(RESULTS / "full_signals.csv", parse_dates=["date"])
metrics = pd.read_csv(RESULTS / "full_metrics.csv").iloc[0]
sym_summary = pd.read_csv(RESULTS / "full_symbol_summary.csv")

# Trim to ~last 4 months of the test period
START = history.index.min()
END = history.index.max()

# ── Derived Series ──────────────────────────────────────────────────────────
equity = history["equity"]
initial = equity.iloc[0]
portfolio_returns = equity.pct_change().fillna(0)
cumulative = (1 + portfolio_returns).cumprod()

# Benchmark: equal-weighted daily return of all symbols' closes
pivot_close = signals.pivot_table(index="date", columns="symbol", values="close")
bench_returns = pivot_close.pct_change().mean(axis=1).fillna(0)
bench_returns = bench_returns.loc[equity.index[0]:equity.index[-1]]
bench_cum = (1 + bench_returns).cumprod()

# Drawdown
running_max = equity.cummax()
drawdown = (equity - running_max) / running_max

# Rolling 20-day Sharpe
rolling_sharpe = (
    portfolio_returns.rolling(20, min_periods=10).mean()
    / portfolio_returns.rolling(20, min_periods=10).std()
) * np.sqrt(252)

# Daily signal distribution
daily_signals = signals.groupby("date").agg(
    buy_count=("final_signal", lambda s: (s >= 0.5).sum()),
    sell_count=("final_signal", lambda s: (s <= -0.5).sum()),
    hold_count=("final_signal", lambda s: ((s > -0.5) & (s < 0.5)).sum()),
    avg_consensus=("consensus_score", "mean"),
    avg_fundamental=("fundamental_score", "mean"),
    symbols_count=("symbol", "nunique"),
)

# VP signal distribution
vp_daily = signals.groupby("date")["volume_price_signal"].agg(
    vp_buy=lambda s: (s > 0).sum(),
    vp_sell=lambda s: (s < 0).sum(),
    vp_hold=lambda s: (s == 0).sum(),
)

# Trade timeline
buys = trades[trades["action"] == "BUY"].copy()
sells = trades[trades["action"] == "SELL"].copy()

# Active positions over time
positions_ts = history["positions"]

# Per-trade PnL for closed trades
closed = sells[sells["realized_pnl"] != 0].copy() if not sells.empty else pd.DataFrame()

# ── Color Palette ───────────────────────────────────────────────────────────
C_PORT = "#2962FF"      # portfolio blue
C_BENCH = "#FF6D00"     # benchmark orange
C_GREEN = "#00C853"     # profit green
C_RED = "#FF1744"       # loss red
C_GREY = "#78909C"      # neutral grey
C_VP = "#AA00FF"        # volume-price purple
C_BG = "#FAFBFC"
C_GRID = "#E8EAF0"

COMMON_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor=C_BG,
    plot_bgcolor="white",
    font=dict(family="Inter, -apple-system, sans-serif", size=12, color="#1a1a2e"),
    hovermode="x unified",
    margin=dict(l=60, r=30, t=50, b=40),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
)


def make_fig(title, height=400):
    fig = go.Figure()
    fig.update_layout(title=dict(text=title, font_size=15, x=0.01), height=height, **COMMON_LAYOUT)
    return fig


# ── Chart 1: Equity Curve + Benchmark ──────────────────────────────────────
fig1 = make_fig("Portfolio Equity vs Benchmark (Equal-Weight Nifty500)", 420)
fig1.add_trace(go.Scatter(
    x=equity.index, y=equity.values, name="Portfolio",
    line=dict(color=C_PORT, width=2.5),
    hovertemplate="₹%{y:,.0f}<extra>Portfolio</extra>",
))
fig1.add_trace(go.Scatter(
    x=bench_cum.index, y=(bench_cum * initial).values, name="Benchmark",
    line=dict(color=C_BENCH, width=2, dash="dot"),
    hovertemplate="₹%{y:,.0f}<extra>Benchmark</extra>",
))
# Add buy/sell markers
if not buys.empty:
    fig1.add_trace(go.Scatter(
        x=buys["date"], y=[equity.asof(d) for d in buys["date"]],
        mode="markers", name="Buy",
        marker=dict(symbol="triangle-up", size=9, color=C_GREEN, line=dict(width=1, color="white")),
        hovertemplate="%{text}<extra>Buy</extra>",
        text=[f"{r['symbol']} {r['shares']}sh @₹{r['price']:.0f}" for _, r in buys.iterrows()],
    ))
if not sells.empty:
    fig1.add_trace(go.Scatter(
        x=sells["date"], y=[equity.asof(d) for d in sells["date"]],
        mode="markers", name="Sell",
        marker=dict(symbol="triangle-down", size=9, color=C_RED, line=dict(width=1, color="white")),
        hovertemplate="%{text}<extra>Sell</extra>",
        text=[f"{r['symbol']} PnL ₹{r['realized_pnl']:.0f} ({r['pnl_pct']:.1%})" for _, r in sells.iterrows()],
    ))
fig1.add_hline(y=initial, line_dash="dash", line_color=C_GREY, opacity=0.5,
               annotation_text=f"Initial ₹{initial:,.0f}")
fig1.update_yaxes(title_text="Portfolio Value (₹)", tickformat=",")

# ── Chart 2: Cumulative Alpha (Portfolio - Benchmark) ──────────────────────
alpha_cum = cumulative - bench_cum.reindex(cumulative.index, method="ffill").fillna(1)
fig2 = make_fig("Cumulative Alpha vs Benchmark (Daily)", 350)
colors = [C_GREEN if v >= 0 else C_RED for v in alpha_cum.values]
fig2.add_trace(go.Bar(
    x=alpha_cum.index, y=alpha_cum.values * 100, name="Alpha",
    marker_color=colors, opacity=0.7,
    hovertemplate="%{y:+.2f}%<extra>Cumulative Alpha</extra>",
))
fig2.update_yaxes(title_text="Cumulative Alpha (%)", zeroline=True, zerolinecolor=C_GREY)

# ── Chart 3: Drawdown ──────────────────────────────────────────────────────
fig3 = make_fig("Drawdown from Peak", 320)
fig3.add_trace(go.Scatter(
    x=drawdown.index, y=drawdown.values * 100, name="Drawdown",
    fill="tozeroy", fillcolor="rgba(255,23,68,0.15)",
    line=dict(color=C_RED, width=1.5),
    hovertemplate="%{y:.2f}%<extra>Drawdown</extra>",
))
fig3.update_yaxes(title_text="Drawdown (%)", ticksuffix="%")
fig3.add_annotation(
    x=drawdown.idxmin(), y=drawdown.min() * 100,
    text=f"Max DD: {drawdown.min():.2%}",
    showarrow=True, arrowhead=2, arrowcolor=C_RED,
    font=dict(color=C_RED, size=11),
)

# ── Chart 4: Daily Returns Distribution ────────────────────────────────────
fig4 = make_fig("Daily Portfolio Returns Distribution", 350)
pr = portfolio_returns.values * 100
fig4.add_trace(go.Histogram(
    x=pr, nbinsx=40, name="Daily Returns",
    marker_color=C_PORT, opacity=0.7,
    hovertemplate="%{x:.2f}%: %{y} days<extra></extra>",
))
fig4.add_vline(x=0, line_dash="dash", line_color=C_GREY)
fig4.add_vline(x=np.mean(pr), line_color=C_GREEN, line_width=2,
               annotation_text=f"Mean {np.mean(pr):.3f}%")
fig4.update_xaxes(title_text="Daily Return (%)")
fig4.update_yaxes(title_text="Frequency")

# ── Chart 5: Rolling Sharpe ────────────────────────────────────────────────
fig5 = make_fig("Rolling 20-Day Sharpe Ratio", 320)
fig5.add_trace(go.Scatter(
    x=rolling_sharpe.index, y=rolling_sharpe.values, name="Rolling Sharpe",
    line=dict(color=C_PORT, width=2),
    hovertemplate="%{y:.2f}<extra>Sharpe</extra>",
))
fig5.add_hline(y=0, line_dash="dash", line_color=C_GREY)
fig5.add_hline(y=float(metrics["sharpe"]), line_dash="dot", line_color=C_GREEN,
               annotation_text=f"Overall: {float(metrics['sharpe']):.2f}")
fig5.update_yaxes(title_text="Sharpe Ratio")

# ── Chart 6: Active Positions + Cash ───────────────────────────────────────
fig6 = make_subplots(specs=[[{"secondary_y": True}]])
fig6.add_trace(go.Bar(
    x=positions_ts.index, y=positions_ts.values, name="Active Positions",
    marker_color=C_PORT, opacity=0.6,
    hovertemplate="%{y} positions<extra></extra>",
), secondary_y=False)
fig6.add_trace(go.Scatter(
    x=history.index, y=history["cash"], name="Cash",
    line=dict(color=C_BENCH, width=2),
    hovertemplate="₹%{y:,.0f}<extra>Cash</extra>",
), secondary_y=True)
fig6.update_layout(title=dict(text="Active Positions & Cash Balance", font_size=15, x=0.01),
                   height=350, **COMMON_LAYOUT)
fig6.update_yaxes(title_text="# Positions", secondary_y=False)
fig6.update_yaxes(title_text="Cash (₹)", tickformat=",", secondary_y=True)

# ── Chart 7: Signal Heatmap — Buy vs Sell vs Hold counts per day ───────────
fig7 = make_fig("Daily Signal Distribution (Buy / Sell / Hold)", 380)
fig7.add_trace(go.Bar(x=daily_signals.index, y=daily_signals["buy_count"], name="Buy Signals",
                       marker_color=C_GREEN, opacity=0.7))
fig7.add_trace(go.Bar(x=daily_signals.index, y=-daily_signals["sell_count"], name="Sell Signals",
                       marker_color=C_RED, opacity=0.7))
fig7.update_layout(barmode="relative")
fig7.update_yaxes(title_text="Signal Count (sell shown negative)")
fig7.add_trace(go.Scatter(
    x=daily_signals.index, y=daily_signals["avg_consensus"], name="Avg Consensus",
    line=dict(color=C_PORT, width=2, dash="dot"), yaxis="y2",
))
fig7.update_layout(
    yaxis2=dict(title="Avg Consensus", overlaying="y", side="right", showgrid=False),
)

# ── Chart 8: Volume-Price Signal Contribution ──────────────────────────────
fig8 = make_fig("Volume-Price Signal Distribution (Accumulation vs Distribution)", 350)
fig8.add_trace(go.Scatter(
    x=vp_daily.index, y=vp_daily["vp_buy"], name="VP Buy (Accumulation)",
    fill="tozeroy", fillcolor="rgba(0,200,83,0.15)",
    line=dict(color=C_GREEN, width=1.5),
))
fig8.add_trace(go.Scatter(
    x=vp_daily.index, y=vp_daily["vp_sell"], name="VP Sell (Distribution)",
    fill="tozeroy", fillcolor="rgba(255,23,68,0.15)",
    line=dict(color=C_RED, width=1.5),
))
fig8.update_yaxes(title_text="# Symbols")

# ── Chart 9: Trade P&L Waterfall ───────────────────────────────────────────
fig9 = make_fig("Closed Trade P&L Timeline", 380)
if not closed.empty:
    colors9 = [C_GREEN if p > 0 else C_RED for p in closed["realized_pnl"]]
    fig9.add_trace(go.Bar(
        x=closed["date"], y=closed["realized_pnl"],
        name="Realized P&L",
        marker_color=colors9, opacity=0.8,
        text=[f"{r['symbol']}<br>{r['pnl_pct']:.1%}" for _, r in closed.iterrows()],
        textposition="outside", textfont_size=9,
        hovertemplate="%{text}<br>₹%{y:,.0f}<extra></extra>",
    ))
    fig9.update_yaxes(title_text="Realized P&L (₹)", tickformat=",")

# ── Chart 10: Fundamental Score vs Forward Return Scatter ──────────────────
latest_day = signals["date"].max()
latest_signals = signals[signals["date"] == latest_day].copy()
fig10 = make_fig("Latest Day: Fundamental Score vs Predicted Return", 400)
fig10.add_trace(go.Scatter(
    x=latest_signals["fundamental_score"],
    y=latest_signals["predicted_return"] * 100,
    mode="markers",
    marker=dict(
        size=7,
        color=latest_signals["final_signal"],
        colorscale=[[0, C_RED], [0.5, C_GREY], [1, C_GREEN]],
        cmin=-1, cmax=1,
        colorbar=dict(title="Signal", tickvals=[-1, 0, 1], ticktext=["Sell", "Hold", "Buy"]),
        line=dict(width=0.5, color="white"),
    ),
    text=latest_signals["symbol"],
    hovertemplate="%{text}<br>Fundamental: %{x:.2f}<br>Predicted: %{y:.3f}%<extra></extra>",
))
fig10.update_xaxes(title_text="Fundamental Score")
fig10.update_yaxes(title_text="Predicted Next-Day Return (%)")

# ── KPI Summary Card Data ──────────────────────────────────────────────────
wins = closed["realized_pnl"] > 0 if not closed.empty else pd.Series(dtype=bool)
avg_win = closed.loc[wins, "realized_pnl"].mean() if wins.any() else 0
avg_loss = closed.loc[~wins, "realized_pnl"].mean() if (~wins).any() else 0

kpi_data = {
    "Total Return": f"{float(metrics['total_return']):.2%}",
    "Annualized Return": f"{float(metrics['annualized_return']):.2%}",
    "Alpha vs Benchmark": f"{float(metrics['alpha_vs_benchmark']):+.2%}",
    "Sharpe Ratio": f"{float(metrics['sharpe']):.3f}",
    "Max Drawdown": f"{float(metrics['max_drawdown']):.2%}",
    "Win Rate": f"{float(metrics['win_rate']):.1%}",
    "Total Trades": f"{int(metrics['trades'])}",
    "Avg Win": f"₹{avg_win:,.0f}",
    "Avg Loss": f"₹{avg_loss:,.0f}",
    "Benchmark Return": f"{float(metrics['benchmark_total_return']):.2%}",
    "Benchmark Sharpe": f"{float(metrics['benchmark_sharpe']):.3f}",
    "Period": f"{START.strftime('%d %b %Y')} – {END.strftime('%d %b %Y')}",
}

# ── Assemble HTML ───────────────────────────────────────────────────────────
chart_htmls = []
for fig in [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10]:
    fig.update_layout(dragmode="zoom")
    chart_htmls.append(fig.to_html(full_html=False, include_plotlyjs=False, config={
        "displayModeBar": True,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        "displaylogo": False,
    }))

# KPI Cards HTML
kpi_html = ""
for label, val in kpi_data.items():
    color = C_GREEN if ("+" in val or (val.replace("₹","").replace(",","").replace("%","").replace(".","").replace(" ","").lstrip("-").isdigit() and "-" not in val and label in ["Total Return", "Alpha vs Benchmark"])) else "#1a1a2e"
    if label == "Max Drawdown" or label == "Avg Loss":
        color = C_RED
    if label == "Alpha vs Benchmark" and "+" in val:
        color = C_GREEN
    elif label == "Alpha vs Benchmark":
        color = C_RED
    kpi_html += f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value" style="color:{color}">{val}</div>
    </div>"""

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Ensemble Strategy Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: {C_BG};
    color: #1a1a2e;
    padding: 24px;
  }}
  h1 {{
    font-size: 1.6rem;
    font-weight: 700;
    margin-bottom: 4px;
  }}
  .subtitle {{
    color: #546E7A;
    font-size: 0.9rem;
    margin-bottom: 20px;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(155px, 1fr));
    gap: 12px;
    margin-bottom: 28px;
  }}
  .kpi-card {{
    background: white;
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    border: 1px solid #E8EAF0;
  }}
  .kpi-label {{
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #90A4AE;
    margin-bottom: 4px;
  }}
  .kpi-value {{
    font-size: 1.25rem;
    font-weight: 700;
  }}
  .chart-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
  }}
  .chart-card {{
    background: white;
    border-radius: 12px;
    padding: 12px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    border: 1px solid #E8EAF0;
    overflow: hidden;
  }}
  .chart-card.full-width {{
    grid-column: 1 / -1;
  }}
  @media (max-width: 900px) {{
    .chart-grid {{ grid-template-columns: 1fr; }}
  }}
  .section-title {{
    font-size: 1.1rem;
    font-weight: 600;
    margin: 28px 0 14px;
    padding-bottom: 6px;
    border-bottom: 2px solid #E8EAF0;
  }}
</style>
</head>
<body>
<h1>📊 Ensemble Strategy Dashboard</h1>
<p class="subtitle">5-Signal Model (Technical LASSO + Fundamentals + Breakout + Trend + Volume-Price Modifier) &middot; Nifty 500 Universe &middot; {START.strftime('%d %b %Y')} – {END.strftime('%d %b %Y')}</p>

<div class="kpi-grid">{kpi_html}
</div>

<div class="section-title">Performance</div>
<div class="chart-grid">
  <div class="chart-card full-width">{chart_htmls[0]}</div>
  <div class="chart-card">{chart_htmls[1]}</div>
  <div class="chart-card">{chart_htmls[2]}</div>
  <div class="chart-card">{chart_htmls[3]}</div>
  <div class="chart-card">{chart_htmls[4]}</div>
</div>

<div class="section-title">Portfolio Activity</div>
<div class="chart-grid">
  <div class="chart-card">{chart_htmls[5]}</div>
  <div class="chart-card">{chart_htmls[8]}</div>
</div>

<div class="section-title">Signal Analysis</div>
<div class="chart-grid">
  <div class="chart-card">{chart_htmls[6]}</div>
  <div class="chart-card">{chart_htmls[7]}</div>
  <div class="chart-card full-width">{chart_htmls[9]}</div>
</div>

<p style="text-align:center; color:#90A4AE; font-size:0.8rem; margin-top:30px;">
  Generated {pd.Timestamp.now().strftime('%d %b %Y %H:%M')} &middot; All charts interactive — zoom, pan, hover for details
</p>
</body>
</html>"""

out_path = Path("ensemble_dashboard.html")
out_path.write_text(html, encoding="utf-8")
print(f"Dashboard written to {out_path.resolve()} ({len(html)/1024:.0f} KB)")
