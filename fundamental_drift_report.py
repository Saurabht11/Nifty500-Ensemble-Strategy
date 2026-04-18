#!/usr/bin/env python3
"""Generate a drift report for lag-aware fundamental scores."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from ensemble_pipeline import (
    BacktestConfig,
    FEATURE_COLUMNS,
    FundamentalSignal,
    calculate_technical_features,
    load_financial_data,
    read_price_data,
    select_symbols,
    split_train_test,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a lag-aware fundamental drift report.")
    parser.add_argument("--financial-file", type=Path, default=Path("Nifty500_data_financial.csv"))
    parser.add_argument("--price-dir", type=Path, default=Path("stock_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("ensemble_results/fundamental_drift"))
    parser.add_argument("--mode", choices=["sample", "full"], default="full")
    parser.add_argument("--symbols", default="RELIANCE,TCS,INFY")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--train-years", type=float, default=1.0)
    parser.add_argument("--test-years", type=float, default=1.0)
    parser.add_argument("--years", type=int, default=3)
    parser.add_argument("--min-rows", type=int, default=150)
    parser.add_argument("--min-train-rows", type=int, default=180)
    parser.add_argument("--ma-short", type=int, default=50)
    parser.add_argument("--ma-long", type=int, default=200)
    parser.add_argument("--volume-ma-window", type=int, default=20)
    parser.add_argument("--volatility-window", type=int, default=14)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> BacktestConfig:
    return BacktestConfig(
        financial_file=args.financial_file,
        price_dir=args.price_dir,
        output_dir=args.output_dir,
        train_years=args.train_years,
        test_years=args.test_years,
        years=args.years,
        min_rows=args.min_rows,
        min_train_rows=args.min_train_rows,
        ma_short=args.ma_short,
        ma_long=args.ma_long,
        volume_ma_window=args.volume_ma_window,
        volatility_window=args.volatility_window,
    )


def summarize_scores(scores: pd.Series, prefix: str) -> dict[str, float | str]:
    clean = pd.to_numeric(scores, errors="coerce").dropna()
    if clean.empty:
        return {
            f"{prefix}_rows": 0,
            f"{prefix}_start_date": "",
            f"{prefix}_end_date": "",
            f"{prefix}_start_score": 0.5,
            f"{prefix}_end_score": 0.5,
            f"{prefix}_mean_score": 0.5,
            f"{prefix}_min_score": 0.5,
            f"{prefix}_max_score": 0.5,
            f"{prefix}_range": 0.0,
            f"{prefix}_net_change": 0.0,
            f"{prefix}_std": 0.0,
        }

    return {
        f"{prefix}_rows": int(len(clean)),
        f"{prefix}_start_date": clean.index.min().date().isoformat(),
        f"{prefix}_end_date": clean.index.max().date().isoformat(),
        f"{prefix}_start_score": float(clean.iloc[0]),
        f"{prefix}_end_score": float(clean.iloc[-1]),
        f"{prefix}_mean_score": float(clean.mean()),
        f"{prefix}_min_score": float(clean.min()),
        f"{prefix}_max_score": float(clean.max()),
        f"{prefix}_range": float(clean.max() - clean.min()),
        f"{prefix}_net_change": float(clean.iloc[-1] - clean.iloc[0]),
        f"{prefix}_std": float(clean.std(ddof=0)) if len(clean) > 1 else 0.0,
    }


def build_symbol_report(symbol: str, model: FundamentalSignal, config: BacktestConfig) -> dict[str, object]:
    raw = read_price_data(symbol, config)
    if raw is None:
        return {"symbol": symbol, "status": "skipped", "reason": "missing_or_short_price_data"}

    try:
        featured = calculate_technical_features(raw, config)
    except Exception as exc:  # pragma: no cover - defensive
        return {"symbol": symbol, "status": "skipped", "reason": f"feature_calc_error: {exc}"}

    featured = featured.dropna(subset=FEATURE_COLUMNS + ["MA200", "Vol20", "Close", "Volume"])
    if len(featured) < config.min_rows:
        return {"symbol": symbol, "status": "skipped", "reason": "insufficient_feature_rows"}

    train, test = split_train_test(featured, config)
    train_clean = train.dropna(subset=FEATURE_COLUMNS + ["Forward_Return"])
    if len(train_clean) < config.min_train_rows or len(test) < 2:
        return {
            "symbol": symbol,
            "status": "skipped",
            "reason": f"insufficient_train_or_test_rows train={len(train_clean)} test={len(test)}",
        }

    _, train_scores = model.signal(symbol, train.index)
    _, test_scores = model.signal(symbol, test.index)

    report = {
        "symbol": symbol,
        "status": "ok",
        "result_announced_date": (
            model.result_date_by_symbol.get(symbol).date().isoformat()
            if pd.notna(model.result_date_by_symbol.get(symbol))
            else ""
        ),
        "static_latest_score": float(model.score(symbol)),
    }
    report.update(summarize_scores(train_scores, "train"))
    report.update(summarize_scores(test_scores, "test"))
    report["mean_score_shift_test_minus_train"] = float(report["test_mean_score"] - report["train_mean_score"])
    report["latest_score_shift_from_train_start"] = float(report["test_end_score"] - report["train_start_score"])
    report["full_window_range"] = float(max(report["train_max_score"], report["test_max_score"]) - min(report["train_min_score"], report["test_min_score"]))
    report["abs_test_net_change"] = abs(float(report["test_net_change"]))
    report["abs_mean_shift"] = abs(float(report["mean_score_shift_test_minus_train"]))
    return report


def plot_histogram(series: pd.Series, title: str, xlabel: str, path: Path, color: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(series.dropna(), bins=30, color=color, edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Symbols")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_top_movers(report: pd.DataFrame, output_dir: Path) -> None:
    top = report.sort_values("abs_mean_shift", ascending=False).head(20).sort_values("abs_mean_shift")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["symbol"], top["abs_mean_shift"], color="#2ca02c")
    ax.set_title("Top 20 Symbols by Fundamental Mean Shift")
    ax.set_xlabel("Absolute test mean minus train mean")
    ax.set_ylabel("Symbol")
    fig.tight_layout()
    fig.savefig(output_dir / "top_fundamental_mean_shifts.png", dpi=160)
    plt.close(fig)


def write_markdown(report: pd.DataFrame, skipped: pd.DataFrame, output_dir: Path) -> None:
    top_shift = report.sort_values("abs_mean_shift", ascending=False).head(10)
    top_test_change = report.sort_values("abs_test_net_change", ascending=False).head(10)
    lines = [
        "# Fundamental Drift Report",
        "",
        f"- Symbols analyzed: {len(report)}",
        f"- Symbols skipped: {len(skipped)}",
        f"- Average train score range: {report['train_range'].mean():.3f}",
        f"- Average test score range: {report['test_range'].mean():.3f}",
        f"- Average test minus train mean shift: {report['mean_score_shift_test_minus_train'].mean():.3f}",
        f"- Median absolute mean shift: {report['abs_mean_shift'].median():.3f}",
        "",
        "## Largest Mean Shifts",
        "",
    ]
    for row in top_shift.itertuples(index=False):
        lines.append(
            f"- {row.symbol}: abs_mean_shift={row.abs_mean_shift:.3f}, "
            f"train_mean={row.train_mean_score:.3f}, test_mean={row.test_mean_score:.3f}"
        )

    lines.extend(["", "## Largest Test-Window Net Changes", ""])
    for row in top_test_change.itertuples(index=False):
        lines.append(
            f"- {row.symbol}: abs_test_net_change={row.abs_test_net_change:.3f}, "
            f"test_start={row.test_start_score:.3f}, test_end={row.test_end_score:.3f}"
        )

    if not skipped.empty:
        lines.extend(["", "## Skipped Symbols", ""])
        for row in skipped.head(20).itertuples(index=False):
            lines.append(f"- {row.symbol}: {row.reason}")
        if len(skipped) > 20:
            lines.append(f"- ... and {len(skipped) - 20} more")

    (output_dir / "fundamental_drift_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    config = build_config(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    financial_df = load_financial_data(config)
    selected_symbols = select_symbols(financial_df, config, args.mode, args.symbols, args.limit)
    model = FundamentalSignal(financial_df, config.symbol_column)

    rows = [build_symbol_report(symbol, model, config) for symbol in selected_symbols]
    result = pd.DataFrame(rows)
    ok = result[result["status"] == "ok"].copy()
    skipped = result[result["status"] != "ok"].copy()

    ok.to_csv(args.output_dir / "fundamental_score_drift_by_symbol.csv", index=False)
    skipped.to_csv(args.output_dir / "fundamental_score_drift_skipped.csv", index=False)

    if not ok.empty:
        plot_histogram(
            ok["mean_score_shift_test_minus_train"],
            "Distribution of Test Minus Train Mean Shift",
            "Test mean score minus train mean score",
            args.output_dir / "mean_shift_distribution.png",
            "#1f77b4",
        )
        plot_histogram(
            ok["test_net_change"],
            "Distribution of Test-Window Net Score Change",
            "Test end score minus test start score",
            args.output_dir / "test_net_change_distribution.png",
            "#ff7f0e",
        )
        plot_histogram(
            ok["full_window_range"],
            "Full Window Fundamental Score Range",
            "Max minus min score across train and test",
            args.output_dir / "full_window_range_distribution.png",
            "#9467bd",
        )
        plot_top_movers(ok, args.output_dir)

    write_markdown(ok, skipped, args.output_dir)
    print(f"Wrote drift report to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())