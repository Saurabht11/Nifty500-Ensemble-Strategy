#!/usr/bin/env python3
"""Generate feature-selection calibration plots from a symbol summary CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate feature-selection plots from a symbol summary CSV.")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("ensemble_results/full_symbol_summary.csv"),
        help="Path to the symbol summary CSV produced by ensemble_pipeline.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("ensemble_results/plots"),
        help="Directory where plots and markdown summary will be written",
    )
    return parser.parse_args()


def load_summary(path: Path) -> pd.DataFrame:
    summary = pd.read_csv(path)
    ok = summary[summary["status"] == "ok"].copy()
    ok["selected_features"] = ok["selected_features"].fillna("")
    ok["feature_selection_method"] = ok.get("feature_selection_method", pd.Series("lasso_cv", index=ok.index)).fillna("lasso_cv")
    ok["selected_feature_count"] = ok["selected_features"].str.split(";").apply(lambda items: len([item for item in items if item]))
    return ok


def plot_feature_count_distribution(summary: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts = summary["selected_feature_count"].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#1f77b4")
    ax.set_title("Selected Feature Count Per Stock")
    ax.set_xlabel("Selected technical features")
    ax.set_ylabel("Stocks")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_count_distribution.png", dpi=160)
    plt.close(fig)


def plot_feature_frequency(summary: pd.DataFrame, output_dir: Path) -> None:
    exploded = summary.assign(selected_feature=summary["selected_features"].str.split(";")).explode("selected_feature")
    exploded = exploded[exploded["selected_feature"].fillna("").ne("")]
    counts = exploded["selected_feature"].value_counts().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(counts.index, counts.values, color="#2ca02c")
    ax.set_title("How Often Each Technical Feature Is Selected")
    ax.set_xlabel("Stocks")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_frequency.png", dpi=160)
    plt.close(fig)


def plot_alpha_distribution(summary: pd.DataFrame, output_dir: Path) -> None:
    alpha = pd.to_numeric(summary["technical_alpha"], errors="coerce").dropna()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(alpha, bins=30, color="#ff7f0e", edgecolor="white")
    ax.set_title("Technical Alpha Distribution")
    ax.set_xlabel("Alpha")
    ax.set_ylabel("Stocks")
    fig.tight_layout()
    fig.savefig(output_dir / "technical_alpha_distribution.png", dpi=160)
    plt.close(fig)


def plot_selection_method_breakdown(summary: pd.DataFrame, output_dir: Path) -> None:
    counts = summary["feature_selection_method"].value_counts()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.bar(counts.index, counts.values, color=["#9467bd", "#8c564b"][: len(counts)])
    ax.set_title("Feature Selection Method Breakdown")
    ax.set_xlabel("Method")
    ax.set_ylabel("Stocks")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_selection_methods.png", dpi=160)
    plt.close(fig)


def write_markdown_summary(summary: pd.DataFrame, output_dir: Path) -> None:
    total = len(summary)
    zero_feature = int((summary["selected_feature_count"] == 0).sum())
    relaxed = int((summary["feature_selection_method"] == "relaxed_alpha_path").sum())
    average = float(summary["selected_feature_count"].mean()) if total else 0.0

    feature_counts = (
        summary.assign(selected_feature=summary["selected_features"].str.split(";"))
        .explode("selected_feature")
    )
    feature_counts = feature_counts[feature_counts["selected_feature"].fillna("").ne("")]
    top_features = feature_counts["selected_feature"].value_counts()

    lines = [
        "# Feature Selection Report",
        "",
        f"- Calibrated stocks: {total}",
        f"- Stocks with zero selected technical features: {zero_feature}",
        f"- Stocks requiring relaxed alpha fallback: {relaxed}",
        f"- Average selected technical features per stock: {average:.2f}",
        "",
        "## Top Selected Features",
        "",
    ]
    if top_features.empty:
        lines.append("No technical features were selected.")
    else:
        for feature, count in top_features.items():
            lines.append(f"- {feature}: {count}")

    (output_dir / "feature_selection_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    summary = load_summary(args.summary)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_feature_count_distribution(summary, args.output_dir)
    plot_feature_frequency(summary, args.output_dir)
    plot_alpha_distribution(summary, args.output_dir)
    plot_selection_method_breakdown(summary, args.output_dir)
    write_markdown_summary(summary, args.output_dir)

    print(f"Wrote plots and report to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())