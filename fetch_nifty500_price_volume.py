#!/usr/bin/env python3
"""
Fetch daily price and volume data for Nifty 500 stocks from Yahoo Finance.

Defaults are aligned with the existing project:
  - Reads stock symbols from Nifty500_data_financial.csv column "NSE Code"
  - Fetches NSE tickers by appending ".NS"
  - Saves one CSV per symbol into stock_data/
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - helpful runtime message
    yf = None


DEFAULT_INPUT = Path("Nifty500_data_financial.csv")
DEFAULT_OUTPUT_DIR = Path("stock_data")
DEFAULT_SYMBOL_COLUMN = "NSE Code"
DEFAULT_SLEEP_SECONDS = 1.0
DEFAULT_PAUSE_EVERY = 25
DEFAULT_PAUSE_SECONDS = 20.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Yahoo Finance OHLCV data for Nifty 500 stocks."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"CSV containing Nifty 500 symbols. Default: {DEFAULT_INPUT}",
    )
    parser.add_argument(
        "--symbol-column",
        default=DEFAULT_SYMBOL_COLUMN,
        help=f"Column containing NSE symbols. Default: {DEFAULT_SYMBOL_COLUMN!r}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for output CSV files. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--years",
        type=int,
        default=10,
        help="Number of historical years to fetch when --start is not supplied.",
    )
    parser.add_argument(
        "--start",
        help="Start date in YYYY-MM-DD format. Overrides --years when provided.",
    )
    parser.add_argument(
        "--end",
        help="End date in YYYY-MM-DD format. Default: today.",
    )
    parser.add_argument(
        "--interval",
        default="1d",
        help="Yahoo interval, e.g. 1d, 1wk, 1mo. Default: 1d.",
    )
    parser.add_argument(
        "--suffix",
        default=".NS",
        help="Exchange suffix appended to each NSE symbol. Default: .NS.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional cap for smoke tests, e.g. --limit 5.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download symbols even when an output file already exists.",
    )
    parser.add_argument(
        "--filename-template",
        default="{symbol}_data.csv",
        help="Output filename template. Available field: {symbol}.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=DEFAULT_SLEEP_SECONDS,
        help=f"Delay between ticker downloads. Default: {DEFAULT_SLEEP_SECONDS}s.",
    )
    parser.add_argument(
        "--pause-every",
        type=int,
        default=DEFAULT_PAUSE_EVERY,
        help=f"Pause after this many downloads. Default: {DEFAULT_PAUSE_EVERY}.",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=DEFAULT_PAUSE_SECONDS,
        help=f"Long pause duration. Default: {DEFAULT_PAUSE_SECONDS}s.",
    )
    return parser.parse_args()


def require_yfinance() -> None:
    if yf is None:
        raise SystemExit(
            "Missing dependency: yfinance. Install it with:\n"
            "  python3 -m pip install yfinance"
        )


def load_symbols(input_csv: Path, symbol_column: str, limit: int | None = None) -> list[str]:
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv, encoding="utf-8-sig")
    if symbol_column not in df.columns:
        available = ", ".join(df.columns[:20])
        raise KeyError(
            f"Column {symbol_column!r} not found in {input_csv}. "
            f"First available columns: {available}"
        )

    symbols = (
        df[symbol_column]
        .dropna()
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .drop_duplicates()
        .tolist()
    )
    if limit is not None:
        symbols = symbols[:limit]
    return symbols


def resolve_dates(years: int, start: str | None, end: str | None) -> tuple[str, str]:
    end_dt = datetime.strptime(end, "%Y-%m-%d") if end else datetime.today()
    start_dt = (
        datetime.strptime(start, "%Y-%m-%d")
        if start
        else end_dt - timedelta(days=365 * years)
    )
    return start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d")


def clean_price_volume_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    cleaned = df.copy()
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = cleaned.columns.get_level_values(0)

    cleaned = cleaned.reset_index()
    first_col = cleaned.columns[0]
    if first_col != "Date":
        cleaned = cleaned.rename(columns={first_col: "Date"})

    cleaned["Date"] = pd.to_datetime(cleaned["Date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )

    preferred_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
        "Dividends",
        "Stock Splits",
    ]
    present_columns = [column for column in preferred_columns if column in cleaned.columns]
    extra_columns = [
        column
        for column in cleaned.columns
        if column not in present_columns and column != "Capital Gains"
    ]
    cleaned = cleaned[present_columns + extra_columns]
    return cleaned.dropna(subset=["Date"]).sort_values("Date")


def fetch_symbol(
    symbol: str,
    suffix: str,
    start: str,
    end: str,
    interval: str,
) -> pd.DataFrame:
    yahoo_symbol = f"{symbol}{suffix}" if not symbol.endswith(suffix) else symbol
    raw = yf.Ticker(yahoo_symbol).history(
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        actions=True,
    )
    return clean_price_volume_frame(raw)


def output_path(output_dir: Path, filename_template: str, symbol: str) -> Path:
    return output_dir / filename_template.format(symbol=symbol)


def main() -> int:
    args = parse_args()
    require_yfinance()

    symbols = load_symbols(args.input, args.symbol_column, args.limit)
    start, end = resolve_dates(args.years, args.start, args.end)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(symbols)} symbols from {args.input}")
    print(f"Fetching {args.interval} data from {start} to {end}")
    print(f"Saving CSVs to {args.output_dir}")

    downloaded = 0
    skipped = 0
    failed: list[tuple[str, str]] = []

    for index, symbol in enumerate(symbols, start=1):
        csv_path = output_path(args.output_dir, args.filename_template, symbol)
        if csv_path.exists() and csv_path.stat().st_size > 0 and not args.overwrite:
            skipped += 1
            print(f"[{index}/{len(symbols)}] SKIP {symbol}: {csv_path} exists")
            continue

        try:
            print(f"[{index}/{len(symbols)}] FETCH {symbol}{args.suffix}")
            df = fetch_symbol(symbol, args.suffix, start, end, args.interval)
            if df.empty:
                failed.append((symbol, "no data returned"))
                print(f"  No data returned for {symbol}")
            else:
                df.to_csv(csv_path, index=False)
                downloaded += 1
                print(f"  Saved {len(df)} rows to {csv_path}")
        except Exception as exc:  # noqa: BLE001 - keep long batch alive
            failed.append((symbol, str(exc)))
            print(f"  Failed {symbol}: {exc}")

        if args.sleep > 0:
            time.sleep(args.sleep)
        if args.pause_every > 0 and index % args.pause_every == 0:
            print(f"Pausing {args.pause_seconds:.1f}s to reduce rate-limit risk...")
            time.sleep(args.pause_seconds)

    print("\nDownload summary")
    print(f"  Downloaded: {downloaded}")
    print(f"  Skipped:    {skipped}")
    print(f"  Failed:     {len(failed)}")

    failed_path = args.output_dir / "failed_downloads.csv"
    if failed:
        pd.DataFrame(failed, columns=["symbol", "error"]).to_csv(failed_path, index=False)
        print(f"  Failure log: {failed_path}")
    elif failed_path.exists():
        failed_path.unlink()
        print(f"  Removed stale failure log: {failed_path}")

    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
