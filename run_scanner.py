#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_scanner.py — CLI (restaurado). lab / scan / dashboard / compat.
"""
from __future__ import annotations
import argparse, json, os, sys, subprocess
from scanner_lab import run_full_lab, generate_signals, SignalConfig
from scanner_engine import scan_market, load_config
from WagnerJunkToys4 import fetch_recent, compute_dog_score


def cmd_lab(args):
    cfg = load_config()
    symbols = args.symbols.split(",") if args.symbols else None
    timeframes = args.timeframes.split(",") if args.timeframes else None
    run_full_lab(symbols=symbols, days=args.days, timeframes=timeframes,
                 config_out=args.config_out, output_dir=args.output_dir,
                 min_trades=args.min_trades)
    return 0


def cmd_scan(args):
    cfg = load_config(args.config)
    out = scan_market(cfg, mode=args.mode, top_k=args.top_k)
    with open(args.out or "signals.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    return 0


def cmd_dashboard(args):
    return subprocess.call([sys.executable, "-m", "streamlit", "run",
                            os.path.join(os.path.dirname(__file__),
                                         "streamlit_scanner.py")])


def cmd_compat(args):
    """Compara señal nueva contra legacy si existe. Sin legacy → reporte explícito."""
    df = fetch_recent(args.symbol, args.timeframe, days=args.days)
    if df is None:
        print("sin datos"); return 2
    score = compute_dog_score(df, {})
    atr = df["atr"].to_numpy(dtype=float) if "atr" in df.columns \
        else np.ones(len(df))
    scfg = SignalConfig(threshold=args.threshold, warmup=300)
    new_sig = generate_signals(df, score, atr, scfg)
    report = {
        "symbol": args.symbol, "timeframe": args.timeframe,
        "n_signals_new": new_sig.n_signals(),
        "signal_file_hash": new_sig.signal_file_hash,
        "legacy_available": False,
        "legacy_note": (
            "El generador legacy _generate_signals_from no está presente "
            "en esta rama. La señal nueva delega en compute_dog_score "
            "original. Si existe la rama legacy, extender este comando para "
            "comparar entries arrays bit a bit."),
    }
    out = args.out or "compat_report.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lab")
    p.add_argument("--symbols"); p.add_argument("--timeframes")
    p.add_argument("--days", type=int, default=365)
    p.add_argument("--min-trades", type=int, default=30)
    p.add_argument("--config-out", default="scanner_config.yaml")
    p.add_argument("--output-dir", default=None)
    p.set_defaults(func=cmd_lab)
    p = sub.add_parser("scan")
    p.add_argument("--config", default="scanner_config.yaml")
    p.add_argument("--mode", default="manual")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_scan)
    sub.add_parser("dashboard").set_defaults(func=cmd_dashboard)
    p = sub.add_parser("compat")
    p.add_argument("--symbol", required=True)
    p.add_argument("--timeframe", required=True)
    p.add_argument("--days", type=int, default=90)
    p.add_argument("--threshold", type=float, default=20.0)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_compat)
    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
