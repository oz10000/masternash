#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_scanner.py — CLI del proyecto.
Subcomandos: lab, scan, dashboard, compat.
"""
from __future__ import annotations
import argparse, json, os, sys, subprocess

from scanner_lab import run_full_lab, generate_signals, SignalConfig
from scanner_engine import scan_market, load_config
from WagnerJunkToys4 import fetch_recent, compute_dog_score


def cmd_lab(args):
    cfg = load_config()
    symbols = args.symbols.split(",") if args.symbols else cfg.get("symbols")
    timeframes = args.timeframes.split(",") if args.timeframes \
        else cfg.get("timeframes")
    run_full_lab(
        symbols=symbols, days=args.days, timeframes=timeframes,
        quick=args.quick, config_out=args.config_out,
        output_dir=args.output_dir, min_trades=args.min_trades,
        run_variants=not args.no_variants,
        run_wfo=not args.no_wfo,
        run_pbo=not args.no_pbo,
        run_mtf=not args.no_mtf,
    )
    return 0


def cmd_scan(args):
    cfg = load_config(args.config)
    out = scan_market(cfg, mode=args.mode, top_k=args.top_k)
    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "signals.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False, default=str)
    print(f"✅ {out_path} · señales={out['n_signals']} · "
          f"activos={out['n_scanned']} · saltados={len(out['skipped_unapproved'])}")
    return 0


def cmd_dashboard(args):
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "streamlit_scanner.py")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", script])


def cmd_compat(args):
    """Compara señal nueva contra legacy si existe.
    Si no existe legacy, genera reporte con nota explícita."""
    df = fetch_recent(args.symbol, args.timeframe, days=args.days)
    if df is None:
        print("sin datos")
        return 2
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
            "en esta rama. La señal nueva es la única fuente de verdad. "
            "Si existe una rama con _generate_signals_from, extender este "
            "comando para comparar entries arrays y devolver exit code != 0 "
            "si divergen."
        ),
    }
    out = args.out or "compat_report.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"✅ {out}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def main():
    ap = argparse.ArgumentParser(description="Wagner Junk Toys Scanner CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_lab = sub.add_parser("lab", help="Ejecutar laboratorio de gestión")
    p_lab.add_argument("--symbols", default=None)
    p_lab.add_argument("--timeframes", default=None)
    p_lab.add_argument("--days", type=int, default=365)
    p_lab.add_argument("--min-trades", type=int, default=30)
    p_lab.add_argument("--quick", action="store_true")
    p_lab.add_argument("--no-variants", action="store_true")
    p_lab.add_argument("--no-wfo", action="store_true")
    p_lab.add_argument("--no-pbo", action="store_true")
    p_lab.add_argument("--no-mtf", action="store_true")
    p_lab.add_argument("--config-out", default="scanner_config.yaml")
    p_lab.add_argument("--output-dir", default=None)
    p_lab.set_defaults(func=cmd_lab)

    p_scan = sub.add_parser("scan", help="Generar señales de producción")
    p_scan.add_argument("--config", default="scanner_config.yaml")
    p_scan.add_argument("--mode", default="manual")
    p_scan.add_argument("--top-k", type=int, default=None)
    p_scan.add_argument("--out", default=None)
    p_scan.set_defaults(func=cmd_scan)

    p_dash = sub.add_parser("dashboard", help="Abrir Streamlit")
    p_dash.set_defaults(func=cmd_dashboard)

    p_compat = sub.add_parser("compat",
                              help="Comparar señal nueva vs legacy")
    p_compat.add_argument("--symbol", required=True)
    p_compat.add_argument("--timeframe", required=True)
    p_compat.add_argument("--days", type=int, default=90)
    p_compat.add_argument("--threshold", type=float, default=20.0)
    p_compat.add_argument("--out", default=None)
    p_compat.set_defaults(func=cmd_compat)

    args = ap.parse_args()
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
