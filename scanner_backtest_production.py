#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_backtest_production.py — Backtest de largo plazo sobre configs aprobadas.
La generación de señal delega en scanner_lab.generate_signals.
Solo consume activos con validation.approved is True.
"""
from __future__ import annotations
import os, json, math, argparse
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yaml

from WagnerJunkToys4 import (
    fetch_recent, compute_dog_score, resample_tf,
)
from scanner_lab import (
    generate_signals, SignalConfig, _htf_arrays, _interval_minutes,
    simulate_policy, ExitPolicy, TPRule, SLRule,
    compute_management_metrics,
)
from scanner_engine import load_config


def load_approved_assets(cfg_path="scanner_config.yaml"):
    cfg = load_config(cfg_path)
    assets = cfg.get("assets", {}) or {}
    approved = {}
    for key, a in assets.items():
        val = a.get("validation") or {}
        if a.get("enabled") and val.get("approved") is True:
            approved[key] = a
    return cfg.get("global", {}) or {}, approved


def generate_historical_signals(df, score, atr_arr, asset_cfg, global_cfg):
    """Delegado a scanner_lab.generate_signals. Misma señal que producción."""
    threshold = float(asset_cfg.get("threshold", 20.0))
    mtf_cfg = asset_cfg.get("mtf_filter", {}) or {}
    htf = asset_cfg.get("htf")
    htf_ctx = None
    if mtf_cfg.get("enabled") and htf:
        df_h = resample_tf(df, htf)
        if df_h is not None and len(df_h) >= 50:
            htf_ctx = _htf_arrays(df, df_h, threshold,
                                  _interval_minutes(htf), global_cfg)
    scfg = SignalConfig(
        threshold=threshold,
        direction=asset_cfg.get("direction", "SHORT"),
        htf=htf,
        mtf_enabled=bool(mtf_cfg.get("enabled")),
        mtf_mode=mtf_cfg.get("mode", "none"),
        warmup=int(global_cfg.get("warmup_bars", 300)),
    )
    return generate_signals(df, score, atr_arr, scfg, htf_ctx)


def run(cfg_path="scanner_config.yaml", days=365, output_dir=None):
    global_cfg, approved = load_approved_assets(cfg_path)
    out_dir = output_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "results", "production")
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for key, acfg in approved.items():
        sym = acfg.get("symbol", key)
        tf = acfg.get("timeframe", "1h")
        print(f"→ {sym} {tf} ...")
        try:
            df = fetch_recent(sym, tf, days=days)
            if df is None or len(df) < 100:
                print("  ⚠️ datos insuficientes")
                continue
            score = compute_dog_score(df, global_cfg)
            atr = df["atr"].to_numpy(dtype=float) if "atr" in df.columns \
                else np.ones(len(df))
            sigset = generate_historical_signals(df, score, atr, acfg,
                                                 global_cfg)
            pol = ExitPolicy(
                label="production_base",
                tp=TPRule("rr", float(acfg.get("tp_value", 2.5))),
                sl=SLRule(acfg.get("sl_mode", "atr"),
                          float(acfg.get("sl_value", 2.5))),
            )
            trades = simulate_policy(df, sigset, pol, atr)
            m = compute_management_metrics(trades)
            results.append({
                "symbol": sym, "timeframe": tf,
                "signal_file_hash": sigset.signal_file_hash,
                "n_signals": sigset.n_signals(),
                "metrics": m,
                "trades": [{
                    "entry_time": str(t.entry_time),
                    "exit_time": str(t.exit_time),
                    "entry_price": t.entry_price,
                    "exit_price": t.exit_price,
                    "exit_reason": t.exit_reason,
                    "pnl_bps": t.pnl_bps,
                    "mfe_bps": t.mfe_bps,
                    "mae_bps": t.mae_bps,
                } for t in trades],
            })
            print(f"  N={m['N']} · PF={m['PF']} · WR={m['WR']}% · "
                  f"DD={m['DD']}")
        except Exception as e:
            print(f"  ⛔ {e}")
    out_json = os.path.join(out_dir, "production_backtest.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"generated_at": datetime.now(timezone.utc).isoformat(),
                   "results": results}, f, indent=2, ensure_ascii=False,
                  default=str)
    print(f"✅ {out_json}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="scanner_config.yaml")
    ap.add_argument("--days", type=int, default=365)
    args = ap.parse_args()
    run(cfg_path=args.config, days=args.days)
