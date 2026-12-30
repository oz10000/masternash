#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_backtest_production.py — Backtest de producción (restaurado).
Solo consume validation.approved is True. Usa simulate_short_v3.
"""
from __future__ import annotations
import os, json
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from WagnerJunkToys4 import (
    fetch_recent, compute_dog_score, simulate_short_v3,
    compute_metrics, _interval_minutes,
)
from scanner_lab import generate_signals, SignalConfig, SignalSet
from scanner_engine import load_config


def load_approved_assets(cfg_path="scanner_config.yaml"):
    cfg = load_config(cfg_path)
    assets = cfg.get("assets", {}) or {}
    approved = {k: a for k, a in assets.items()
                if a.get("enabled") and (a.get("validation") or {}).get("approved") is True}
    return cfg.get("global", {}) or {}, approved


def run(cfg_path="scanner_config.yaml", days=365):
    global_cfg, approved = load_approved_assets(cfg_path)
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "results", "production")
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for key, acfg in approved.items():
        sym = acfg.get("symbol", key)
        tf = acfg.get("timeframe", "1h")
        df = fetch_recent(sym, tf, days=days)
        if df is None or len(df) < 50:
            continue
        score = compute_dog_score(df, global_cfg)
        atr = df["atr"].to_numpy(dtype=float) if "atr" in df.columns \
            else np.ones(len(df))
        scfg = SignalConfig(
            threshold=float(acfg.get("threshold", 20.0)),
            direction=acfg.get("direction", "SHORT"),
            warmup=int(global_cfg.get("warmup_bars", 300)))
        sigset = generate_signals(df, score, atr, scfg)
        trades = simulate_short_v3(
            df, sigset.entries, sigset.entry_prices,
            atr=atr, direction=sigset.direction,
            tp_mode=acfg.get("tp_mode", "rr"),
            tp_value=float(acfg.get("tp_value", 2.5)),
            sl_mode=acfg.get("sl_mode", "atr"),
            sl_value=float(acfg.get("sl_value", 2.5)),
            be_trigger_pct=float(acfg.get("be_trigger_pct", 0.0)),
            be_offset_pct=float(acfg.get("be_offset_pct", 0.0)),
            trail_mode=acfg.get("trail_mode", "none"),
            trail_activation_pct=float(acfg.get("trail_activation_pct", 0.0)),
            trail_dist_atr=float(acfg.get("trail_dist_atr", 1.5)),
        )
        m = compute_metrics(trades)
        results.append({"symbol": sym, "timeframe": tf, "metrics": m})
    with open(os.path.join(out_dir, "production_backtest.json"), "w") as f:
        json.dump({"generated_at": datetime.now(timezone.utc).isoformat(),
                   "results": results}, f, indent=2, default=str)
    return results
