#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_engine.py — Motor de producción (restaurado).
Lee scanner_config.yaml, genera señales. No ejecuta backtesting.
"""
from __future__ import annotations
import os, math
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yaml

from WagnerJunkToys4 import (
    fetch_recent, compute_dog_score, resample_tf, _interval_minutes,
)
from scanner_lab import generate_signals, SignalConfig


def load_config(path=None):
    path = path or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "scanner_config.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No existe {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _is_approved(acfg):
    """Comportamiento original: validation.approved False → ignorar."""
    val = acfg.get("validation")
    if isinstance(val, dict) and val.get("approved") is False:
        return False
    return True


def scan_market(cfg, mode="manual", top_k=None, lookback=2):
    global_cfg = cfg.get("global", {}) or {}
    assets = cfg.get("assets", {}) or {}
    signals, skipped = [], []
    for key, acfg in assets.items():
        if not acfg.get("enabled", False):
            continue
        if not _is_approved(acfg):
            skipped.append(key)
            continue
        sym = acfg.get("symbol", key)
        tf = acfg.get("timeframe", "1h")
        days = max(2, int(math.ceil(
            (global_cfg.get("warmup_bars", 300) + lookback)
            * _interval_minutes(tf) / 1440.0)) + 1)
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
        for i in range(max(scfg.warmup, len(df) - lookback), len(df)):
            if sigset.entries[i]:
                signals.append({
                    "symbol": sym, "direction": scfg.direction,
                    "score": float(score[i]),
                    "entry": float(sigset.entry_prices[i]),
                    "timeframe": tf,
                    "signal_file_hash": sigset.signal_file_hash,
                })
    return {"n_signals": len(signals), "signals": signals,
            "skipped_unapproved": skipped}
