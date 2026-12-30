#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_engine.py — Motor de producción.
Lee scanner_config.yaml y genera señales. No ejecuta backtesting.
La generación de señal delega en scanner_lab.generate_signals.
_is_approved mantiene su comportamiento original: si validation.approved
es False → se ignora el activo. Si no hay validation (legacy) → se permite.
"""
from __future__ import annotations
import os, math
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yaml

from WagnerJunkToys4 import (
    fetch_recent, compute_dog_score, resample_tf,
)
from scanner_lab import (
    generate_signals, SignalConfig, _htf_arrays, _interval_minutes,
)


def load_config(path=None):
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "scanner_config.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No existe {path}. Ejecutá: python run_scanner.py lab")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _days_for(bars, tf_minutes):
    return max(2, int(math.ceil(bars * tf_minutes / 1440.0)) + 1)


def _htf_context(df, htf, threshold, global_cfg=None):
    try:
        df_h = resample_tf(df, htf)
    except Exception:
        return None
    if df_h is None or len(df_h) < 50:
        return None
    h = _htf_arrays(df, df_h, threshold,
                    _interval_minutes(htf), global_cfg)
    h["htf"] = htf
    return h


def _is_approved(acfg):
    """Sin cambios: validation.approved False → ignorar.
    Sin validation (legacy) → permitir."""
    val = acfg.get("validation")
    if isinstance(val, dict) and val.get("approved") is False:
        return False
    return True


def _f(v):
    try:
        v = float(v)
        return None if not np.isfinite(v) else round(v, 6)
    except Exception:
        return None


def analyze_asset_with_diag(df, sym, acfg, global_cfg):
    threshold = float(acfg.get("threshold", 20.0))
    warmup = int(global_cfg.get("warmup_bars", 300))
    lookback = int(global_cfg.get("lookback", 2))
    score = compute_dog_score(df, global_cfg)
    atr = df["atr"].to_numpy(dtype=float) if "atr" in df.columns \
        else np.ones(len(df))
    mtf_cfg = acfg.get("mtf_filter", {}) or {}
    htf = acfg.get("htf")
    htf_ctx = _htf_context(df, htf, threshold, global_cfg) \
        if (htf and mtf_cfg.get("enabled")) else None
    scfg = SignalConfig(
        threshold=threshold,
        direction=acfg.get("direction", "SHORT"),
        htf=htf,
        mtf_enabled=bool(mtf_cfg.get("enabled")),
        mtf_mode=mtf_cfg.get("mode", "none"),
        warmup=warmup, lookback=lookback,
    )
    sigset = generate_signals(df, score, atr, scfg, htf_ctx)
    n = len(df)
    recent = []
    for i in range(max(warmup, n - lookback), n):
        if i < len(sigset.entries) and sigset.entries[i]:
            recent.append({
                "symbol": sym, "direction": scfg.direction,
                "score": _f(score[i]) if i < len(score) else None,
                "confidence": "HIGH" if score[i] < threshold * 0.7 else "MEDIUM",
                "entry": _f(sigset.entry_prices[i]),
                "tp": None, "sl": None,
                "timeframe": acfg.get("timeframe", ""),
                "config_hash": scfg.config_hash(),
                "status": (acfg.get("classification") or {}).get("status",
                                                                 "UNKNOWN"),
                "signal_file_hash": sigset.signal_file_hash,
            })
    last_score = _f(score[-1]) if len(score) else None
    diag = {
        "symbol": sym, "score_last": last_score, "threshold": threshold,
        "distance": round(threshold - last_score, 4) if last_score is not None else None,
        "bars": n, "has_signal": len(recent) > 0,
        "timeframe": acfg.get("timeframe", ""),
        "n_signals_total": sigset.n_signals(),
        "signal_file_hash": sigset.signal_file_hash,
    }
    return recent, diag


def analyze_asset(df, sym, acfg, global_cfg):
    signals, _ = analyze_asset_with_diag(df, sym, acfg, global_cfg)
    return signals


def scan_market(cfg, mode="manual", top_k=None, lookback=2, progress_cb=None):
    global_cfg = cfg.get("global", {}) or {}
    assets = cfg.get("assets", {}) or {}
    signals, per_asset, errors, skipped = [], [], [], []
    scanned = 0
    for key, acfg in assets.items():
        if not acfg.get("enabled", False):
            continue
        if not _is_approved(acfg):
            skipped.append(key)
            continue
        sym = acfg.get("symbol", key)  # config puede usar "symbol|tf" como key
        scanned += 1
        try:
            tf = acfg.get("timeframe", "1h")
            days = _days_for(global_cfg.get("warmup_bars", 300) + lookback,
                             _interval_minutes(tf))
            df = fetch_recent(sym, tf, days=days)
            sigs, diag = analyze_asset_with_diag(df, sym, acfg, global_cfg)
            per_asset.append(diag)
            signals.extend(sigs)
        except Exception as e:
            errors.append({"symbol": sym, "key": key, "error": str(e)})
            per_asset.append({"symbol": sym, "error": str(e)})
        if progress_cb:
            progress_cb(scanned, len(assets))
    if top_k:
        signals.sort(key=lambda s: s.get("score") or 1e9)
        signals = signals[:top_k]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode, "n_signals": len(signals),
        "n_scanned": len(per_asset), "signals": signals,
        "per_asset": per_asset, "errors": errors,
        "skipped_unapproved": skipped,
    }


if __name__ == "__main__":
    cfg = load_config()
    out = scan_market(cfg, mode="manual")
    print(f"Señales: {out['n_signals']} · activos: {out['n_scanned']} · "
          f"saltados: {len(out['skipped_unapproved'])}")
    for s in out["signals"]:
        print(f" {s['symbol']:<12} {s['direction']:<6} "
              f"score={s['score']} entry={s['entry']}")
