#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_lab.py — Laboratorio de gestión sobre el núcleo original.
Incluye _call_fetch_recent: wrapper que adapta la llamada a WagnerJunkToys4.fetch_recent
según su firma real (evita 'multiple values for argument days').
"""
from __future__ import annotations
import os, sys, json, math, itertools, inspect, hashlib
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Literal
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import yaml

from WagnerJunkToys4 import (
    load_config, fetch_recent as _wagner_fetch_recent,
    compute_dog_score, resample_tf,
    compute_metrics, monte_carlo, bootstrap,
    simulate_short_v3,
    costs_v2_roundtrip,
    BASE_DIR, RESULTS_DIR, CACHE_DIR,
)

try:
    from WagnerJunkToys4 import _interval_minutes
except ImportError:
    def _interval_minutes(tf):
        return {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
                "1h": 60, "2h": 120, "4h": 240, "1D": 1440}.get(tf, 60)


# ══════════════════════════════════════════════════════════════════════════
# 0. WRAPPER PARA fetch_recent — adapta la firma real
# ══════════════════════════════════════════════════════════════════════════

def _call_fetch_recent(symbol, timeframe, days, exchange="auto"):
    """
    Llama a WagnerJunkToys4.fetch_recent de forma robusta.

    Inspecciona la firma real y mapea por nombre. Evita conflictos del tipo
    'got multiple values for argument days' cuando days está en posición
    distinta a la esperada.
    """
    fn = _wagner_fetch_recent
    sig = inspect.signature(fn)
    name_map = {
        "symbol": symbol, "sym": symbol,
        "timeframe": timeframe, "tf": timeframe,
        "days": days,
        "exchange": exchange,
    }
    positional = []
    keyword = {}
    for pname, p in sig.parameters.items():
        if p.kind in (inspect.Parameter.VAR_POSITIONAL,
                      inspect.Parameter.VAR_KEYWORD):
            continue
        if pname in name_map:
            if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                positional.append(name_map[pname])
            else:
                keyword[pname] = name_map[pname]
        # parámetros requeridos desconocidos: se dejan al default del wrapper
    return fn(*positional, **keyword)


# ══════════════════════════════════════════════════════════════════════════
# 1. GRIDS CONFIGURABLES
# ══════════════════════════════════════════════════════════════════════════

DEFAULT_GRIDS = {
    "tp_rr": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0],
    "sl_atr": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
    "pl_activation_pct": [0.2, 0.3, 0.5, 0.7, 1.0],
    "pl_distance_pct": [0.1, 0.2, 0.3, 0.5],
    "be_trigger_pct": [0.2, 0.3, 0.5, 0.7, 1.0],
    "be_offset_pct": [0.0, 0.1, 0.2, 0.4],
    "trail_distance_atr": [0.5, 1.0, 1.5, 2.0, 2.5],
    "trail_activation_pct": [0.2, 0.3, 0.5, 0.7, 1.0],
}


def _get_grids(global_cfg: dict) -> dict:
    grids = dict(DEFAULT_GRIDS)
    for k, v in (global_cfg.get("grids") or {}).items():
        if isinstance(v, list) and v:
            grids[k] = v
    return grids


# ══════════════════════════════════════════════════════════════════════════
# 2. SEÑALES — ÚNICA IMPLEMENTACIÓN (delega en compute_dog_score)
# ══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class SignalConfig:
    threshold: float
    direction: str = "SHORT"
    htf: Optional[str] = None
    mtf_enabled: bool = False
    mtf_mode: str = "none"
    warmup: int = 300
    lookback: int = 2

    def config_hash(self) -> str:
        payload = json.dumps(self.__dict__, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


@dataclass
class SignalSet:
    symbol: str
    timeframe: str
    config_hash: str
    timestamps: np.ndarray
    entries: np.ndarray
    entry_prices: np.ndarray
    direction: str
    signal_file_hash: str

    def n_signals(self) -> int:
        return int(self.entries.sum())


def generate_signals(df, score, atr, cfg: SignalConfig, htf_context=None) -> SignalSet:
    n = len(df)
    mask = np.asarray(score, dtype=float) < cfg.threshold
    if cfg.mtf_enabled and htf_context is not None:
        valid = htf_context["valid"]
        if cfg.mtf_mode == "score":
            mask &= valid & (htf_context["score"] < cfg.threshold)
        elif cfg.mtf_mode == "trend":
            mask &= valid & (htf_context["trend"] == -1)
        elif cfg.mtf_mode == "score+trend":
            mask &= valid & (htf_context["score"] < cfg.threshold) \
                    & (htf_context["trend"] == -1)
    mask[:cfg.warmup] = False
    entry_prices = df["close"].to_numpy(dtype=float) if cfg.direction == "SHORT" \
        else df["open"].to_numpy(dtype=float)
    payload = f"{cfg.config_hash()}|{n}|{int(mask.sum())}"
    sfh = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return SignalSet(
        symbol="", timeframe="", config_hash=cfg.config_hash(),
        timestamps=df.index.to_numpy(), entries=mask,
        entry_prices=entry_prices, direction=cfg.direction,
        signal_file_hash=sfh,
    )


# ══════════════════════════════════════════════════════════════════════════
# 3. GESTIÓN — envuelve simulate_short_v3, no lo reemplaza
# ══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class ManagementPolicy:
    label: str
    tp_mode: str = "rr"
    tp_value: float = 2.5
    sl_mode: str = "atr"
    sl_value: float = 2.5
    be_trigger_pct: float = 0.0
    be_offset_pct: float = 0.0
    pl_trigger_pct: float = 0.0
    pl_lock_pct: float = 0.0
    trail_mode: str = "none"
    trail_activation_pct: float = 0.0
    trail_dist_atr: float = 1.5


def policy_to_legacy_params(policy: ManagementPolicy) -> dict:
    return {
        "tp_mode": policy.tp_mode, "tp_value": policy.tp_value,
        "sl_mode": policy.sl_mode, "sl_value": policy.sl_value,
        "be_trigger_pct": policy.be_trigger_pct,
        "be_offset_pct": policy.be_offset_pct,
        "pl_trigger_pct": policy.pl_trigger_pct,
        "pl_lock_pct": policy.pl_lock_pct,
        "trail_mode": policy.trail_mode,
        "trail_activation_pct": policy.trail_activation_pct,
        "trail_dist_atr": policy.trail_dist_atr,
    }


def simulate_management(df, sigset: SignalSet, policy: ManagementPolicy,
                        atr, cost_bps=0.0) -> list:
    params = policy_to_legacy_params(policy)
    return simulate_short_v3(
        df, sigset.entries, sigset.entry_prices,
        atr=atr, direction=sigset.direction,
        **params, cost_bps_roundtrip=cost_bps,
    )


def build_management_variants(grids: dict) -> list:
    variants = []
    for tp in grids["tp_rr"]:
        for sl in grids["sl_atr"]:
            variants.append(ManagementPolicy(
                label=f"tp{tp}_sl{sl}", tp_value=tp, sl_value=sl))
    for a in grids["pl_activation_pct"]:
        for d in grids["pl_distance_pct"]:
            variants.append(ManagementPolicy(
                label=f"pl_{a}_{d}", pl_trigger_pct=a, pl_lock_pct=d))
    for t in grids["be_trigger_pct"]:
        for o in grids["be_offset_pct"]:
            variants.append(ManagementPolicy(
                label=f"be_{t}_{o}", be_trigger_pct=t, be_offset_pct=o))
    for d in grids["trail_distance_atr"]:
        variants.append(ManagementPolicy(
            label=f"trail_imm_{d}", trail_mode="immediate",
            trail_dist_atr=d))
    for a in grids["trail_activation_pct"]:
        for d in grids["trail_distance_atr"]:
            variants.append(ManagementPolicy(
                label=f"trail_act_{a}_{d}", trail_mode="activation",
                trail_activation_pct=a, trail_dist_atr=d))
    for a in grids["pl_activation_pct"][:3]:
        for d in grids["trail_distance_atr"][:3]:
            variants.append(ManagementPolicy(
                label=f"pl_trail_{a}_{d}", pl_trigger_pct=a, pl_lock_pct=0.2,
                trail_mode="activation", trail_activation_pct=0.3,
                trail_dist_atr=d))
    return variants


# ══════════════════════════════════════════════════════════════════════════
# 4. MÉTRICAS — envuelve compute_metrics original
# ══════════════════════════════════════════════════════════════════════════

def compute_trade_metrics(trades: list) -> dict:
    if not trades:
        return {"N": 0, "PF": 0.0, "WR": 0.0, "DD": 0.0, "Exp_bps": 0.0,
                "exit_reason_counts": {}}
    pnls = np.array([t.get("pnl_bps", 0.0) for t in trades], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls < 0]
    wr = len(wins) / len(pnls) * 100
    pf = (wins.sum() / abs(losses.sum())) if losses.sum() != 0 else (
        5.0 if wins.sum() > 0 else 0.0)
    eq = np.cumsum(pnls)
    dd = float(np.max(np.maximum.accumulate(eq) - eq)) if len(eq) else 0.0
    reasons = {}
    for t in trades:
        r = t.get("exit_reason", "unknown")
        reasons[r] = reasons.get(r, 0) + 1
    return {"N": len(trades), "WR": round(wr, 2),
            "PF": round(float(pf), 3),
            "Exp_bps": round(float(pnls.mean()), 3),
            "DD": round(dd, 2),
            "exit_reason_counts": reasons}


# ══════════════════════════════════════════════════════════════════════════
# 5. VALIDACIÓN — PBO determinista, DSR con n_trials
# ══════════════════════════════════════════════════════════════════════════

def cscv_pbo(returns_matrix: np.ndarray, n_blocks: int = 10) -> dict:
    T, N = returns_matrix.shape
    if n_blocks % 2 != 0 or n_blocks < 2 or N < 2:
        return {"pbo": None, "reason": "insuficientes bloques o trials"}
    bs = T // n_blocks
    if bs < 2:
        return {"pbo": None, "reason": "bloques demasiado pequeños"}
    blocks = [returns_matrix[i * bs:(i + 1) * bs] for i in range(n_blocks)]
    lambdas = []
    for is_idx in itertools.combinations(range(n_blocks), n_blocks // 2):
        oos_idx = tuple(set(range(n_blocks)) - set(is_idx))
        is_d = np.vstack([blocks[i] for i in is_idx]).mean(axis=0)
        oos_d = np.vstack([blocks[i] for i in oos_idx]).mean(axis=0)
        best = int(np.argmax(is_d))
        lam = (int(np.sum(oos_d <= oos_d[best])) + 1) / (N + 1)
        lambdas.append(lam)
    pbo = float(np.mean([l <= 0.5 for l in lambdas]))
    return {"pbo": round(pbo, 4), "n_blocks": n_blocks,
            "n_trials": N, "lambdas": [round(l, 4) for l in lambdas]}


def dsr(sharpe: float, n_obs: int, n_trials: Optional[int],
        skew: float = 0.0, kurtosis: float = 3.0) -> dict:
    if n_obs < 2 or n_trials is None or n_trials < 1:
        return {"dsr": None, "dsr_status": "insufficient_inputs"}
    from math import sqrt, log
    from statistics import NormalDist
    euler = 0.5772156649
    emc = euler + log(log(n_trials)) if n_trials > 1 else euler
    sr0 = (1 - euler) * emc
    denom = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe ** 2
    if denom <= 0:
        return {"dsr": None, "dsr_status": "degenerate"}
    z = (sharpe - sr0) * sqrt(n_obs - 1) / sqrt(denom)
    return {"dsr": round(NormalDist().cdf(z), 4), "dsr_n_trials": n_trials}


# ══════════════════════════════════════════════════════════════════════════
# 6. ORQUESTACIÓN — usa _call_fetch_recent en TODAS las llamadas
# ══════════════════════════════════════════════════════════════════════════

def run_full_lab(symbols=None, days=365, timeframes=None, exchange="auto",
                 quick=False, config_out=None, output_dir=None,
                 min_trades=30) -> dict:
    cfg = load_config()
    symbols = symbols or cfg.get("symbols", ["XRP/USDT", "DOGE/USDT"])
    timeframes = timeframes or cfg.get("timeframes", ["1m", "5m"])
    out_dir = output_dir or os.path.join(RESULTS_DIR, "scanner_lab")
    os.makedirs(out_dir, exist_ok=True)
    grids = _get_grids(cfg.get("global", {}) or {})

    report = {"version": "5.1-nucleo-preservado",
              "generated_at": datetime.now(timezone.utc).isoformat(),
              "assets": [], "management_matrix": []}

    for sym in symbols:
        for tf in timeframes:
            df = _call_fetch_recent(sym, tf, days, exchange)
            if df is None or len(df) < 100:
                continue
            score = compute_dog_score(df, cfg)
            atr = df["atr"].to_numpy(dtype=float) if "atr" in df.columns \
                else np.ones(len(df))
            scfg = SignalConfig(
                threshold=cfg.get("score_threshold", 20.0),
                direction=cfg.get("direction", "SHORT"),
                warmup=cfg.get("warmup_bars", 300))
            sigset = generate_signals(df, score, atr, scfg)
            sigset.symbol, sigset.timeframe = sym, tf

            base = ManagementPolicy(
                label="base_original",
                tp_value=cfg.get("tp_value", 2.5),
                sl_value=cfg.get("sl_value", 2.5))
            trades_base = simulate_management(df, sigset, base, atr)
            m_base = compute_trade_metrics(trades_base)

            variants_results = []
            for pol in build_management_variants(grids):
                tr = simulate_management(df, sigset, pol, atr)
                variants_results.append({
                    "policy": pol.label,
                    "metrics": compute_trade_metrics(tr),
                })

            report["assets"].append({
                "symbol": sym, "timeframe": tf,
                "signal_file_hash": sigset.signal_file_hash,
                "n_signals": sigset.n_signals(),
                "base_metrics": m_base,
                "variants": variants_results,
            })

    jpath = os.path.join(out_dir, "research_report.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    return report


if __name__ == "__main__":
    run_full_lab()
