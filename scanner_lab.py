#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_lab.py — Laboratorio exhaustivo de investigación de gestión de posiciones.

Incluye:
  · Estudio INDEPENDIENTE por timeframe (1m..1D): cada TF se analiza por separado.
  · Ranking por timeframe y conclusión textual sobre edge/ruido.
  · MTF como capa POSTERIOR: solo se evalúa después del estudio individual y se
    compara contra el mejor TF base del mismo activo.
  · SignalSet congelado + signal_file_hash (misma señal para todas las variantes).
  · Grid Search configurable de TP/SL/Profit Lock/Break Even/Trailing.
  · WFO con separación temporal, CSCV/PBO determinista, DSR con n_trials.
  · Clasificación multiestado y reportes JSON/TXT/MD/YAML.

No modifica WagnerJunkToys4.py. No crea módulos nuevos.
"""
from __future__ import annotations
import os, sys, json, math, itertools
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Optional, Literal
import hashlib
import numpy as np
import pandas as pd
import yaml

from WagnerJunkToys4 import (
    load_config, fetch_recent, compute_dog_score,
    resample_tf, compute_metrics, monte_carlo, bootstrap,
    BASE_DIR, RESULTS_DIR, CACHE_DIR,
)

try:
    from WagnerJunkToys4 import _interval_minutes
except ImportError:
    def _interval_minutes(tf):
        mapping = {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
                   "1h": 60, "2h": 120, "4h": 240, "6h": 360, "8h": 480,
                   "12h": 720, "1D": 1440, "1d": 1440}
        return mapping.get(tf, 60)


# ══════════════════════════════════════════════════════════════════════════
# 1. TIMEFRAMES Y GRIDS CONFIGURABLES
# ══════════════════════════════════════════════════════════════════════════

DEFAULT_TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "1D"]

DEFAULT_GRIDS = {
    "tp_rr": [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0],
    "tp_pct": [0.5, 1.0, 1.5, 2.0],
    "sl_atr": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
    "sl_pct": [0.5, 1.0, 1.5, 2.0],
    "pl_activation_pct": [0.2, 0.3, 0.5, 0.7, 1.0],
    "pl_distance_pct": [0.1, 0.2, 0.3, 0.5],
    "be_trigger_pct": [0.2, 0.3, 0.5, 0.7, 1.0],
    "be_offset_pct": [0.0, 0.1, 0.2, 0.4],
    "trail_distance_atr": [0.5, 1.0, 1.5, 2.0, 2.5],
    "trail_distance_pct": [0.3, 0.5, 0.8, 1.2],
    "trail_activation_pct": [0.2, 0.3, 0.5, 0.7, 1.0],
    "trail_activation_atr": [0.5, 0.75, 1.0, 1.5, 2.0],
    "trail_activation_rr": [0.5, 1.0, 1.5, 2.0],
    "trail_activation_fixed": [0.0, 0.2, 0.5],
}


def _get_grids(global_cfg: dict) -> dict:
    grids = dict(DEFAULT_GRIDS)
    overrides = global_cfg.get("grids") or {}
    for k, v in overrides.items():
        if isinstance(v, list) and v:
            grids[k] = v
    return grids


# ══════════════════════════════════════════════════════════════════════════
# 2. SIGNAL LAYER — única implementación de señal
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


def generate_signals(df: pd.DataFrame, score: np.ndarray,
                     atr: np.ndarray, cfg: SignalConfig,
                     htf_context: Optional[dict] = None) -> SignalSet:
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


def _htf_arrays(df, df_h, threshold, htf_minutes, cfg=None):
    """Alinea HTF al índice del TF base. Si df_h no tiene score, lo calcula."""
    if "score" not in df_h.columns:
        df_h = df_h.copy()
        try:
            df_h["score"] = compute_dog_score(df_h, cfg or {})
        except Exception:
            df_h["score"] = 50.0
        s = df_h["score"].to_numpy(dtype=float)
        grad = np.gradient(s) if len(s) > 1 else np.zeros_like(s)
        df_h["trend"] = np.where(grad < 0, -1, np.where(grad > 0, 1, 0))
    h = df_h.reindex(df.index, method="ffill")
    score = h["score"].to_numpy(dtype=float) \
        if "score" in h.columns else np.full(len(df), 50.0)
    trend = h["trend"].to_numpy(dtype=int) \
        if "trend" in h.columns else np.zeros(len(df), dtype=int)
    valid = np.isfinite(score) & (np.arange(len(df)) >= 50)
    return {"score": score, "trend": trend, "valid": valid, "htf": None}


# ══════════════════════════════════════════════════════════════════════════
# 3. EXIT POLICY — gestión de posiciones
# ══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class TPRule:
    mode: Literal["rr", "pct", "none"] = "rr"
    value: float = 2.5


@dataclass(frozen=True)
class SLRule:
    mode: Literal["atr", "pct"] = "atr"
    value: float = 2.5


@dataclass(frozen=True)
class PLRule:
    trigger_pct: float = 0.3
    lock_pct: float = 0.2


@dataclass(frozen=True)
class BERule:
    trigger_pct: float = 0.3
    offset_pct: float = 0.1


@dataclass(frozen=True)
class TrailRule:
    mode: Literal["none", "immediate", "activation"] = "none"
    activation_kind: Optional[Literal["pct", "atr", "rr", "fixed"]] = None
    activation_value: float = 0.0
    distance_kind: Literal["pct", "atr"] = "atr"
    distance_value: float = 1.5


@dataclass(frozen=True)
class ExitPolicy:
    policy_id: str = ""
    label: str = "baseline"
    tp: Optional[TPRule] = None
    sl: SLRule = SLRule()
    profit_lock: Optional[PLRule] = None
    break_even: Optional[BERule] = None
    trailing: Optional[TrailRule] = None
    priority: tuple = ("sl", "tp", "break_even", "profit_lock", "trailing")

    def __post_init__(self):
        if not self.policy_id:
            payload = json.dumps(self.__dict__, sort_keys=True, default=str)
            object.__setattr__(self, "policy_id",
                               hashlib.sha256(payload.encode()).hexdigest()[:12])


@dataclass
class TradeRecord:
    entry_idx: int
    entry_time: object
    entry_price: float
    exit_idx: Optional[int] = None
    exit_time: object = None
    exit_price: Optional[float] = None
    exit_reason: str = ""
    pnl_bps: float = 0.0
    mfe_bps: float = 0.0
    mae_bps: float = 0.0
    time_to_tp: Optional[int] = None
    time_to_sl: Optional[int] = None
    time_to_be: Optional[int] = None
    time_to_pl: Optional[int] = None
    time_to_trail: Optional[int] = None
    max_floating_profit_bps: float = 0.0
    max_floating_loss_bps: float = 0.0
    pl_active: bool = False
    be_active: bool = False
    trail_active: bool = False


def simulate_policy(df: pd.DataFrame, signals: SignalSet, policy: ExitPolicy,
                    atr: np.ndarray, cost_bps_roundtrip: float = 0.0) -> list:
    """Event-driven. SHORT/LONG simétrico."""
    trades = []
    n = len(df)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    idx = df.index.to_numpy()
    short = signals.direction == "SHORT"
    for i in range(n):
        if not signals.entries[i]:
            continue
        entry = signals.entry_prices[i]
        atr_i = float(atr[i]) if i < len(atr) and np.isfinite(atr[i]) else 0.0
        if atr_i <= 0:
            continue
        if short:
            sl_price = entry + policy.sl.value * atr_i \
                if policy.sl.mode == "atr" else entry * (1 + policy.sl.value / 100)
            tp_price = None
            if policy.tp and policy.tp.mode != "none":
                tp_price = entry - policy.tp.value * atr_i \
                    if policy.tp.mode == "rr" else entry * (1 - policy.tp.value / 100)
        else:
            sl_price = entry - policy.sl.value * atr_i \
                if policy.sl.mode == "atr" else entry * (1 - policy.sl.value / 100)
            tp_price = None
            if policy.tp and policy.tp.mode != "none":
                tp_price = entry + policy.tp.value * atr_i \
                    if policy.tp.mode == "rr" else entry * (1 + policy.tp.value / 100)
        tr = TradeRecord(entry_idx=i, entry_time=idx[i], entry_price=entry)
        trail_ready = policy.trailing is not None and \
            policy.trailing.mode == "immediate"
        best = entry
        for j in range(i + 1, n):
            h, l = high[j], low[j]
            fav = (entry - l) / entry * 1e4 if short else (h - entry) / entry * 1e4
            adv = (h - entry) / entry * 1e4 if short else (entry - l) / entry * 1e4
            tr.max_floating_profit_bps = max(tr.max_floating_profit_bps, fav)
            tr.max_floating_loss_bps = min(tr.max_floating_loss_bps, -adv)
            best = min(best, l) if short else max(best, h)
            if (short and h >= sl_price) or (not short and l <= sl_price):
                tr.exit_reason, tr.exit_price, tr.exit_idx = "sl", sl_price, j
                tr.time_to_sl = j - i
                break
            if tp_price is not None and (
                    (short and l <= tp_price) or (not short and h >= tp_price)):
                tr.exit_reason, tr.exit_price, tr.exit_idx = "tp", tp_price, j
                tr.time_to_tp = j - i
                break
            if policy.break_even and not tr.be_active:
                trig = entry * (1 - policy.break_even.trigger_pct / 100) if short \
                    else entry * (1 + policy.break_even.trigger_pct / 100)
                if (short and l <= trig) or (not short and h >= trig):
                    tr.be_active = True
                    tr.time_to_be = j - i
                    off = entry * (1 - policy.break_even.offset_pct / 100) if short \
                        else entry * (1 + policy.break_even.offset_pct / 100)
                    sl_price = min(sl_price, off) if short else max(sl_price, off)
            if policy.profit_lock and not tr.pl_active:
                trig = entry * (1 - policy.profit_lock.trigger_pct / 100) if short \
                    else entry * (1 + policy.profit_lock.trigger_pct / 100)
                if (short and l <= trig) or (not short and h >= trig):
                    tr.pl_active = True
                    tr.time_to_pl = j - i
                    lock = entry * (1 - policy.profit_lock.lock_pct / 100) if short \
                        else entry * (1 + policy.profit_lock.lock_pct / 100)
                    sl_price = min(sl_price, lock) if short else max(sl_price, lock)
            if policy.trailing and policy.trailing.mode != "none":
                if not trail_ready:
                    a = policy.trailing
                    if a.activation_kind == "pct":
                        trail_ready = fav >= a.activation_value * 100
                    elif a.activation_kind in ("atr", "rr"):
                        trail_ready = abs(entry - best) >= a.activation_value * atr_i
                    elif a.activation_kind == "fixed":
                        trail_ready = fav >= a.activation_value
                if trail_ready:
                    if not tr.trail_active:
                        tr.trail_active, tr.time_to_trail = True, j - i
                    if policy.trailing.distance_kind == "atr":
                        dist = policy.trailing.distance_value * atr_i
                    else:
                        dist = best * policy.trailing.distance_value / 100
                    trail_stop = best + dist if short else best - dist
                    sl_price = min(sl_price, trail_stop) if short \
                        else max(sl_price, trail_stop)
        if tr.exit_idx is None:
            tr.exit_reason, tr.exit_price, tr.exit_idx = "eod", close[-1], n - 1
        tr.pnl_bps = (((entry - tr.exit_price) if short
                       else (tr.exit_price - entry)) / entry * 1e4) - cost_bps_roundtrip
        trades.append(tr)
    return trades


def build_grid_variants(grids: dict) -> list:
    variants = []
    sl_options = [SLRule("atr", v) for v in grids["sl_atr"]] + \
                 [SLRule("pct", v) for v in grids["sl_pct"]]
    tp_options = [None] + [TPRule("rr", v) for v in grids["tp_rr"]] + \
                 [TPRule("pct", v) for v in grids["tp_pct"]]
    pl_options = [None] + [PLRule(a, d) for a in grids["pl_activation_pct"]
                           for d in grids["pl_distance_pct"]]
    be_options = [None] + [BERule(t, o) for t in grids["be_trigger_pct"]
                           for o in grids["be_offset_pct"]]
    trail_options = [None, TrailRule("immediate", None, 0.0, "atr", 1.5)]
    for d in grids["trail_distance_atr"]:
        trail_options.append(TrailRule("immediate", None, 0.0, "atr", d))
    for d in grids["trail_distance_pct"]:
        trail_options.append(TrailRule("immediate", None, 0.0, "pct", d))
    for a in grids["trail_activation_pct"]:
        for d in grids["trail_distance_atr"]:
            trail_options.append(TrailRule("activation", "pct", a, "atr", d))
    for a in grids["trail_activation_atr"]:
        for d in grids["trail_distance_atr"]:
            trail_options.append(TrailRule("activation", "atr", a, "atr", d))
    for a in grids["trail_activation_rr"]:
        for d in grids["trail_distance_atr"]:
            trail_options.append(TrailRule("activation", "rr", a, "atr", d))
    for a in grids["trail_activation_fixed"]:
        for d in grids["trail_distance_atr"]:
            trail_options.append(TrailRule("activation", "fixed", a, "atr", d))
    for sl in sl_options[:4]:
        for tp in tp_options[:4]:
            variants.append(ExitPolicy(
                label=f"tp{tp.value if tp else 'none'}_sl{sl.value}_{sl.mode}",
                tp=tp, sl=sl))
    for pl in pl_options[:6]:
        for be in be_options[:4]:
            variants.append(ExitPolicy(
                label=f"pl{pl.trigger_pct if pl else 'none'}_be{be.trigger_pct if be else 'none'}",
                sl=SLRule("atr", 2.5), profit_lock=pl, break_even=be))
    for trail in trail_options[:10]:
        variants.append(ExitPolicy(
            label=f"trail_{trail.mode}_{trail.activation_kind}_{trail.distance_value}",
            sl=SLRule("atr", 2.5), trailing=trail))
    for pl in pl_options[:3]:
        for trail in trail_options[:5]:
            variants.append(ExitPolicy(
                label=f"pl_trail_{trail.mode}_{trail.distance_value}",
                sl=SLRule("atr", 2.5), profit_lock=pl, trailing=trail))
    for be in be_options[:3]:
        for trail in trail_options[:5]:
            variants.append(ExitPolicy(
                label=f"be_trail_{trail.mode}_{trail.distance_value}",
                sl=SLRule("atr", 2.5), break_even=be, trailing=trail))
    for pl in pl_options[:2]:
        for be in be_options[:2]:
            for trail in trail_options[:4]:
                variants.append(ExitPolicy(
                    label=f"pl_be_trail_{trail.mode}_{trail.distance_value}",
                    sl=SLRule("atr", 2.5), profit_lock=pl,
                    break_even=be, trailing=trail))
    return variants


# ══════════════════════════════════════════════════════════════════════════
# 4. MÉTRICAS DE GESTIÓN
# ══════════════════════════════════════════════════════════════════════════

def compute_management_metrics(trades: list) -> dict:
    n = len(trades)
    if n == 0:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0, "DD": 0.0,
                "Calmar": None, "Avg_MFE_bps": 0.0, "Avg_MAE_bps": 0.0,
                "exit_reason_counts": {}}
    pnls = np.array([t.pnl_bps for t in trades], dtype=float)
    wins, losses = pnls[pnls > 0], pnls[pnls < 0]
    wr = len(wins) / n * 100
    pf = (wins.sum() / abs(losses.sum())) if losses.sum() != 0 else (
        5.0 if wins.sum() > 0 else 0.0)
    eq = np.cumsum(pnls)
    peak = np.maximum.accumulate(eq)
    dd = float(np.max(peak - eq)) if len(eq) else 0.0
    calmar = (float(pnls.sum()) / dd) if dd > 0 else None
    reasons = {}
    for t in trades:
        reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
    return {"N": n, "WR": round(wr, 2), "PF": round(float(pf), 3),
            "Exp_bps": round(float(pnls.mean()), 3), "DD": round(dd, 2),
            "Calmar": round(calmar, 3) if calmar is not None else None,
            "Avg_MFE_bps": round(float(np.mean([t.mfe_bps for t in trades])), 2),
            "Avg_MAE_bps": round(float(np.mean([t.mae_bps for t in trades])), 2),
            "exit_reason_counts": reasons}


# ══════════════════════════════════════════════════════════════════════════
# 5. VALIDACIÓN ESTADÍSTICA
# ══════════════════════════════════════════════════════════════════════════

def cscv_pbo(returns_matrix: np.ndarray, n_blocks: int = 10) -> dict:
    T, N = returns_matrix.shape
    if n_blocks % 2 != 0 or n_blocks < 2:
        raise ValueError("n_blocks debe ser par >= 2")
    if N < 2:
        return {"pbo": None, "n_blocks": n_blocks, "n_trials": N,
                "reason": "n_trials < 2"}
    bs = T // n_blocks
    if bs < 2:
        return {"pbo": None, "n_blocks": n_blocks, "n_trials": N,
                "reason": "blocks demasiado pequeños"}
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
    """DSR (Bailey-López de Prado 2014). Si n_trials=None → dsr=None."""
    if n_obs < 2 or n_trials is None or n_trials < 1:
        return {"dsr": None, "dsr_status": "not_implemented_or_no_trials",
                "dsr_n_trials": n_trials,
                "reason": "n_trials no disponible o n_obs insuficiente"}
    from math import sqrt, log
    from statistics import NormalDist
    euler = 0.5772156649
    emc = euler + log(log(n_trials)) if n_trials > 1 else euler
    sr0 = (1 - euler) * emc
    denom = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe ** 2
    if denom <= 0:
        return {"dsr": None, "dsr_status": "degenerate_denominator",
                "dsr_n_trials": n_trials}
    z = (sharpe - sr0) * sqrt(n_obs - 1) / sqrt(denom)
    return {"dsr": round(NormalDist().cdf(z), 4), "dsr_n_trials": n_trials,
            "dsr_inputs": {"sharpe": sharpe, "n_obs": n_obs,
                           "skew": skew, "kurtosis": kurtosis}}


def bootstrap_expectancy_ci(pnls: np.ndarray, n_boot: int = 2000,
                            seed: int = 42) -> dict:
    if len(pnls) < 2:
        return {"exp_p05": None, "exp_p50": None, "exp_p95": None}
    rng = np.random.default_rng(seed)
    means = [rng.choice(pnls, size=len(pnls), replace=True).mean()
             for _ in range(n_boot)]
    return {"exp_p05": round(float(np.percentile(means, 5)), 2),
            "exp_p50": round(float(np.percentile(means, 50)), 2),
            "exp_p95": round(float(np.percentile(means, 95)), 2)}


# ══════════════════════════════════════════════════════════════════════════
# 6. CLASIFICACIÓN
# ══════════════════════════════════════════════════════════════════════════

class Status(str, Enum):
    APROBADO = "APROBADO"
    CANDIDATO_ALTA_PRECISION = "CANDIDATO_ALTA_PRECISION"
    MUESTRA_INSUFICIENTE = "MUESTRA_INSUFICIENTE"
    RIESGO_SOBREAJUSTE = "RIESGO_SOBREAJUSTE"
    EXPERIMENTAL = "EXPERIMENTAL"
    RECHAZADO = "RECHAZADO"


def required_oos_trades(signal_rate_oos: float, target: int = 60) -> int:
    if signal_rate_oos <= 0:
        return target
    return max(target, int(math.ceil(target / signal_rate_oos)))


def classify(validation: dict, metrics: dict, wfo: dict,
             required_oos: int = 60) -> dict:
    n_oos = int(validation.get("n_oos", 0))
    pbo = validation.get("pbo")
    pf_oos = float(validation.get("pf_oos", 0) or 0)
    pf_is = float(metrics.get("is", {}).get("PF", 0) or 0)
    reasons, missing = [], []
    if n_oos < required_oos:
        reasons.append(f"Muestra OOS insuficiente: {n_oos} < {required_oos}")
        missing.append(f"Ampliar histórico para alcanzar {required_oos} trades OOS")
        return {"status": Status.MUESTRA_INSUFICIENTE.value, "approved": False,
                "reasons": reasons, "missing_evidence": missing,
                "recommendation": "Ampliar OOS; no aprobar automáticamente."}
    if pbo is not None and pbo > 0.5 and pf_is < 1.0:
        reasons.append(f"PBO alto ({pbo}) + IS negativo (PF IS={pf_is})")
        return {"status": Status.RIESGO_SOBREAJUSTE.value, "approved": False,
                "reasons": reasons,
                "missing_evidence": ["Reducir n_trials o ampliar OOS"],
                "recommendation": "Riesgo de sobreajuste; revisar selección."}
    if pbo is not None and pbo > 0.5:
        reasons.append(f"PBO alto ({pbo}) con IS positivo")
        return {"status": Status.CANDIDATO_ALTA_PRECISION.value, "approved": False,
                "reasons": reasons,
                "missing_evidence": ["Más OOS o menos trials para reducir PBO"],
                "recommendation": "Candidato; conservar pero no aprobar."}
    if wfo.get("n_folds_valid", 0) == 0 or wfo.get("consistency") == "UNKNOWN":
        reasons.append("WFO sin folds válidos")
        return {"status": Status.EXPERIMENTAL.value, "approved": False,
                "reasons": reasons,
                "missing_evidence": ["Recalcular WFO con más folds"],
                "recommendation": "Experimental; no usar en producción."}
    if pf_oos >= 1.2:
        reasons.append(f"Cumple PF OOS={pf_oos}, PBO={pbo}, n_oos={n_oos}")
        return {"status": Status.APROBADO.value, "approved": True,
                "reasons": reasons, "missing_evidence": [],
                "recommendation": "Aprobado para producción."}
    reasons.append(f"PF OOS={pf_oos} < 1.2")
    return {"status": Status.RECHAZADO.value, "approved": False,
            "reasons": reasons, "missing_evidence": [],
            "recommendation": "Sin edge suficiente."}


# ══════════════════════════════════════════════════════════════════════════
# 7. WFO
# ══════════════════════════════════════════════════════════════════════════

def wfo_lab(df, score, atr_arr, cfg, min_is_trades=30,
            min_oos_trades=10, n_folds=5) -> dict:
    n = len(df)
    edges = np.linspace(0, n, n_folds + 1, dtype=int)
    folds = []
    for k in range(n_folds - 1):
        is_s, is_e = edges[k], edges[k + 1]
        oos_s, oos_e = edges[k + 1], min(edges[k + 2], n)
        if is_e - is_s < min_is_trades or oos_e - oos_s < min_oos_trades:
            continue
        sig_is = generate_signals(df.iloc[is_s:is_e], score[is_s:is_e],
                                  atr_arr[is_s:is_e], cfg)
        sig_oos = generate_signals(df.iloc[oos_s:oos_e], score[oos_s:oos_e],
                                   atr_arr[oos_s:oos_e], cfg)
        if sig_is.n_signals() == 0 or sig_oos.n_signals() == 0:
            continue
        pol = ExitPolicy(label="wfo_base", tp=TPRule("rr", 2.5),
                         sl=SLRule("atr", 2.5))
        tr_is = simulate_policy(df.iloc[is_s:is_e], sig_is, pol,
                                atr_arr[is_s:is_e])
        tr_oos = simulate_policy(df.iloc[oos_s:oos_e], sig_oos, pol,
                                 atr_arr[oos_s:oos_e])
        m_is = compute_management_metrics(tr_is)
        m_oos = compute_management_metrics(tr_oos)
        folds.append({"fold": k, "n_is": m_is["N"], "n_oos": m_oos["N"],
                      "pf_is": m_is["PF"], "pf_oos": m_oos["PF"],
                      "exp_is": m_is["Exp_bps"], "exp_oos": m_oos["Exp_bps"]})
    if not folds:
        return {"n_folds_valid": 0, "consistency": "UNKNOWN"}
    oos_pf = np.mean([f["pf_oos"] for f in folds])
    oos_pf_std = np.std([f["pf_oos"] for f in folds])
    is_pf = np.mean([f["pf_is"] for f in folds])
    degradation = oos_pf / is_pf if is_pf != 0 else 0.0
    cons = "HIGH" if (oos_pf_std < 0.3 and degradation > 0.8) else (
        "LOW" if oos_pf_std > 0.8 or degradation < 0.4 else "MEDIUM")
    return {"n_folds_valid": len(folds), "folds": folds,
            "oos_pf_mean": round(float(oos_pf), 3),
            "oos_pf_std": round(float(oos_pf_std), 3),
            "is_pf_mean": round(float(is_pf), 3),
            "degradation_ratio": round(float(degradation), 3),
            "consistency": cons}


# ══════════════════════════════════════════════════════════════════════════
# 8. ESTUDIO INDEPENDIENTE POR TIMEFRAME
# ══════════════════════════════════════════════════════════════════════════

def analyze_single_timeframe(symbol: str, tf: str, days: int,
                             cfg: dict, grids: dict,
                             min_trades: int = 30,
                             run_variants: bool = True,
                             run_wfo: bool = True,
                             run_pbo: bool = True) -> dict:
    global_cfg = cfg.get("global", {}) or {}
    df = fetch_recent(symbol, tf, days=days,
                      exchange=cfg.get("exchange", "auto"))
    if df is None or len(df) < 100:
        return {"symbol": symbol, "timeframe": tf,
                "error": "datos insuficientes"}
    score = compute_dog_score(df, cfg)
    atr = df["atr"].to_numpy(dtype=float) if "atr" in df.columns \
        else np.ones(len(df))
    scfg = SignalConfig(
        threshold=cfg.get("score_threshold", 20.0),
        direction=cfg.get("direction", "SHORT"),
        warmup=global_cfg.get("warmup_bars", 300),
    )
    sigset = generate_signals(df, score, atr, scfg)
    sigset.symbol, sigset.timeframe = symbol, tf
    n_signals = sigset.n_signals()

    # base
    base_pol = ExitPolicy(label="base", tp=TPRule("rr", 2.5),
                          sl=SLRule("atr", 2.5))
    tr_all = simulate_policy(df, sigset, base_pol, atr)
    m_all = compute_management_metrics(tr_all)

    # IS/OOS split temporal
    split = int(len(df) * 0.7)
    tr_is = [t for t in tr_all if t.entry_idx < split]
    tr_oos = [t for t in tr_all if t.entry_idx >= split]
    m_is = compute_management_metrics(tr_is)
    m_oos = compute_management_metrics(tr_oos)

    # WFO
    wfo = wfo_lab(df, score, atr, scfg,
                  min_is_trades=min_trades) if run_wfo \
        else {"n_folds_valid": 0, "consistency": "UNKNOWN"}

    # Variantes de gestión sobre la MISMA señal
    variants_to_sim = build_grid_variants(grids) if run_variants else [
        base_pol,
        ExitPolicy(label="tp1", tp=TPRule("rr", 1.0), sl=SLRule("atr", 2.5)),
        ExitPolicy(label="tp4", tp=TPRule("rr", 4.0), sl=SLRule("atr", 2.5)),
        ExitPolicy(label="pl", sl=SLRule("atr", 2.5),
                   profit_lock=PLRule(0.3, 0.2)),
        ExitPolicy(label="trail", sl=SLRule("atr", 2.5),
                   trailing=TrailRule("immediate", None, 0.0, "atr", 1.5)),
    ]
    variants_results = []
    trades_per_variant = []
    for pol in variants_to_sim:
        tr_v = simulate_policy(df, sigset, pol, atr)
        trades_per_variant.append(tr_v)
        variants_results.append({
            "policy_id": pol.policy_id, "label": pol.label,
            "metrics": compute_management_metrics(tr_v),
        })

    # PBO sobre matriz de retornos por barra
    pbo_result = {"pbo": None, "reason": "PBO no ejecutado"}
    if run_pbo and len(df) >= 20 and len(variants_to_sim) >= 2:
        n_bars = len(df)
        matrix = np.zeros((n_bars, len(variants_to_sim)), dtype=float)
        for k, tr_list in enumerate(trades_per_variant):
            for t in tr_list:
                if t.exit_idx is not None and 0 <= t.exit_idx < n_bars:
                    matrix[t.exit_idx, k] += t.pnl_bps
        if np.count_nonzero(matrix) >= 20:
            pbo_result = cscv_pbo(matrix, n_blocks=10)
        else:
            pbo_result = {"pbo": None,
                          "reason": "muy pocos trades para CSCV"}

    # DSR con n_trials = número de variantes
    pnls_all = np.array([t.pnl_bps for t in tr_all], dtype=float)
    if len(pnls_all) > 1 and pnls_all.std() > 0:
        sharpe_proxy = float(pnls_all.mean() / pnls_all.std())
    else:
        sharpe_proxy = 0.0
    n_trials_dsr = max(1, len(variants_to_sim))
    dsr_result = dsr(sharpe_proxy, m_all["N"], n_trials_dsr)

    req_oos = required_oos_trades(n_signals / max(len(df), 1))
    validation = {
        "n_oos": m_oos["N"], "pf_oos": m_oos["PF"],
        "pbo": pbo_result.get("pbo"), "pbo_detail": pbo_result,
        "dsr": dsr_result.get("dsr"), "dsr_detail": dsr_result,
        "n_trades": m_all["N"],
    }
    cls = classify(validation, {"is": {"PF": m_is["PF"]}}, wfo,
                   required_oos=req_oos)

    return {
        "symbol": symbol, "timeframe": tf,
        "signal_file_hash": sigset.signal_file_hash,
        "n_signals": n_signals,
        "metrics_full": m_all, "metrics_is": m_is, "metrics_oos": m_oos,
        "validation": validation, "wfo": wfo,
        "classification": cls, "variants": variants_results,
    }


def timeframe_ranking(tf_results: list) -> list:
    ranked = []
    for r in tf_results:
        if "error" in r:
            continue
        m = r.get("metrics_full", {})
        ranked.append({
            "timeframe": r["timeframe"],
            "N": m.get("N", 0), "PF": m.get("PF", 0),
            "WR": m.get("WR", 0), "DD": m.get("DD", 0),
            "Calmar": m.get("Calmar"),
            "status": r.get("classification", {}).get("status"),
            "signal_file_hash": r.get("signal_file_hash"),
        })
    ranked.sort(key=lambda x: (
        x["status"] == "APROBADO",
        x["PF"] or 0,
        -(x["DD"] or 0),
        x["N"] or 0,
    ), reverse=True)
    return ranked


def compare_timeframes(symbol: str, tf_results: list) -> dict:
    ranked = timeframe_ranking(tf_results)
    if not ranked:
        return {"symbol": symbol, "conclusion": "sin resultados",
                "ranking": [], "edge_timeframes": [], "noise_timeframes": []}
    edge_tfs = [r["timeframe"] for r in ranked
                if r["status"] in ("APROBADO", "CANDIDATO_ALTA_PRECISION")]
    noise_tfs = [r["timeframe"] for r in ranked
                 if r["status"] in ("RECHAZADO", "MUESTRA_INSUFICIENTE")]
    conclusion = (
        f"{symbol}: edge en {edge_tfs or 'ningún TF'}; "
        f"ruido/muestra insuficiente en {noise_tfs or 'ninguno'}."
    )
    return {"symbol": symbol, "ranking": ranked,
            "edge_timeframes": edge_tfs, "noise_timeframes": noise_tfs,
            "conclusion": conclusion}


# ══════════════════════════════════════════════════════════════════════════
# 9. MTF POSTERIOR — solo si supera base individual
# ══════════════════════════════════════════════════════════════════════════

def analyze_mtf_combination(symbol: str, base_tf: str, htf: str,
                            days: int, cfg: dict,
                            base_result: dict) -> dict:
    global_cfg = cfg.get("global", {}) or {}
    df = fetch_recent(symbol, base_tf, days=days,
                      exchange=cfg.get("exchange", "auto"))
    if df is None or len(df) < 100:
        return {"symbol": symbol, "mtf": f"{htf}->{base_tf}",
                "error": "datos insuficientes"}
    df_h = resample_tf(df, htf)
    if df_h is None or len(df_h) < 50:
        return {"symbol": symbol, "mtf": f"{htf}->{base_tf}",
                "error": "HTF insuficiente"}
    threshold = cfg.get("score_threshold", 20.0)
    htf_ctx = _htf_arrays(df, df_h, threshold,
                          _interval_minutes(htf), cfg)
    score = compute_dog_score(df, cfg)
    atr = df["atr"].to_numpy(dtype=float) if "atr" in df.columns \
        else np.ones(len(df))
    scfg = SignalConfig(
        threshold=threshold,
        direction=cfg.get("direction", "SHORT"),
        mtf_enabled=True, mtf_mode="trend", htf=htf,
        warmup=global_cfg.get("warmup_bars", 300),
    )
    sigset = generate_signals(df, score, atr, scfg, htf_ctx)
    tr = simulate_policy(df, sigset,
                         ExitPolicy(label="mtf_base",
                                    tp=TPRule("rr", 2.5),
                                    sl=SLRule("atr", 2.5)), atr)
    m_mtf = compute_management_metrics(tr)
    base_m = base_result.get("metrics_full", {})
    base_pf = base_m.get("PF", 0) or 0
    base_dd = base_m.get("DD", 0) or 0
    pf_delta = (m_mtf["PF"] - base_pf) if base_pf else None
    dd_delta = (m_mtf["DD"] - base_dd) if base_dd else None
    improves = (pf_delta is not None and pf_delta > 0 and
                (dd_delta is None or dd_delta <= 0))
    return {
        "symbol": symbol, "mtf": f"{htf}->{base_tf}",
        "signal_file_hash": sigset.signal_file_hash,
        "n_signals": sigset.n_signals(),
        "metrics": m_mtf,
        "base_timeframe": base_tf, "base_metrics": base_m,
        "pf_delta_vs_base": round(pf_delta, 3) if pf_delta is not None else None,
        "dd_delta_vs_base": round(dd_delta, 2) if dd_delta is not None else None,
        "improves_base": improves,
        "verdict": "MTF aporta valor" if improves
                   else "MTF no aporta valor respecto al TF base individual",
    }


# ══════════════════════════════════════════════════════════════════════════
# 10. ORQUESTACIÓN DEL LAB
# ══════════════════════════════════════════════════════════════════════════

def run_full_lab(symbols=None, days=365, timeframes=None, exchange="auto",
                 quick=False, config_out=None, output_dir=None,
                 min_trades=30, run_variants=True, run_wfo=True,
                 run_pbo=True, run_mtf=True) -> dict:
    cfg = load_config()
    symbols = symbols or cfg.get("symbols", ["XRP/USDT", "DOGE/USDT"])
    timeframes = timeframes or cfg.get("timeframes", DEFAULT_TIMEFRAMES)
    out_dir = output_dir or os.path.join(RESULTS_DIR, "scanner_lab")
    os.makedirs(out_dir, exist_ok=True)
    grids = _get_grids(cfg.get("global", {}) or {})

    print("═" * 78)
    print("SCANNER LAB — ESTUDIO INDEPENDIENTE POR TIMEFRAME + GESTIÓN".center(78))
    print("═" * 78)
    print(f" Símbolos: {symbols}")
    print(f" Timeframes: {timeframes}")
    print(f" Días: {days} · min_trades: {min_trades} · quick: {quick}")
    print(f" Grids: TP={len(grids['tp_rr'])} RR · SL={len(grids['sl_atr'])} ATR · "
          f"PL={len(grids['pl_activation_pct'])}×{len(grids['pl_distance_pct'])} · "
          f"BE={len(grids['be_trigger_pct'])}×{len(grids['be_offset_pct'])}")
    print("─" * 78)

    report = {
        "version": "4.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": {"days": days, "timeframes": timeframes,
                   "min_trades": min_trades, "quick": quick},
        "grids_used": grids,
        "timeframe_analysis": [],
        "timeframe_rankings": [],
        "mtf_analysis": [],
        "variants_matrix": [],
        "best_combinations": [],
    }

    for sym in symbols:
        tf_results = []
        print(f"\n{'='*78}\nACTIVO: {sym}\n{'='*78}")
        for tf in timeframes:
            print(f"\n→ {sym} {tf} (análisis independiente) ...")
            try:
                r = analyze_single_timeframe(
                    sym, tf, days, cfg, grids,
                    min_trades=min_trades,
                    run_variants=run_variants,
                    run_wfo=run_wfo, run_pbo=run_pbo)
                if "error" in r:
                    print(f"  ⚠️ {r['error']}")
                    tf_results.append(r)
                    report["timeframe_analysis"].append(r)
                    continue
                tf_results.append(r)
                report["timeframe_analysis"].append(r)
                m = r["metrics_full"]
                print(f"  Señales={r['n_signals']} · N={m['N']} · PF={m['PF']} · "
                      f"WR={m['WR']}% · DD={m['DD']}")
                print(f"  IS N={r['metrics_is']['N']} PF={r['metrics_is']['PF']} · "
                      f"OOS N={r['metrics_oos']['N']} PF={r['metrics_oos']['PF']}")
                print(f"  WFO folds={r['wfo'].get('n_folds_valid')} "
                      f"cons={r['wfo'].get('consistency')}")
                print(f"  PBO={r['validation'].get('pbo')} · "
                      f"DSR={r['validation'].get('dsr')}")
                cls = r["classification"]
                print(f"  Estado: {cls['status']} · approved={cls['approved']}")
                for reason in cls["reasons"]:
                    print(f"    · {reason}")
                if r.get("variants"):
                    report["variants_matrix"].append({
                        "symbol": sym, "timeframe": tf,
                        "signal_file_hash": r["signal_file_hash"],
                        "variants": r["variants"],
                    })
                    for c in r["variants"]:
                        report["best_combinations"].append({
                            "symbol": sym, "timeframe": tf,
                            "policy_id": c["policy_id"], "label": c["label"],
                            "PF": c["metrics"]["PF"], "WR": c["metrics"]["WR"],
                            "DD": c["metrics"]["DD"], "N": c["metrics"]["N"],
                            "signal_file_hash": r["signal_file_hash"],
                        })
            except Exception as e:
                print(f"  ⛔ error en {sym} {tf}: {e}")
                report["timeframe_analysis"].append(
                    {"symbol": sym, "timeframe": tf, "error": str(e)})

        # Ranking y conclusión
        ranking = timeframe_ranking(tf_results)
        comp = compare_timeframes(sym, tf_results)
        report["timeframe_rankings"].append(comp)
        print(f"\n{comp['conclusion']}")
        if ranking:
            print("  Ranking por timeframe:")
            for i, row in enumerate(ranking, 1):
                print(f"    {i}. {row['timeframe']:<4} PF={row['PF']:<6} "
                      f"DD={row['DD']:<6} N={row['N']:<5} "
                      f"status={row['status']}")

        # MTF solo si hay al menos 2 TF y después del estudio individual
        if run_mtf and len(timeframes) >= 2:
            valid_results = [r for r in tf_results
                             if "error" not in r and
                             r.get("metrics_full", {}).get("PF")]
            if valid_results:
                best_base = max(
                    valid_results,
                    key=lambda r: r["metrics_full"]["PF"])
                base_tf = best_base["timeframe"]
                htf_candidates = [t for t in timeframes
                                  if t != base_tf and
                                  _interval_minutes(t) > _interval_minutes(base_tf)]
                for htf in htf_candidates[:2]:
                    print(f"\n  MTF {htf}→{base_tf} (vs base individual) ...")
                    try:
                        mres = analyze_mtf_combination(
                            sym, base_tf, htf, days, cfg, best_base)
                        report["mtf_analysis"].append(mres)
                        print(f"    {mres.get('verdict')}")
                        if "metrics" in mres:
                            print(f"    PF MTF={mres['metrics']['PF']} · "
                                  f"PF base={best_base['metrics_full']['PF']} · "
                                  f"delta={mres['pf_delta_vs_base']}")
                    except Exception as e:
                        print(f"    ⛔ MTF error: {e}")
                        report["mtf_analysis"].append(
                            {"symbol": sym, "mtf": f"{htf}->{base_tf}",
                             "error": str(e)})

    report["best_combinations"].sort(
        key=lambda x: (x["PF"] or 0, -(x["DD"] or 0)), reverse=True)

    # Escritura de reportes
    jpath = os.path.join(out_dir, "research_report.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n✅ research_report.json → {jpath}")

    tpath = os.path.join(out_dir, "scanner_lab_process.txt")
    with open(tpath, "w", encoding="utf-8") as f:
        f.write("SCANNER LAB v4 — ESTUDIO POR TIMEFRAME + GESTIÓN\n")
        f.write("═" * 78 + "\n")
        f.write(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    print(f"✅ proceso TXT → {tpath}")

    mpath = os.path.join(out_dir, "scanner_lab_report.md")
    with open(mpath, "w", encoding="utf-8") as f:
        f.write("# Scanner Lab — Estudio por timeframe y gestión\n\n")
        f.write(f"Generado: {report['generated_at']}\n\n")
        for comp in report["timeframe_rankings"]:
            f.write(f"## {comp['symbol']}\n\n")
            f.write(f"{comp['conclusion']}\n\n")
            if comp.get("ranking"):
                f.write("| TF | N | PF | WR | DD | Status |\n")
                f.write("|---|---|---|---|---|---|\n")
                for r in comp["ranking"]:
                    f.write(f"| {r['timeframe']} | {r['N']} | {r['PF']} | "
                            f"{r['WR']} | {r['DD']} | {r['status']} |\n")
                f.write("\n")
        if report["mtf_analysis"]:
            f.write("## MTF (capa posterior)\n\n")
            for m in report["mtf_analysis"]:
                if "error" in m:
                    f.write(f"- {m.get('mtf')}: {m['error']}\n")
                else:
                    f.write(f"- {m['mtf']}: {m['verdict']} "
                            f"(ΔPF={m['pf_delta_vs_base']})\n")
        if report["best_combinations"]:
            f.write("\n## Ranking global TF + gestión\n\n")
            f.write("| # | Symbol | TF | Policy | PF | WR | DD | N |\n")
            f.write("|---|---|---|---|---|---|---|---|\n")
            for i, c in enumerate(report["best_combinations"][:50], 1):
                f.write(f"| {i} | {c['symbol']} | {c['timeframe']} | "
                        f"{c['label']} | {c['PF']} | {c['WR']} | "
                        f"{c['DD']} | {c['N']} |\n")
    print(f"✅ informe MD → {mpath}")

    if config_out:
        cfg_out = {"meta": {"version": "1.4",
                            "generated_at": report["generated_at"]},
                   "global": cfg.get("global", {}), "assets": {}}
        for r in report["timeframe_analysis"]:
            if "error" in r:
                continue
            key = f"{r['symbol']}|{r['timeframe']}"
            cfg_out["assets"][key] = {
                "symbol": r["symbol"], "timeframe": r["timeframe"],
                "enabled": True,
                "threshold": cfg.get("score_threshold", 20.0),
                "validation": r["validation"],
                "classification": r["classification"],
                "signal_file_hash": r["signal_file_hash"],
            }
        with open(config_out, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg_out, f, sort_keys=False, allow_unicode=True)
        print(f"✅ scanner_config.yaml → {config_out}")

    return report


if __name__ == "__main__":
    run_full_lab()
