#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
scanner_lab.py — Laboratorio de gestión sobre el núcleo original.
Fix: _extract_score normaliza el retorno de compute_dog_score (tupla heterogénea)
a un array 1D de floats.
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
# 0. WRAPPERS ROBUSTOS
# ══════════════════════════════════════════════════════════════════════════

def _call_fetch_recent(symbol, timeframe, days, exchange="auto"):
    """Llama a fetch_recent mapeando argumentos por nombre (evita conflictos)."""
    fn = _wagner_fetch_recent
    sig = inspect.signature(fn)
    name_map = {"symbol": symbol, "sym": symbol,
                "timeframe": timeframe, "tf": timeframe,
                "days": days, "exchange": exchange}
    positional, keyword = [], {}
    for pname, p in sig.parameters.items():
        if p.kind in (inspect.Parameter.VAR_POSITIONAL,
                      inspect.Parameter.VAR_KEYWORD):
            continue
        if pname in name_map:
            if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                positional.append(name_map[pname])
            else:
                keyword[pname] = name_map[pname]
    return fn(*positional, **keyword)


_FIRST_SCORE_DIAG = {"done": False}


def _extract_score(raw, expected_len=None):
    """
    Normaliza el resultado de compute_dog_score a un array 1D de floats.
    Maneja: ndarray, Series, DataFrame, dict, tuple/list (heterogéneo),
    namedtuple, structured array.
    """
    if not _FIRST_SCORE_DIAG["done"]:
        _FIRST_SCORE_DIAG["done"] = True
        print(f"[scanner_lab] compute_dog_score → {type(raw).__name__}")
        if isinstance(raw, (tuple, list)):
            print(f"  len={len(raw)} · tipos="
                  f"{[type(x).__name__ for x in raw]}")
            for i, x in enumerate(raw):
                shape = getattr(x, "shape", None)
                size = getattr(x, "size", None)
                print(f"  [{i}] {type(x).__name__} "
                      f"shape={shape} size={size}")

    # ndarray 1D / 2D con una columna
    if isinstance(raw, np.ndarray):
        if raw.dtype.names:  # structured array
            for name in ("score", "dog_score", "Score"):
                if name in raw.dtype.names:
                    return raw[name].astype(float).ravel()
            raise ValueError(f"structured array sin score: {raw.dtype.names}")
        if raw.ndim == 1:
            return raw.astype(float)
        if raw.ndim == 2 and raw.shape[1] >= 1:
            return raw[:, 0].astype(float)
        raise ValueError(f"ndarray forma no reconocida: {raw.shape}")

    # Series
    if isinstance(raw, pd.Series):
        return raw.to_numpy(dtype=float)

    # DataFrame
    if isinstance(raw, pd.DataFrame):
        for col in ("score", "dog_score", "Score", "SCORE"):
            if col in raw.columns:
                return raw[col].to_numpy(dtype=float)
        num = raw.select_dtypes(include=[np.number])
        if num.shape[1] >= 1:
            return num.iloc[:, 0].to_numpy(dtype=float)
        raise ValueError(f"DataFrame sin columna score: {list(raw.columns)}")

    # dict
    if isinstance(raw, dict):
        for k in ("score", "dog_score", "Score", "SCORE", "scores"):
            if k in raw:
                return _extract_score(raw[k], expected_len)
        for v in raw.values():
            try:
                return _extract_score(v, expected_len)
            except Exception:
                continue
        raise ValueError(f"dict sin score: {list(raw.keys())}")

    # tuple / list (namedtuple es subclase de tuple)
    if isinstance(raw, (tuple, list)):
        candidates = []
        for i, item in enumerate(raw):
            try:
                arr = _extract_score(item, None)
                if arr is not None and arr.size > 0:
                    candidates.append((i, arr))
            except Exception:
                continue
        if not candidates:
            raise ValueError(
                f"tuple/list de {len(raw)} sin array numérico. "
                f"Tipos={[type(x).__name__ for x in raw]}")
        if expected_len is not None:
            exact = [(i, a) for i, a in candidates if a.size == expected_len]
            if exact:
                return exact[0][1]
        candidates.sort(key=lambda x: (-x[1].size, x[0]))
        return candidates[0][1]

    raise ValueError(f"tipo de score no reconocido: {type(raw).__name__}")


def _align_to_df(arr, df):
    """Alinea longitud del array al tamaño del DataFrame."""
    arr = np.asarray(arr, dtype=float).ravel()
    n = len(df)
    if len(arr) == n:
        return arr
    if len(arr) > n:
        return arr[:n]
    out = np.full(n, np.nan, dtype=float)
    out[:len(arr)] = arr
    return out


def _extract_atr(df, period=14):
    """Extrae ATR del DataFrame o lo calcula si no existe."""
    if "atr" in df.columns:
        atr = df["atr"].to_numpy(dtype=float)
        if np.isfinite(atr).sum() > period:
            return atr
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    prev_c = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).rolling(period).mean()
    atr = atr.bfill().fillna(tr.mean()).to_numpy(float)
    return atr


def get_score(df, cfg):
    """API pública: devuelve array 1D alineado con df."""
    raw = compute_dog_score(df, cfg)
    return _align_to_df(_extract_score(raw, expected_len=len(df)), df)


# ══════════════════════════════════════════════════════════════════════════
# 1. GRIDS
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


def _get_grids(global_cfg):
    grids = dict(DEFAULT_GRIDS)
    for k, v in (global_cfg.get("grids") or {}).items():
        if isinstance(v, list) and v:
            grids[k] = v
    return grids


# ══════════════════════════════════════════════════════════════════════════
# 2. SEÑALES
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


def generate_signals(df, score, atr, cfg: SignalConfig, htf_context=None):
    """score debe ser array 1D alineado con df."""
    score = _align_to_df(_extract_score(score, expected_len=len(df)), df)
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
# 3. GESTIÓN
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


def _call_simulate_short_v3(df, entries, entry_prices, atr, direction, params):
    """Wrapper robusto: mapea argumentos por nombre a simulate_short_v3."""
    fn = simulate_short_v3
    sig = inspect.signature(fn)
    name_map = {
        "df": df, "data": df, "dataframe": df,
        "entries": entries, "signals": entries, "entry_signals": entries,
        "entry_prices": entry_prices, "prices": entry_prices,
        "atr": atr, "atr_arr": atr, "atr_array": atr,
        "direction": direction, "side": direction,
        "cost_bps_roundtrip": params.get("cost_bps_roundtrip", 0.0),
    }
    name_map.update(params)
    positional, keyword = [], {}
    for pname, p in sig.parameters.items():
        if p.kind in (inspect.Parameter.VAR_POSITIONAL,
                      inspect.Parameter.VAR_KEYWORD):
            continue
        if pname in name_map:
            if p.kind == inspect.Parameter.POSITIONAL_ONLY:
                positional.append(name_map[pname])
            else:
                keyword[pname] = name_map[pname]
    return fn(*positional, **keyword)


def simulate_management(df, sigset, policy, atr, cost_bps=0.0):
    params = {
        "tp_mode": policy.tp_mode, "tp_value": policy.tp_value,
        "sl_mode": policy.sl_mode, "sl_value": policy.sl_value,
        "be_trigger_pct": policy.be_trigger_pct,
        "be_offset_pct": policy.be_offset_pct,
        "pl_trigger_pct": policy.pl_trigger_pct,
        "pl_lock_pct": policy.pl_lock_pct,
        "trail_mode": policy.trail_mode,
        "trail_activation_pct": policy.trail_activation_pct,
        "trail_dist_atr": policy.trail_dist_atr,
        "cost_bps_roundtrip": cost_bps,
    }
    return _call_simulate_short_v3(
        df, sigset.entries, sigset.entry_prices, atr,
        sigset.direction, params)


def build_management_variants(grids):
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
            label=f"trail_imm_{d}", trail_mode="immediate", trail_dist_atr=d))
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
# 4. MÉTRICAS
# ══════════════════════════════════════════════════════════════════════════

def compute_trade_metrics(trades):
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
            "DD": round(dd, 2), "exit_reason_counts": reasons}


# ══════════════════════════════════════════════════════════════════════════
# 5. ORQUESTACIÓN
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

    report = {"version": "5.2-nucleo-preservado",
              "generated_at": datetime.now(timezone.utc).isoformat(),
              "assets": [], "management_matrix": []}

    for sym in symbols:
        for tf in timeframes:
            df = _call_fetch_recent(sym, tf, days, exchange)
            if df is None or len(df) < 100:
                continue
            score = get_score(df, cfg)
            atr = _extract_atr(df)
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
                    "metrics": compute_trade_metrics(tr)})

            report["assets"].append({
                "symbol": sym, "timeframe": tf,
                "signal_file_hash": sigset.signal_file_hash,
                "n_signals": sigset.n_signals(),
                "base_metrics": m_base,
                "variants": variants_results})

    jpath = os.path.join(out_dir, "research_report.json")
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    return report


if __name__ == "__main__":
    run_full_lab()
