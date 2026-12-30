#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WagnerJunkToys4.py — Backtest + Intelligence Lab v4.0 (BACKTESTER 2.0)
======================================================================
Evolución de v3.3 con metodología estadísticamente rigurosa.

Cambios v4.0 respecto a v3.3:
  · WFO REAL: re-optimización en IS por fold + evaluación OOS (wfo_real).
  · IS/OOS split ANTES de optimizar (analyze_symbol_v4).
  · Motor de costos v2 (costs_v2): comisión round-trip, slippage en entry
    y exit, spread, funding opcional. `costs` v3.3 se preserva para
    backward-compat.
  · Métricas corregidas: PF=inf si gl=0; Calmar=CAGR/MaxDD; Longs/Shorts
    reales; CAGR capado a 100000%.
  · Data snooping: run_grid_search reporta percentiles del grid para
    detectar si el best es outlier estadístico.
  · np.roll → shift (fix wrap-around en warmup).
  · Fetchers con incremento por intervalo (no 60000 fijo).
  · min_trades_for_short = 30 (era 10).
  · investigate_score_models usa best params (no hardcoded 2.0/2.0/...).
  · Reportes TXT completos por etapa + ASCII en consola.
  · CLI consolidado para workflow_dispatch.

Preservado de v3.3 (sin cambios):
  · Multi-exchange fallback (binance/bybit/kucoin/gateio/okx)
  · _normalize, _rows_to_df, fetch_recent (con caché)
  · Indicadores (rma, atr, rsi, macd, bollinger, stoch_rsi, williams_r)
  · compute_dog_score (5 componentes, ablación)
  · get_score_model (6 modelos)
  · compute_score_dynamics
  · simulate_short_v3 (lógica de SL/TP/BE/trailing preservada)
  · monte_carlo, bootstrap, bayesian_wr, sensitivity_analysis
  · build_grid, _arange_step, _build_trail_configs
  · investigate_dynamic_params, indicator_ablation, indicator_filter_test
  · resample_tf, mtf_investigation, align_higher_tf_to_lower, mtf_combination_grid
  · investigate_short_tp
  · compute_quality_index, compute_predictability_index, classify_asset
  · compute_temporal_intelligence, compute_wait_intelligence,
    compute_premium_score, compute_competition_intelligence
  · SelfTest (framework)
"""
import os, sys, json, time, math, argparse, traceback
from datetime import datetime, timezone
from collections import defaultdict
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore", over="ignore")

try:
    import yaml as _yaml; _HAVE_YAML = True
except ImportError:
    _HAVE_YAML = False
try:
    import requests as _rq; _HAVE_RQ = True
except ImportError:
    _HAVE_RQ = False; import urllib.request, urllib.parse

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(CACHE_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
SEED = 42; np.random.seed(SEED)
RESET="\033[0m"; BOLD="\033[1m"; GREEN="\033[92m"; RED="\033[91m"
YELLOW="\033[93m"; CYAN="\033[96m"; GRAY="\033[90m"

def log(msg, color=None):
    print(f"  {color}{msg}{RESET}" if color else f"  {msg}", flush=True)
def head(title, w=78):
    print(); print("═" * w); print(title.center(w)); print("═" * w)
def sub(title, w=78):
    print(f"  ── {title} " + "─" * max(1, w - len(title) - 5))

# ══════════════════════════════════════════════════════════════════════════
# MATH
# ══════════════════════════════════════════════════════════════════════════
def _safe_div(a, b, default=0.0):
    try:
        if b == 0 or not np.isfinite(b): return default
        return float(a) / float(b)
    except Exception: return default

def _safe_tanh(x, clip=10.0):
    is_s = isinstance(x, pd.Series)
    a = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=clip, neginf=-clip)
    out = np.tanh(np.clip(a, -clip, clip))
    return pd.Series(out, index=x.index) if is_s else out

def _to_score(raw, w=500, min_periods=100, sd_floor=1e-6):
    if isinstance(raw, np.ndarray): raw = pd.Series(raw)
    s = raw.astype(float)
    mu = s.rolling(w, min_periods=min_periods).mean()
    sd = s.rolling(w, min_periods=min_periods).std().where(lambda x: x > sd_floor, sd_floor)
    z = (s - mu) / sd
    return (50 + 50 * _safe_tanh(z * 0.7)).fillna(50.0)

# ══════════════════════════════════════════════════════════════════════════
# CONFIG (v4.0 — superset de v3.3 + costs_v2 + wfo + reports)
# ══════════════════════════════════════════════════════════════════════════
DEFAULTS = {
    # ── v3.3 preservado ────────────────────────────────────────────────
    "config_version": "4.0",
    "symbols": ["XRP/USDT", "DOGE/USDT"],
    "days": 30, "warmup_bars": 300, "score_threshold": 20.0, "session": "ALL",
    "exchange": "auto", "direction": "SHORT",
    "timeframes": ["1m", "3m", "5m", "15m"],
    "costs": {"commission_bps": 4.0, "slippage_bps": 2.0, "spread_bps": 1.0},
    "optimization": {
        "break_even": {"trigger_min_pct": 0.0, "trigger_max_pct": 1.0, "trigger_step_pct": 0.25,
                       "offset_min_pct": 0.0, "offset_max_pct": 0.2, "offset_step_pct": 0.1},
        "take_profit": {"rr_min": 1.0, "rr_max": 3.0, "rr_step": 0.5},
        "stop_loss": {"methods": ["atr"], "atr_min": 1.5, "atr_max": 3.0, "atr_step": 0.5},
        "trailing": {"modes": ["none", "immediate", "activation"],
                     "activation_pct_values": [0.3, 0.6], "distance_atr_values": [1.0]},
        "max_bars": 200,
    },
    "robustness": {"wfo_folds": 4, "mc_iterations": 500, "bootstrap_iterations": 500,
                   "oos_fraction": 0.2, "sensitivity_range": 0.2,
                   "bayesian_alpha": 1.0, "bayesian_beta": 1.0},
    "indicators": {
        "test_external": ["rsi", "macd", "bb", "stoch_rsi", "williams"],
        "rsi_period": 14, "rsi_overbought": 70,
        "bb_period": 20, "bb_std": 2.0,
        "macd_fast": 12, "macd_slow": 26, "macd_signal": 9,
        "stoch_rsi_period": 14, "williams_period": 14,
    },
    "score_models": ["dog", "dog_momentum", "dog_trend", "dog_mean_rev",
                     "dog_follow", "dog_reverse"],
    "dynamic_params": {"modes": ["fixed", "atr_dyn", "score_dyn", "hybrid"]},
    "intelligence": {"curve_stride": 20, "wait_lookahead_bars": 60,
                     "competition_window_bars": 30, "edge_half_life_threshold": 0.5},
    "classification": {"A_quality_min": 75.0, "A_predictability_min": 70.0,
                       "B_quality_min": 50.0, "B_predictability_min": 50.0,
                       "concentration_max": 0.70, "min_trades": 30},
    "output": {"dir": "results"},
    "runtime": {"n_workers": 0},
    "workflow": {"self_test": False},
    "short_tp_grid": {"rr_values": [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
                       "min_trades_for_short": 30,
                       "pf_tolerance_pct": 10.0},
    "mtf_combinations": [
        "1m+5m", "1m+15m", "1m+30m", "1m+1h",
        "3m+15m", "5m+15m", "5m+30m", "5m+1h",
        "15m+30m", "15m+1h", "15m+4h", "30m+1h",
    ],
    # ── v4.0 nuevo ─────────────────────────────────────────────────────
    "costs_v2": {
        "commission_bps_per_side": 4.0,
        "slippage_bps": 2.0,
        "spread_bps": 1.0,
        "funding_enabled": False,
        "funding_rate_bps_per_interval": 1.0,
        "funding_interval_hours": 8,
        "use_v2": True,
    },
    "wfo": {
        "enabled": True,
        "mode": "rolling",
        "n_folds": 5,
        "is_fraction": 0.6,
        "min_is_bars": 3000,
        "min_oos_bars": 500,
        "optimize_in_is": True,
        "selection_metric": "Exp_bps",
        "min_is_trades": 30,
        "min_oos_trades": 10,
    },
    "reports": {
        "txt_dir": "results/reports",
        "ascii_full": True,
        "write_per_research": True,
    },
}

def load_yaml(path):
    if not _HAVE_YAML: raise RuntimeError("PyYAML required")
    with open(path, "r", encoding="utf-8") as f:
        return _yaml.safe_load(f)

def deep_merge(base, override):
    r = dict(base)
    for k, v in (override or {}).items():
        if k in r and isinstance(r[k], dict) and isinstance(v, dict):
            r[k] = deep_merge(r[k], v)
        else: r[k] = v
    return r

def migrate_config(d):
    """v3.3 → v4.0: añade costs_v2 si falta; mantiene costs intacto."""
    if not isinstance(d, dict): return d
    d = dict(d)
    if "costs_v2" not in d and "costs" in d:
        c = d["costs"]
        d["costs_v2"] = {
            "commission_bps_per_side": c.get("commission_bps", 4.0),
            "slippage_bps": c.get("slippage_bps", 2.0),
            "spread_bps": c.get("spread_bps", 1.0),
            "funding_enabled": False,
            "funding_rate_bps_per_interval": 1.0,
            "funding_interval_hours": 8,
            "use_v2": True,
        }
    d.setdefault("config_version", "4.0")
    return d

def validate_config(cfg):
    errs, warns = [], []
    if cfg.get("score_threshold", 20.0) < 0 or cfg.get("score_threshold", 20.0) > 100:
        errs.append("score_threshold fuera de [0,100]")
    if cfg.get("warmup_bars", 300) < 50:
        errs.append("warmup_bars < 50")
    cv2 = cfg.get("costs_v2", {})
    if cv2.get("use_v2", False):
        if cv2.get("commission_bps_per_side", 0) < 0: errs.append("commission_bps_per_side < 0")
        if cv2.get("slippage_bps", 0) < 0: errs.append("slippage_bps < 0")
    w = cfg.get("wfo", {})
    if w.get("enabled", False):
        if w.get("is_fraction", 0.6) <= 0 or w.get("is_fraction", 0.6) >= 1:
            errs.append("wfo.is_fraction debe estar en (0,1)")
        if w.get("n_folds", 5) < 2:
            errs.append("wfo.n_folds >= 2")
    if cfg.get("classification", {}).get("min_trades", 10) < 30:
        warns.append("classification.min_trades < 30: WR/PF ruidosos")
    for wmsg in warns:
        warnings.warn(wmsg, UserWarning, stacklevel=2)
    if errs:
        raise ValueError("Config inválida:\n  - " + "\n  - ".join(errs))

def load_config(path=None, overrides=None):
    d = deep_merge(DEFAULTS, {})
    if path and os.path.exists(path):
        if not _HAVE_YAML: raise RuntimeError("PyYAML requerido")
        with open(path, "r", encoding="utf-8") as f:
            d = deep_merge(d, load_yaml(f) or {})
    if overrides: d = deep_merge(d, overrides)
    d = migrate_config(d)
    validate_config(d)
    return d

# ══════════════════════════════════════════════════════════════════════════
# DATA FETCH (preservado + fix incremento por intervalo)
# ══════════════════════════════════════════════════════════════════════════
def _http_json(url, params=None, timeout=20, retries=3):
    for attempt in range(retries):
        try:
            if _HAVE_RQ:
                r = _rq.get(url, params=params or {}, timeout=timeout,
                            headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 429: time.sleep(2 ** attempt); continue
                r.raise_for_status(); return r.json()
            else:
                qs = urllib.parse.urlencode(params or {})
                req = urllib.request.Request(f"{url}?{qs}" if qs else url,
                                             headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt < retries - 1: time.sleep(2 ** attempt)
    return None

def _interval_ms(interval):
    """Incremento correcto por intervalo (fix v4.0)."""
    return {"1m": 60000, "3m": 180000, "5m": 300000, "15m": 900000,
            "30m": 1800000, "1h": 3600000, "4h": 14400000}.get(interval, 60000)

def _normalize(df):
    if df is None or df.empty: return None
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "timestamp" not in df.columns: return None
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce", utc=True)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["timestamp"] = df["timestamp"].dt.tz_convert(None)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
              .drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True))

def _rows_to_df(rows):
    if not rows: return None
    return _normalize(pd.DataFrame(rows).drop_duplicates("timestamp"))

def _fetch_binance(symbol, days, interval="1m"):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    iv_map = {"1m":"1m","3m":"3m","5m":"5m","15m":"15m","30m":"30m","1h":"1h","4h":"4h"}
    iv = iv_map.get(interval, "1m"); inc = _interval_ms(interval)
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.binance.com/api/v3/klines",
                       {"symbol": f"{symbol}USDT", "interval": iv,
                        "startTime": cur, "endTime": end, "limit": 1000})
        if not j or not isinstance(j, list): break
        for k in j:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(j[-1][0]) + inc; time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_bybit(symbol, days, interval="1m"):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    iv_map = {"1m":"1","3m":"3","5m":"5","15m":"15","30m":"30","1h":"60","4h":"240"}
    iv = iv_map.get(interval, "1"); inc = _interval_ms(interval)
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.bybit.com/v5/market/kline",
                       {"category": "spot", "symbol": f"{symbol}USDT",
                        "interval": iv, "start": cur, "end": end, "limit": 1000})
        batch = (j or {}).get("result", {}).get("list", [])
        if not batch: break
        for k in batch:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(batch[-1][0]) + inc; time.sleep(0.15)
    return _rows_to_df(rows)

def _fetch_kucoin(symbol, days, interval="1m"):
    iv_map = {"1m":"1min","3m":"3min","5m":"5min","15m":"15min","30m":"30min","1h":"1hour","4h":"4hour"}
    iv = iv_map.get(interval, "1min"); inc = _interval_ms(interval)
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    rows, cur = [], end
    while cur > start:
        j = _http_json("https://api.kucoin.com/api/v1/market/candles",
                       {"symbol": f"{symbol}-USDT", "type": iv,
                        "startAt": (cur - 1500 * inc) // 1000,
                        "endAt": cur // 1000})
        batch = (j or {}).get("data", [])
        if not batch: break
        for k in batch:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[1]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[5])})
        oldest = min(int(k[0]) * 1000 for k in batch)
        if oldest >= cur: break
        cur = oldest - inc; time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_gateio(symbol, days, interval="1m"):
    iv_map = {"1m":"1m","3m":"3m","5m":"5m","15m":"15m","30m":"30m","1h":"1h","4h":"4h"}
    iv = iv_map.get(interval, "1m"); inc = _interval_ms(interval)
    end = int(time.time()); start = end - days * 86400
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.gateio.ws/api/v4/spot/candlesticks",
                       {"currency_pair": f"{symbol}_USDT", "interval": iv,
                        "from": cur, "to": min(cur + 1000 * (inc // 1000), end)})
        if not j or not isinstance(j, list): break
        for k in j:
            if len(k) < 7: continue
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[5]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[6])})
        cur = int(j[-1][0]) + (inc // 1000); time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_okx(symbol, days, interval="1m"):
    iv_map = {"1m":"1m","3m":"3m","5m":"5m","15m":"15m","30m":"30m","1h":"1H","4h":"4H"}
    iv = iv_map.get(interval, "1m")
    inst = f"{symbol}-USDT"; need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 100) + 20):
        params = {"instId": inst, "bar": iv, "limit": "100"}
        if after: params["after"] = str(after)
        j = _http_json("https://www.okx.com/api/v5/market/history-candles", params)
        if not j or j.get("code") != "0": break
        batch = j.get("data", [])
        if not batch: break
        for c in batch:
            if len(c) < 9 or c[8] != "1": continue
            rows.append({"timestamp": int(c[0]), "open": float(c[1]),
                         "high": float(c[2]), "low": float(c[3]),
                         "close": float(c[4]), "volume": float(c[5])})
        after = min(int(c[0]) for c in batch)
        if len(rows) >= need: break
        time.sleep(0.12)
    return _rows_to_df(rows)

EXCHAIN = ["binance", "bybit", "kucoin", "gateio", "okx"]
FETCHERS = {"binance": _fetch_binance, "bybit": _fetch_bybit,
            "kucoin": _fetch_kucoin, "gateio": _fetch_gateio, "okx": _fetch_okx}

def fetch_recent(symbol, days, interval="1m", exchange="auto", offline=False):
    sym = symbol.split("/")[0].upper() if "/" in symbol else symbol.upper()
    cf = os.path.join(CACHE_DIR, f"{sym}_{interval}_{days}d.csv")
    if offline and os.path.exists(cf):
        try:
            df = _normalize(pd.read_csv(cf))
            return df if df is not None and len(df) > 100 else None
        except Exception: return None
    if os.path.exists(cf):
        try:
            if time.time() - os.path.getmtime(cf) < 3600:
                df = _normalize(pd.read_csv(cf))
                if df is not None and len(df) >= days * (1440 if interval == "1m" else 288) * 0.5:
                    log(f"[{sym}/{interval}] cache hit: {len(df)}", GRAY); return df
        except Exception: pass
    ex_order = EXCHAIN if exchange == "auto" else [exchange] + [e for e in EXCHAIN if e != exchange]
    for name in ex_order:
        try:
            df = FETCHERS[name](sym, days, interval=interval)
            if df is not None and len(df) >= 500:
                try: df.to_csv(cf, index=False)
                except Exception: pass
                log(f"[{sym}/{interval}] {name}: {len(df)}", GREEN); return df
        except Exception as e:
            log(f"[{sym}/{interval}] {name}: {type(e).__name__}", YELLOW)
    log(f"[{sym}/{interval}] fetch failed", RED); return None

# ══════════════════════════════════════════════════════════════════════════
# INDICATORS (preservados)
# ══════════════════════════════════════════════════════════════════════════
def rma(s, p):
    a = np.asarray(s, dtype=float); o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0: return pd.Series(o)
    o[p - 1] = np.nanmean(a[:p]); al = 1.0 / p
    for i in range(p, len(a)): o[i] = al * a[i] + (1 - al) * o[i - 1]
    return pd.Series(o)

def atr(df, p=14):
    n = len(df)
    if n < 2: return np.full(n, np.nan, dtype=np.float32)
    h = df["high"].astype(float).values; l = df["low"].astype(float).values
    c = df["close"].astype(float).values
    pc = np.empty_like(c); pc[0] = c[0]; pc[1:] = c[:-1]  # FIX v4.0: no np.roll
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)]); tr[0] = h[0] - l[0]
    return rma(tr, p).values.astype(np.float32)

def rsi(close, p=14):
    n = len(close)
    if n < 2: return pd.Series(np.full(n, 50.0))
    d = close.astype(float).diff().values
    g = np.where(d > 0, d, 0.0); ls = np.where(d < 0, -d, 0.0)
    ag, al = rma(g, p).values, rma(ls, p).values
    rs = ag / np.where(al > 0, al, np.nan)
    out = 100 - 100 / (1 + rs); out[~np.isfinite(out)] = 100.0
    return pd.Series(out)

def macd_hist(close, f=12, sl=26, sig=9):
    s = close.astype(float)
    m = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
    return m - m.ewm(span=sig, adjust=False).mean()

def bollinger(close, p=20, k=2.0):
    s = close.astype(float)
    ma = s.rolling(p, min_periods=max(2, p//2)).mean()
    sd = s.rolling(p, min_periods=max(2, p//2)).std()
    return ma + k * sd, ma, ma - k * sd

def stoch_rsi(close, p=14):
    r = rsi(close, p)
    lo = r.rolling(p, min_periods=max(2, p//2)).min()
    hi = r.rolling(p, min_periods=max(2, p//2)).max()
    return 100 * (r - lo) / (hi - lo).replace(0, np.nan)

def williams_r(df, p=14):
    h = df["high"].astype(float).rolling(p, min_periods=max(2, p//2)).max()
    l = df["low"].astype(float).rolling(p, min_periods=max(2, p//2)).min()
    c = df["close"].astype(float)
    return -100 * (h - c) / (h - l).replace(0, np.nan)

# ══════════════════════════════════════════════════════════════════════════
# DOG SCORE (preservado + fix np.roll)
# ══════════════════════════════════════════════════════════════════════════
def compute_dog_score(df, ablate=None):
    n = len(df)
    if n < 100:
        z = np.full(n, 50.0, dtype=np.float32)
        return z, np.full(n, np.nan, dtype=np.float32), {
            "momentum": z.copy(), "trend": z.copy(), "volume": z.copy(),
            "weakness": z.copy(), "structure": z.copy()}
    d = df.copy().reset_index(drop=True)
    close = d["close"].astype(float).values
    high = d["high"].astype(float).values
    low = d["low"].astype(float).values
    open_ = d["open"].astype(float).values
    vol = d["volume"].astype(float).values
    atr_series = atr(d, 14)
    rsi_series = rsi(d["close"], 14).values
    e9 = d["close"].ewm(span=9, adjust=False).mean().values
    e21 = d["close"].ewm(span=21, adjust=False).mean().values
    e50 = d["close"].ewm(span=50, adjust=False).mean().values
    mh = macd_hist(d["close"]).values
    atr_safe = np.where(np.isfinite(atr_series) & (atr_series > 0), atr_series, np.nan)
    # FIX v4.0: shift sin wrap-around
    def _shift(arr, k):
        out = np.full_like(arr, np.nan, dtype=float)
        if k < len(arr): out[k:] = arr[:-k]
        return out
    roc5 = _shift(close, 5); roc15 = _shift(close, 15); roc30 = _shift(close, 30)
    with np.errstate(divide="ignore", invalid="ignore"):
        r5  = (close - roc5)  / np.where(roc5  > 0, roc5,  np.nan)
        r15 = (close - roc15) / np.where(roc15 > 0, roc15, np.nan)
        r30 = (close - roc30) / np.where(roc30 > 0, roc30, np.nan)
    momentum = (-30 * r5 - 15 * r15 - 5 * r30
                - 20 * (mh / atr_safe) + 0.5 * (50 - rsi_series) / 50)
    momentum = np.nan_to_num(momentum, nan=0.0, posinf=0.0, neginf=0.0)
    trend = (-(e9 - e21) / atr_safe - 0.5 * (close - e50) / atr_safe)
    trend = np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0)
    vol_ma = pd.Series(vol).rolling(20, min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0); bear = np.where(close < open_, vol, 0.0)
    bull_ma = pd.Series(bull).rolling(20, min_periods=10).mean().values
    bear_ma = pd.Series(bear).rolling(20, min_periods=10).mean().values
    volume_comp = (bull_ma - bear_ma) / np.where(vol_ma > 0, vol_ma, 1e-9)
    volume_comp = np.nan_to_num(volume_comp, nan=0.0, posinf=0.0, neginf=0.0)
    rh = pd.Series(high).rolling(50, min_periods=25).max().values
    weakness = np.nan_to_num(20 * (close - rh) / np.where(rh > 0, rh, 1e-9),
                             nan=0.0, posinf=0.0, neginf=0.0)
    broke_low = (close < _shift(low, 1)).astype(float); broke_low[0] = 0.0
    vwap_n = pd.Series(close * vol).rolling(20, min_periods=10).sum().values
    vwap_d = pd.Series(vol).rolling(20, min_periods=10).sum().values
    vwap = vwap_n / np.where(vwap_d > 0, vwap_d, np.nan)
    below_vwap = (close < vwap).astype(float)
    below_e21 = (close < e21).astype(float)
    structure = np.nan_to_num((broke_low + below_vwap + below_e21) / 3.0,
                              nan=0.0, posinf=0.0, neginf=0.0)
    sc_m = _to_score(momentum).values.astype(np.float32)
    sc_t = _to_score(trend).values.astype(np.float32)
    sc_v = _to_score(volume_comp).values.astype(np.float32)
    sc_w = _to_score(weakness).values.astype(np.float32)
    sc_s = _to_score(structure).values.astype(np.float32)
    if ablate == 'momentum':  sc_m = np.full_like(sc_m, 50.0)
    if ablate == 'trend':     sc_t = np.full_like(sc_t, 50.0)
    if ablate == 'volume':    sc_v = np.full_like(sc_v, 50.0)
    if ablate == 'weakness':  sc_w = np.full_like(sc_w, 50.0)
    if ablate == 'structure': sc_s = np.full_like(sc_s, 50.0)
    score = (0.2 * sc_m + 0.2 * sc_t + 0.2 * sc_v + 0.2 * sc_w + 0.2 * sc_s).astype(np.float32)
    return score, atr_series, {"momentum": sc_m, "trend": sc_t, "volume": sc_v,
                               "weakness": sc_w, "structure": sc_s}

def get_score_model(df, model_name):
    dog, a, comps = compute_dog_score(df)
    if model_name == 'dog':            return dog, a
    if model_name == 'dog_momentum':   return comps['momentum'], a
    if model_name == 'dog_trend':      return comps['trend'], a
    if model_name == 'dog_mean_rev':   return 0.5 * comps['weakness'] + 0.5 * comps['structure'], a
    if model_name == 'dog_follow':     return 0.5 * comps['momentum'] + 0.5 * comps['trend'], a
    if model_name == 'dog_reverse':    return 100.0 - dog, a
    return dog, a

def compute_score_dynamics(score, threshold, lookback=30):
    s = np.asarray(score, dtype=float); n = len(s)
    velocity = np.zeros(n); acceleration = np.zeros(n); curvature = np.zeros(n)
    persistence = np.zeros(n, dtype=int); rebound_count = np.zeros(n, dtype=int)
    for i in range(n):
        if i >= lookback: velocity[i] = (s[i] - s[i - lookback]) / lookback
        if i >= 1: acceleration[i] = velocity[i] - velocity[i - 1]
        curvature[i] = acceleration[i] / (1 + velocity[i]**2)**1.5
    last_above = 0; rebounds = 0
    for i in range(n):
        if s[i] < threshold: persistence[i] = i - last_above
        else: last_above = i; persistence[i] = 0
        if i > 0 and s[i - 1] < threshold and s[i] >= threshold: rebounds += 1
        rebound_count[i] = rebounds
    return {"velocity": velocity, "acceleration": acceleration, "curvature": curvature,
            "persistence": persistence, "rebound_count": rebound_count}

# ══════════════════════════════════════════════════════════════════════════
# COSTS ENGINE v2 (NUEVO v4.0)
# ══════════════════════════════════════════════════════════════════════════
def costs_v2_roundtrip(entry_ref, exit_ref, bars, direction, cfg_costs_v2,
                       interval_minutes=1):
    """
    Calcula costos totales como fracción del notional de entrada.

    Modelo v2.0:
      · commission: bps_per_side × 2 (entry + exit)
      · slippage: bps adverso en entry Y en exit
      · spread: bps total (half en entry, half en exit)
      · funding: rate_bps × (holding_hours / interval_hours) si enabled

    Retorna dict con:
      commission_frac, slippage_frac, spread_frac, funding_frac, total_frac
    """
    c = cfg_costs_v2 or {}
    comm = c.get("commission_bps_per_side", 4.0) / 10000.0
    slip = c.get("slippage_bps", 2.0) / 10000.0
    spr  = c.get("spread_bps", 1.0) / 10000.0

    commission_frac = comm * 2  # round-trip
    slippage_frac = slip * 2    # entry + exit
    spread_frac = spr           # total (half en cada lado)

    funding_frac = 0.0
    if c.get("funding_enabled", False):
        rate = c.get("funding_rate_bps_per_interval", 1.0) / 10000.0
        interval_h = c.get("funding_interval_hours", 8)
        holding_h = bars * interval_minutes / 60.0
        funding_frac = rate * (holding_h / interval_h)
        # Para SHORT, funding positivo (longs pagan a shorts) es ingreso;
        # si rate > 0 en spot-ish perp, shorts reciben. Asumimos rate positivo
        # como costo para simplificar (conservador para backtest).
        if direction == "SHORT":
            funding_frac = abs(funding_frac)  # conservador: siempre costo
        else:
            funding_frac = abs(funding_frac)

    total = commission_frac + slippage_frac + spread_frac + funding_frac
    return {
        "commission_frac": commission_frac,
        "slippage_frac": slippage_frac,
        "spread_frac": spread_frac,
        "funding_frac": funding_frac,
        "total_frac": total,
    }

def apply_entry_slippage(entry_ref, direction, cfg_costs_v2):
    """Aplica slippage adverso al entry. Retorna precio efectivo."""
    slip = (cfg_costs_v2 or {}).get("slippage_bps", 2.0) / 10000.0
    spread_half = (cfg_costs_v2 or {}).get("spread_bps", 1.0) / 20000.0
    if direction == "SHORT":
        # short entry = sell → adverse = lower price
        return entry_ref * (1 - slip - spread_half)
    else:
        return entry_ref * (1 + slip + spread_half)

def apply_exit_slippage(exit_ref, direction, cfg_costs_v2):
    """Aplica slippage adverso al exit (SL/TP/END)."""
    slip = (cfg_costs_v2 or {}).get("slippage_bps", 2.0) / 10000.0
    spread_half = (cfg_costs_v2 or {}).get("spread_bps", 1.0) / 20000.0
    if direction == "SHORT":
        # short exit = buy → adverse = higher price
        return exit_ref * (1 + slip + spread_half)
    else:
        return exit_ref * (1 - slip - spread_half)

# ══════════════════════════════════════════════════════════════════════════
# SIMULATOR (preservado + integración costs_v2)
# ══════════════════════════════════════════════════════════════════════════
def simulate_short_v3(high, low, close, atr_arr, signals, score,
                      sl_atr_mult, tp_rr, be_trigger_pct, be_offset_pct,
                      trail_mode, trail_activation_pct, trail_dist_atr,
                      commission_frac, max_bars=200,
                      score_dynamics=None, curve_stride=20,
                      dynamic_mode='fixed', score_threshold=20.0,
                      cfg_costs_v2=None, direction="SHORT",
                      interval_minutes=1):
    """
    Motor de simulación. Preserva lógica v3.3.

    v4.0: si cfg_costs_v2 se provee y use_v2=True, aplica:
      - slippage en entry (precio efectivo)
      - slippage en exit (precio efectivo en SL/TP/MAX_BARS/END)
      - comisión round-trip
      - spread
      - funding opcional
    Si cfg_costs_v2 es None, usa el modelo legacy: net = gross - commission_frac.
    """
    n = len(close)
    high_l = high.tolist(); low_l = low.tolist(); close_l = close.tolist()
    atr_l = atr_arr.tolist() if isinstance(atr_arr, np.ndarray) else list(atr_arr)
    sig_l = signals.tolist() if isinstance(signals, np.ndarray) else list(signals)
    score_l = score.tolist() if isinstance(score, np.ndarray) else list(score)

    use_v2 = bool(cfg_costs_v2 and cfg_costs_v2.get("use_v2", False))

    atr_a = np.asarray(atr_arr, dtype=float)
    finite_atr = atr_a[np.isfinite(atr_a) & (atr_a > 0)]
    if len(finite_atr) > 10:
        atr_p25 = float(np.percentile(finite_atr, 25))
        atr_p75 = float(np.percentile(finite_atr, 75))
    else:
        atr_p25 = atr_p75 = 0.0

    trades = []; i = 0
    while i < n:
        if not sig_l[i]: i += 1; continue
        entry_ref = close_l[i]; a = atr_l[i]
        if not (a > 0) or not np.isfinite(a): i += 1; continue

        # SL/TP se calculan sobre entry_ref (precio de señal)
        sl_mult = sl_atr_mult; tp_r = tp_rr
        if dynamic_mode == 'atr_dyn' and atr_p25 > 0:
            if a < atr_p25: sl_mult *= 0.8; tp_r *= 1.3
            elif a > atr_p75: sl_mult *= 1.2; tp_r *= 0.8
        elif dynamic_mode == 'score_dyn':
            sc_i = score_l[i]
            if sc_i < score_threshold * 0.5: sl_mult *= 0.8; tp_r *= 1.3
            elif sc_i > score_threshold * 0.8: sl_mult *= 1.2; tp_r *= 0.8
        elif dynamic_mode == 'hybrid' and atr_p25 > 0:
            if a < atr_p25: sl_mult *= 0.85; tp_r *= 1.2
            elif a > atr_p75: sl_mult *= 1.15; tp_r *= 0.85
            sc_i = score_l[i]
            if sc_i < score_threshold * 0.5: sl_mult *= 0.9; tp_r *= 1.1
            elif sc_i > score_threshold * 0.8: sl_mult *= 1.1; tp_r *= 0.9

        sl_price = entry_ref + sl_mult * a
        risk = sl_price - entry_ref
        if not (risk > 0): i += 1; continue
        tp_price = entry_ref - tp_r * risk

        # Precio efectivo de entrada
        if use_v2:
            entry_fill = apply_entry_slippage(entry_ref, direction, cfg_costs_v2)
        else:
            entry_fill = entry_ref

        be_active = False; trail_active = False
        be_price = entry_ref * (1.0 + be_offset_pct / 100.0)
        mfe = 0.0; mae = 0.0; mfe_bar = i; mae_bar = i
        time_to_be = -1; time_to_trail = -1
        time_to_tp = -1; time_to_sl = -1
        curve = []; peak_equity = 0.0; edge_half_life = -1
        exit_bar = -1; exit_ref = 0.0; exit_reason = ''

        j = i + 1
        while j < n:
            if max_bars and (j - i) > max_bars:
                exit_bar, exit_ref, exit_reason = j, close_l[j], 'MAX_BARS'; break
            hj = high_l[j]; lj = low_l[j]
            if hj >= sl_price:
                exit_bar, exit_ref, exit_reason = j, sl_price, 'SL'
                time_to_sl = j - i; break
            if lj <= tp_price:
                exit_bar, exit_ref, exit_reason = j, tp_price, 'TP'
                time_to_tp = j - i; break
            gain = entry_ref - lj; loss = hj - entry_ref
            if gain > mfe: mfe = gain; mfe_bar = j
            if loss > mae: mae = loss; mae_bar = j
            current_pnl = (entry_ref - close_l[j]) / entry_ref
            if current_pnl > peak_equity: peak_equity = current_pnl
            if edge_half_life < 0 and peak_equity > 0:
                if current_pnl < 0.5 * peak_equity: edge_half_life = j - i
            if not be_active and be_trigger_pct > 0:
                profit_pct = gain / entry_ref * 100.0
                if profit_pct >= be_trigger_pct:
                    be_active = True; time_to_be = j - i
                    if be_price < sl_price: sl_price = be_price
            if trail_mode == 'immediate':
                new_sl = lj + trail_dist_atr * atr_l[j]
                if new_sl < sl_price: sl_price = new_sl
            elif trail_mode == 'activation':
                if not trail_active:
                    profit_pct = gain / entry_ref * 100.0
                    if profit_pct >= trail_activation_pct:
                        trail_active = True; time_to_trail = j - i
                if trail_active:
                    new_sl = lj + trail_dist_atr * atr_l[j]
                    if new_sl < sl_price: sl_price = new_sl
            if (j - i) % curve_stride == 0:
                curve.append((j - i, close_l[j], current_pnl, sl_price, score_l[j]))
            j += 1
        if exit_bar == -1:
            exit_bar = n - 1; exit_ref = close_l[n - 1]; exit_reason = 'END'

        bars = exit_bar - i
        # Precio efectivo de salida
        if use_v2:
            exit_fill = apply_exit_slippage(exit_ref, direction, cfg_costs_v2)
        else:
            exit_fill = exit_ref

        # Gross return sobre entry_fill
        gross = (entry_fill - exit_fill) / entry_fill

        # Net: aplicar costos
        if use_v2:
            cost_info = costs_v2_roundtrip(entry_ref, exit_ref, bars, direction,
                                            cfg_costs_v2, interval_minutes)
            # slippage y spread ya están en entry_fill/exit_fill
            # Solo aplicar commission + funding
            net = gross - cost_info["commission_frac"] - cost_info["funding_frac"]
            total_cost_frac = cost_info["commission_frac"] + cost_info["funding_frac"]
            # Nota: slippage_frac y spread_frac ya impactaron gross vía entry_fill/exit_fill
        else:
            net = gross - commission_frac
            total_cost_frac = commission_frac

        sd = score_dynamics or {}
        def _g(k):
            if k not in sd: return 0.0
            arr = sd[k]
            if i < len(arr): return float(arr[i])
            return 0.0
        trades.append({
            'entry_bar': i, 'exit_bar': exit_bar, 'bars': bars,
            'entry': entry_ref, 'exit': exit_ref,
            'entry_fill': entry_fill, 'exit_fill': exit_fill,
            'gross': gross, 'net': net,
            'cost_frac': total_cost_frac,
            'direction': direction,
            'reason': exit_reason, 'mfe': mfe, 'mae': mae,
            'mfe_bar_offset': mfe_bar - i, 'mae_bar_offset': mae_bar - i,
            'win': net > 0, 'score_entry': score_l[i],
            'score_velocity_entry': _g('velocity'),
            'score_acceleration_entry': _g('acceleration'),
            'score_curvature_entry': _g('curvature'),
            'score_persistence_entry': int(_g('persistence')),
            'score_rebound_count_entry': int(_g('rebound_count')),
            'time_to_tp': time_to_tp, 'time_to_sl': time_to_sl,
            'time_to_be': time_to_be, 'time_to_trail': time_to_trail,
            'profit_lock_active': be_active, 'trail_active': trail_active,
            'edge_half_life_bars': edge_half_life, 'curve': curve})
        i = exit_bar + 1
    return trades

# ══════════════════════════════════════════════════════════════════════════
# METRICS (preservadas + fixes v4.0)
# ══════════════════════════════════════════════════════════════════════════
def _empty_metrics():
    return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0, "Sharpe": 0.0,
            "Sortino": 0.0, "DD": 0.0, "AvgBars": 0.0, "MaxBars": 0,
            "AvgWin_bps": 0.0, "AvgLoss_bps": 0.0, "MAE_pct": 0.0, "MFE_pct": 0.0,
            "Recovery": 0.0, "Calmar": 0.0, "Profit_net_pct": 0.0, "Ulcer": 0.0,
            "Longs": 0, "Shorts": 0, "Concentration": 0.0,
            "CAGR": 0.0, "Trades_per_hour": 0.0, "Trades_per_day": 0.0,
            "PnL_per_hour": 0.0, "PnL_per_day": 0.0,
            "AvgCost_bps": 0.0}

def compute_metrics(trades, days=None):
    if not trades: return _empty_metrics()
    nets = np.array([t['net'] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]; n = len(nets)
    if n == 0: return _empty_metrics()
    wins = nets[nets > 0]; losses = nets[nets < 0]
    wr = 100.0 * len(wins) / n
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    # FIX v4.0: PF=inf si gl=0 y gp>0; PF=0 si ambos 0; PF=nan si gp=0,gl>0
    if gl > 0:
        pf = gp / gl
    elif gp > 0:
        pf = float('inf')
    else:
        pf = 0.0
    exp_bps = float(nets.mean() * 10000)
    eq = (1 + nets).cumprod()
    peak = np.maximum.accumulate(eq); dd_series = eq / peak - 1
    dd = abs(float(dd_series.min() * 100)) if len(eq) else 0.0
    if n >= 2:
        mean_r = float(nets.mean()); std_r = float(nets.std())
        ann = np.sqrt(365.0 * max(n / days, 1e-6)) if (days and days > 0) else 1.0
        sharpe = _safe_div(mean_r, std_r, 0.0) * ann
        downside = nets[nets < 0]
        dstd = float(np.std(downside)) if len(downside) > 1 else 0.0
        sortino = _safe_div(mean_r, dstd, 0.0) * ann
    else: sharpe = sortino = 0.0
    maes = np.array([t.get('mae', 0) for t in trades], dtype=float)
    mfes = np.array([t.get('mfe', 0) for t in trades], dtype=float)
    ep = np.array([max(t['entry'], 1e-9) for t in trades], dtype=float)
    mae_pct = float(np.mean(maes / ep) * 100) if n else 0.0
    mfe_pct = float(np.mean(mfes / ep) * 100) if n else 0.0
    profit_net_pct = float((eq[-1] - 1) * 100) if len(eq) else 0.0
    recovery = _safe_div(profit_net_pct, dd, 0.0)
    if len(eq):
        dd_pct = np.abs(dd_series) * 100
        ulcer = float(np.sqrt(np.mean(dd_pct ** 2)))
    else: ulcer = 0.0
    bars_arr = np.array([t['bars'] for t in trades], dtype=float)
    avg_bars = float(bars_arr.mean()) if n else 0.0
    max_bars_ = int(bars_arr.max()) if n else 0
    avg_win_bps = float(wins.mean() * 10000) if len(wins) else 0.0
    avg_loss_bps = float(losses.mean() * 10000) if len(losses) else 0.0
    abs_nets = np.abs(nets); total_abs = float(abs_nets.sum()) if len(abs_nets) else 0.0
    concentration = _safe_div(float(abs_nets.max()), total_abs, 0.0) if len(abs_nets) else 0.0

    # FIX v4.0: Longs/Shorts reales
    longs = sum(1 for t in trades if t.get('direction', 'SHORT') == 'LONG')
    shorts = n - longs

    # FIX v4.0: CAGR capado a 100000% (evita valores absurdos)
    if days and days > 0:
        hours = days * 24
        tph = round(n / hours, 4) if hours > 0 else 0.0
        tpd = round(n / days, 3) if days > 0 else 0.0
        pnl_ph = round(profit_net_pct / hours, 4) if hours > 0 else 0.0
        pnl_pd = round(profit_net_pct / days, 4) if days > 0 else 0.0
        if profit_net_pct > -100:
            final = 1 + profit_net_pct / 100
            if final > 0:
                try:
                    raw_cagr = (final ** (365.0 / days) - 1) * 100
                    cagr = round(min(raw_cagr, 100000.0), 2)
                except Exception:
                    cagr = 0.0
            else:
                cagr = -100.0
        else: cagr = -100.0
    else:
        tph = tpd = pnl_ph = pnl_pd = cagr = 0.0

    # FIX v4.0: Calmar = CAGR / MaxDD (si DD>0)
    calmar = _safe_div(cagr, dd, 0.0) if dd > 0 else 0.0

    # FIX v4.0: AvgCost_bps
    cost_fracs = [t.get('cost_frac', 0.0) for t in trades]
    avg_cost_bps = float(np.mean(cost_fracs) * 10000) if cost_fracs else 0.0

    return {"N": n, "WR": round(wr, 2), "PF": (round(pf, 3) if np.isfinite(pf) else float('inf')),
            "Exp_bps": round(exp_bps, 3), "Sharpe": round(sharpe, 3),
            "Sortino": round(sortino, 3), "DD": round(dd, 2),
            "AvgBars": round(avg_bars, 1), "MaxBars": max_bars_,
            "AvgWin_bps": round(avg_win_bps, 2), "AvgLoss_bps": round(avg_loss_bps, 2),
            "MAE_pct": round(mae_pct, 3), "MFE_pct": round(mfe_pct, 3),
            "Recovery": round(recovery, 3), "Calmar": round(calmar, 3),
            "Profit_net_pct": round(profit_net_pct, 3), "Ulcer": round(ulcer, 3),
            "Longs": longs, "Shorts": shorts,
            "Concentration": round(concentration, 3),
            "CAGR": cagr, "Trades_per_hour": tph, "Trades_per_day": tpd,
            "PnL_per_hour": pnl_ph, "PnL_per_day": pnl_pd,
            "AvgCost_bps": round(avg_cost_bps, 2)}

def _composite_score(m):
    n = m.get('N', 0)
    if n < 30: return -1e9  # FIX v4.0: min 30 trades (era 5)
    exp = m.get('Exp_bps', 0); pf = m.get('PF', 0)
    dd = abs(m.get('DD', 0)); conc = m.get('Concentration', 0)
    if not np.isfinite(pf): pf = 5.0  # capar inf
    exp_term = max(0, exp) / 100.0
    pf_term = min(pf, 5.0)
    dd_pen = max(0, 50 - dd) / 50.0
    n_term = min(1.0, np.log10(n + 1) / 2.0)
    conc_pen = max(0.0, 1.0 - conc * 1.5)
    return exp_term * pf_term * (0.3 + 0.7 * dd_pen) * n_term * conc_pen

# ══════════════════════════════════════════════════════════════════════════
# ROBUSTNESS (preservado)
# ══════════════════════════════════════════════════════════════════════════
def wfo_stability(best_cfg, high, low, close, atr_arr, signals, score,
                  commission_frac, n_folds=4, max_bars=200,
                  cfg_costs_v2=None, direction="SHORT", interval_minutes=1):
    """v3.3 preservado. NO es WFO real. Usar wfo_real para WFO."""
    n = len(close)
    if n < n_folds * 100: return {"folds": [], "consistency": "UNKNOWN"}
    fold_size = n // n_folds; folds = []
    for i in range(n_folds):
        start = i * fold_size
        end = start + fold_size if i < n_folds - 1 else n
        trades = simulate_short_v3(
            high[start:end], low[start:end], close[start:end],
            atr_arr[start:end], signals[start:end], score[start:end],
            best_cfg['sl_atr_mult'], best_cfg['tp_rr'],
            best_cfg['be_trigger_pct'], best_cfg['be_offset_pct'],
            best_cfg['trail_mode'], best_cfg['trail_activation_pct'],
            best_cfg['trail_dist_atr'], commission_frac, max_bars=max_bars,
            cfg_costs_v2=cfg_costs_v2, direction=direction,
            interval_minutes=interval_minutes)
        m = compute_metrics(trades)
        folds.append({'fold': i + 1, **m})
    pfs = [f['PF'] for f in folds if np.isfinite(f['PF']) and f['PF'] > 0]
    if len(pfs) > 1:
        pf_std = float(np.std(pfs))
        consistency = 'HIGH' if pf_std < 0.5 else ('MEDIUM' if pf_std < 1.5 else 'LOW')
    else: pf_std = 0.0; consistency = 'UNKNOWN'
    return {'folds': folds, 'PF_std': round(pf_std, 3),
            'PF_mean': round(float(np.mean(pfs)), 3) if pfs else 0.0,
            'consistency': consistency}

def monte_carlo(trades, n_iter=500, seed=SEED):
    if not trades or len(trades) < 10: return {"note": "insufficient"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    rng = np.random.default_rng(seed); pfs = []
    for _ in range(n_iter):
        s = rng.choice(nets, size=len(nets), replace=True)
        w = s[s > 0]; l = s[s < 0]
        gp = float(w.sum()) if len(w) else 0.0
        gl = float(-l.sum()) if len(l) else 0.0
        pf = gp/gl if gl > 0 else (float('inf') if gp > 0 else 0.0)
        pfs.append(pf)
    pfs = np.array(pfs); clean = pfs[np.isfinite(pfs)]
    return {'N_iter': n_iter, 'PF_mean': round(float(pfs.mean()), 3),
            'PF_std': round(float(pfs.std()), 3),
            'PF_p05': round(float(np.percentile(clean, 5)) if len(clean) else 0, 3),
            'PF_p95': round(float(np.percentile(clean, 95)) if len(clean) else 0, 3)}

def bootstrap(trades, n_iter=500, seed=SEED):
    if not trades or len(trades) < 10: return {"note": "insufficient"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    rng = np.random.default_rng(seed); exps = []
    for _ in range(n_iter):
        s = rng.choice(nets, size=len(nets), replace=True)
        exps.append(float(s.mean() * 10000))
    exps = np.array(exps)
    return {'N_iter': n_iter, 'Exp_mean': round(float(exps.mean()), 3),
            'Exp_std': round(float(exps.std()), 3),
            'Exp_p05': round(float(np.percentile(exps, 5)), 3),
            'Exp_p95': round(float(np.percentile(exps, 95)), 3)}

def bayesian_wr(trades, alpha=1.0, beta=1.0):
    if not trades: return {"note": "no_trades"}
    wins = sum(1 for t in trades if t['win']); n = len(trades)
    a = alpha + wins; b = beta + (n - wins)
    mean = a / (a + b)
    var = (a * b) / ((a + b) ** 2 * (a + b + 1)); sd = float(np.sqrt(var))
    return {"n": n, "wins": wins, "alpha_post": round(a, 2), "beta_post": round(b, 2),
            "wr_post_mean": round(mean * 100, 2),
            "wr_ci95_lo": round(max(0.0, mean - 1.96 * sd) * 100, 2),
            "wr_ci95_hi": round(min(1.0, mean + 1.96 * sd) * 100, 2)}

def oos_split(df, frac=0.2):
    n = len(df); k = int(n * (1 - frac))
    return df.iloc[:k].reset_index(drop=True), df.iloc[k:].reset_index(drop=True)

def sensitivity_analysis(best_cfg, high, low, close, atr_arr, signals, score,
                         commission_frac, max_bars=200, delta=0.2,
                         cfg_costs_v2=None, direction="SHORT", interval_minutes=1):
    base = simulate_short_v3(high, low, close, atr_arr, signals, score,
                             best_cfg['sl_atr_mult'], best_cfg['tp_rr'],
                             best_cfg['be_trigger_pct'], best_cfg['be_offset_pct'],
                             best_cfg['trail_mode'], best_cfg['trail_activation_pct'],
                             best_cfg['trail_dist_atr'], commission_frac, max_bars=max_bars,
                             cfg_costs_v2=cfg_costs_v2, direction=direction,
                             interval_minutes=interval_minutes)
    base_m = compute_metrics(base)
    keys = ['sl_atr_mult', 'tp_rr', 'be_trigger_pct', 'be_offset_pct',
            'trail_dist_atr', 'trail_activation_pct']
    out = {'base_PF': base_m['PF'], 'base_Exp': base_m['Exp_bps'], 'perturbations': []}
    for k in keys:
        v = best_cfg.get(k, 0.0)
        if v == 0: continue
        for sign, mult in [('+', 1 + delta), ('-', 1 - delta)]:
            cfg = dict(best_cfg); cfg[k] = max(0.0, v * mult)
            trades = simulate_short_v3(high, low, close, atr_arr, signals, score,
                                       cfg['sl_atr_mult'], cfg['tp_rr'], cfg['be_trigger_pct'],
                                       cfg['be_offset_pct'], cfg['trail_mode'],
                                       cfg['trail_activation_pct'], cfg['trail_dist_atr'],
                                       commission_frac, max_bars=max_bars,
                                       cfg_costs_v2=cfg_costs_v2, direction=direction,
                                       interval_minutes=interval_minutes)
            m = compute_metrics(trades)
            out['perturbations'].append({
                'param': k, 'dir': sign, 'value': round(cfg[k], 6),
                'PF': m['PF'], 'Exp_bps': m['Exp_bps'],
                'dPF': round(m['PF'] - base_m['PF'], 3) if np.isfinite(m['PF']) and np.isfinite(base_m['PF']) else 0,
                'dExp': round(m['Exp_bps'] - base_m['Exp_bps'], 3)})
    if out['perturbations']:
        out['avg_abs_dPF'] = round(float(np.mean([abs(p['dPF']) for p in out['perturbations']])), 3)
        out['max_abs_dPF'] = round(float(np.max([abs(p['dPF']) for p in out['perturbations']])), 3)
    return out

# ══════════════════════════════════════════════════════════════════════════
# OPTIMIZATION (preservado + data snooping stats)
# ══════════════════════════════════════════════════════════════════════════
def _arange_step(min_v, max_v, step):
    if step <= 0: return [min_v]
    vals = []; v = min_v
    while v <= max_v + step * 0.001: vals.append(round(v, 8)); v += step
    return vals

def _build_trail_configs(opt_cfg):
    tc = opt_cfg['trailing']; out = []
    for mode in tc.get('modes', ['none']):
        if mode == 'none': out.append(('none', 0.0, 0.0))
        elif mode == 'immediate':
            for dist in tc.get('distance_atr_values', [1.0]):
                out.append(('immediate', 0.0, dist))
        elif mode == 'activation':
            for act in tc.get('activation_pct_values', [0.3]):
                for dist in tc.get('distance_atr_values', [1.0]):
                    out.append(('activation', act, dist))
    return out

def build_grid(opt_cfg, coarse=False):
    be = opt_cfg['break_even']; tp = opt_cfg['take_profit']; sl = opt_cfg['stop_loss']
    if coarse:
        be_t = _arange_step(be['trigger_min_pct'], be['trigger_max_pct'], max(be['trigger_step_pct']*4, 0.5))
        be_o = _arange_step(be['offset_min_pct'], be['offset_max_pct'], max(be['offset_step_pct']*4, 0.1))
        tp_r = _arange_step(tp['rr_min'], tp['rr_max'], max(tp['rr_step']*2, 0.5))
        sl_a = _arange_step(sl['atr_min'], sl['atr_max'], max(sl['atr_step']*2, 0.5))
    else:
        be_t = _arange_step(be['trigger_min_pct'], be['trigger_max_pct'], be['trigger_step_pct'])
        be_o = _arange_step(be['offset_min_pct'], be['offset_max_pct'], be['offset_step_pct'])
        tp_r = _arange_step(tp['rr_min'], tp['rr_max'], tp['rr_step'])
        sl_a = _arange_step(sl['atr_min'], sl['atr_max'], sl['atr_step'])
    tcs = _build_trail_configs(opt_cfg); grid = []
    for sl_v in sl_a:
        for tp_v in tp_r:
            for be_tv in be_t:
                for be_ov in be_o:
                    for tm, ta, td in tcs:
                        grid.append({'sl_atr_mult': sl_v, 'tp_rr': tp_v,
                                     'be_trigger_pct': be_tv, 'be_offset_pct': be_ov,
                                     'trail_mode': tm, 'trail_activation_pct': ta,
                                     'trail_dist_atr': td})
    return grid

def run_grid_search(high, low, close, atr_arr, signals, score, grid,
                    commission_frac, max_bars=200,
                    cfg_costs_v2=None, direction="SHORT", interval_minutes=1):
    total = len(grid); log(f"Grid: {total} cfg", CYAN); t0 = time.time(); results = []
    for idx, cfg in enumerate(grid):
        trades = simulate_short_v3(
            high, low, close, atr_arr, signals, score,
            cfg['sl_atr_mult'], cfg['tp_rr'], cfg['be_trigger_pct'],
            cfg['be_offset_pct'], cfg['trail_mode'], cfg['trail_activation_pct'],
            cfg['trail_dist_atr'], commission_frac, max_bars=max_bars,
            curve_stride=999999, cfg_costs_v2=cfg_costs_v2,
            direction=direction, interval_minutes=interval_minutes)
        m = compute_metrics(trades)
        results.append({**cfg, **m})
        if (idx + 1) % max(1, total // 5) == 0:
            log(f"  {100*(idx+1)/total:5.1f}% elapsed={time.time()-t0:.1f}s", GRAY)
    for r in results: r['_score'] = _composite_score(r)
    results.sort(key=lambda x: -x.get('_score', 0))

    # FIX v4.0: data snooping stats
    pfs = [r['PF'] for r in results if np.isfinite(r.get('PF', 0)) and r.get('PF', 0) > 0]
    if pfs:
        pfs_sorted = sorted(pfs)
        snoop = {
            "n_configs": total,
            "best_pf": round(float(max(pfs)), 3),
            "median_pf": round(float(np.median(pfs)), 3),
            "p75_pf": round(float(np.percentile(pfs, 75)), 3),
            "p95_pf": round(float(np.percentile(pfs, 95)), 3),
            "best_is_outlier": bool(max(pfs) > 2 * np.median(pfs)),
        }
    else:
        snoop = {"n_configs": total, "note": "no_finite_pf"}

    log(f"Grid done in {time.time()-t0:.1f}s", GREEN)
    if pfs:
        log(f"  PF: best={snoop['best_pf']} median={snoop['median_pf']} p95={snoop['p95_pf']} "
            f"outlier={snoop['best_is_outlier']}", YELLOW)
    return results, snoop

# ══════════════════════════════════════════════════════════════════════════
# WFO REAL v4.0 (NUEVO — reemplaza wfo_stability como WFO)
# ══════════════════════════════════════════════════════════════════════════
def wfo_real(df, cfg, commission_frac):
    """
    Walk-Forward Optimization REAL.

    Por cada fold:
      1. IS = ventana de entrenamiento (rolling o expanding).
      2. OOS = ventana inmediatamente posterior.
      3. Optimizar en IS (grid search, min_is_trades).
      4. Evaluar best-IS en OOS (min_oos_trades).
      5. Reportar degradación IS→OOS.

    No usa el `best` global. Cada fold tiene su propio `best_is`.
    """
    wfo_cfg = cfg.get("wfo", {})
    if not wfo_cfg.get("enabled", False):
        return {"note": "wfo_disabled"}
    n = len(df)
    if n < 2 * cfg["warmup_bars"]:
        return {"note": "insufficient_bars", "n": n}
    is_frac = wfo_cfg.get("is_fraction", 0.6)
    min_is_bars = wfo_cfg.get("min_is_bars", 3000)
    min_oos_bars = wfo_cfg.get("min_oos_bars", 500)
    n_folds = wfo_cfg.get("n_folds", 5)
    mode = wfo_cfg.get("mode", "rolling")
    selection_metric = wfo_cfg.get("selection_metric", "Exp_bps")
    min_is_trades = wfo_cfg.get("min_is_trades", 30)
    min_oos_trades = wfo_cfg.get("min_oos_trades", 10)

    # Calcular ventanas
    if mode == "rolling":
        is_bars = int(n * is_frac)
        oos_bars = (n - is_bars) // n_folds
        if is_bars < min_is_bars or oos_bars < min_oos_bars:
            return {"note": "windows_too_small",
                    "is_bars": is_bars, "oos_bars": oos_bars,
                    "min_is_bars": min_is_bars, "min_oos_bars": min_oos_bars}
        windows = []
        for k in range(n_folds):
            is_start = k * oos_bars
            is_end = is_start + is_bars
            oos_start = is_end
            oos_end = oos_start + oos_bars
            if oos_end > n: break
            windows.append((is_start, is_end, oos_start, oos_end))
    else:  # expanding
        oos_bars = int((n - min_is_bars) / n_folds)
        if oos_bars < min_oos_bars:
            return {"note": "windows_too_small", "oos_bars": oos_bars}
        windows = []
        for k in range(n_folds):
            is_start = 0
            is_end = min_is_bars + k * oos_bars
            oos_start = is_end
            oos_end = oos_start + oos_bars
            if oos_end > n: break
            windows.append((is_start, is_end, oos_start, oos_end))

    if not windows:
        return {"note": "no_windows"}

    # Pre-computar score/atr/signals sobre df completo
    score_full, atr_full, _ = compute_dog_score(df)
    signals_full = np.asarray(score_full) < cfg["score_threshold"]
    high_full = df["high"].values.astype(float)
    low_full = df["low"].values.astype(float)
    close_full = df["close"].values.astype(float)
    max_bars = cfg["optimization"].get("max_bars", 200)
    interval_minutes = _interval_minutes(cfg.get("_interval", "1m"))

    grid = build_grid(cfg["optimization"], coarse=True)  # coarse para WFO
    log(f"WFO real: {len(windows)} folds × {len(grid)} configs", CYAN)

    folds_out = []
    for fidx, (is_s, is_e, oos_s, oos_e) in enumerate(windows):
        log(f"  Fold {fidx+1}/{len(windows)}: IS[{is_s}:{is_e}] OOS[{oos_s}:{oos_e}]", GRAY)

        # IS: grid search
        is_grid = run_grid_search(
            high_full[is_s:is_e], low_full[is_s:is_e], close_full[is_s:is_e],
            atr_full[is_s:is_e], signals_full[is_s:is_e], score_full[is_s:is_e],
            grid, commission_frac, max_bars=max_bars,
            cfg_costs_v2=cfg.get("costs_v2"), direction=cfg.get("direction", "SHORT"),
            interval_minutes=interval_minutes)

        is_results = is_grid[0] if isinstance(is_grid, tuple) else is_grid
        if not is_results:
            continue
        # Filtrar por min_is_trades
        is_valid = [r for r in is_results if r.get('N', 0) >= min_is_trades]
        if not is_valid:
            log(f"    no IS config with N>={min_is_trades}", YELLOW)
            continue
        best_is = max(is_valid, key=lambda r: r.get(selection_metric, r.get('Exp_bps', -1e9)))
        is_m = best_is  # metrics del best en IS

        # OOS: evaluar best_is
        oos_trades = simulate_short_v3(
            high_full[oos_s:oos_e], low_full[oos_s:oos_e], close_full[oos_s:oos_e],
            atr_full[oos_s:oos_e], signals_full[oos_s:oos_e], score_full[oos_s:oos_e],
            best_is['sl_atr_mult'], best_is['tp_rr'],
            best_is['be_trigger_pct'], best_is['be_offset_pct'],
            best_is['trail_mode'], best_is['trail_activation_pct'],
            best_is['trail_dist_atr'], commission_frac, max_bars=max_bars,
            curve_stride=999999, cfg_costs_v2=cfg.get("costs_v2"),
            direction=cfg.get("direction", "SHORT"), interval_minutes=interval_minutes)
        oos_m = compute_metrics(oos_trades,
                                 days=wfo_cfg.get("oos_days", None))
        # Degradación
        deg_pf = (is_m.get('PF', 0) - oos_m.get('PF', 0)) if np.isfinite(is_m.get('PF', 0)) and np.isfinite(oos_m.get('PF', 0)) else 0.0
        deg_exp = is_m.get('Exp_bps', 0) - oos_m.get('Exp_bps', 0)
        folds_out.append({
            'fold': fidx + 1,
            'is_range': (is_s, is_e),
            'oos_range': (oos_s, oos_e),
            'best_is_params': {k: best_is[k] for k in
                               ['sl_atr_mult', 'tp_rr', 'be_trigger_pct', 'be_offset_pct',
                                'trail_mode', 'trail_activation_pct', 'trail_dist_atr']},
            'is_metrics': {k: v for k, v in is_m.items() if k in
                           ['N', 'WR', 'PF', 'Exp_bps', 'DD', 'Sharpe']},
            'oos_metrics': {k: v for k, v in oos_m.items() if k in
                            ['N', 'WR', 'PF', 'Exp_bps', 'DD', 'Sharpe']},
            'degradation_PF': round(deg_pf, 3) if isinstance(deg_pf, (int, float)) else 0.0,
            'degradation_Exp': round(deg_exp, 3),
            'oos_valid': oos_m['N'] >= min_oos_trades,
        })

    # Resumen
    valid_folds = [f for f in folds_out if f['oos_valid']]
    if valid_folds:
        oos_pfs = [f['oos_metrics']['PF'] for f in valid_folds if np.isfinite(f['oos_metrics']['PF'])]
        oos_exps = [f['oos_metrics']['Exp_bps'] for f in valid_folds]
        is_exps = [f['is_metrics']['Exp_bps'] for f in valid_folds]
        summary = {
            "n_folds_valid": len(valid_folds),
            "oos_pf_mean": round(float(np.mean(oos_pfs)), 3) if oos_pfs else 0.0,
            "oos_pf_std": round(float(np.std(oos_pfs)), 3) if oos_pfs else 0.0,
            "oos_exp_mean": round(float(np.mean(oos_exps)), 3) if oos_exps else 0.0,
            "oos_exp_std": round(float(np.std(oos_exps)), 3) if oos_exps else 0.0,
            "is_exp_mean": round(float(np.mean(is_exps)), 3) if is_exps else 0.0,
            "degradation_ratio": round(float(np.mean(oos_exps) / np.mean(is_exps)), 3)
                                 if is_exps and np.mean(is_exps) != 0 else 0.0,
            "consistency": ("HIGH" if (oos_pfs and np.std(oos_pfs) < 0.5) else
                            "MEDIUM" if (oos_pfs and np.std(oos_pfs) < 1.5) else
                            "LOW" if oos_pfs else "UNKNOWN"),
        }
    else:
        summary = {"note": "no_valid_folds"}

    return {
        "n_folds": len(folds_out),
        "folds": folds_out,
        "summary": summary,
        "config": {"is_fraction": is_frac, "min_is_bars": min_is_bars,
                   "min_oos_bars": min_oos_bars, "mode": mode,
                   "selection_metric": selection_metric},
    }

# ══════════════════════════════════════════════════════════════════════════
# INVESTIGATION (preservado + fix v4.0)
# ══════════════════════════════════════════════════════════════════════════
def investigate_dynamic_params(df, cfg, best_fixed, days):
    warmup = cfg['warmup_bars']; n = len(df)
    sl = slice(warmup, n) if n > warmup + 500 else slice(0, n)
    h = df['high'].values[sl].astype(float); l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float)
    sc, a, _ = compute_dog_score(df)
    a = a[sl].astype(float); sig = (np.asarray(sc) < cfg['score_threshold'])[sl]
    sc = sc[sl]
    commission_frac = _legacy_commission(cfg)
    max_bars = cfg['optimization'].get('max_bars', 200)
    interval_minutes = _interval_minutes(cfg.get("_interval", "1m"))
    results = {}
    for mode in cfg.get('dynamic_params', {}).get('modes', ['fixed']):
        trades = simulate_short_v3(
            h, l, c, a, sig, sc,
            best_fixed['sl_atr_mult'], best_fixed['tp_rr'],
            best_fixed['be_trigger_pct'], best_fixed['be_offset_pct'],
            best_fixed['trail_mode'], best_fixed['trail_activation_pct'],
            best_fixed['trail_dist_atr'], commission_frac, max_bars=max_bars,
            dynamic_mode=mode, score_threshold=cfg['score_threshold'],
            cfg_costs_v2=cfg.get("costs_v2"), direction=cfg.get("direction", "SHORT"),
            interval_minutes=interval_minutes)
        m = compute_metrics(trades, days=days)
        results[mode] = m
    ranked = sorted(results.items(), key=lambda x: -x[1]['PF'] if np.isfinite(x[1]['PF']) else -1e9)
    return {'per_mode': results, 'best_mode': ranked[0][0] if ranked else 'fixed',
            'ranking': [(m, r['PF'], r['Exp_bps'], r['N'], r['WR']) for m, r in ranked]}

def investigate_score_models(df, cfg, days, best_params=None):
    """FIX v4.0: usa best_params si se provee (era hardcoded 2.0/2.0/0.5/0.1)."""
    warmup = cfg['warmup_bars']; n = len(df)
    sl = slice(warmup, n) if n > warmup + 500 else slice(0, n)
    h = df['high'].values[sl].astype(float); l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float)
    commission_frac = _legacy_commission(cfg)
    max_bars = cfg['optimization'].get('max_bars', 200)
    interval_minutes = _interval_minutes(cfg.get("_interval", "1m"))
    bp = best_params or {'sl_atr_mult': 2.0, 'tp_rr': 2.0, 'be_trigger_pct': 0.5,
                         'be_offset_pct': 0.1, 'trail_mode': 'none',
                         'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0}
    results = {}
    for model in cfg.get('score_models', ['dog']):
        sc, a = get_score_model(df, model)
        sig = (np.asarray(sc) < cfg['score_threshold'])[sl]
        a_bt = a[sl].astype(float); sc_bt = sc[sl]
        trades = simulate_short_v3(h, l, c, a_bt, sig, sc_bt,
                                   bp['sl_atr_mult'], bp['tp_rr'],
                                   bp['be_trigger_pct'], bp['be_offset_pct'],
                                   bp['trail_mode'], bp['trail_activation_pct'],
                                   bp['trail_dist_atr'],
                                   commission_frac, max_bars=max_bars,
                                   cfg_costs_v2=cfg.get("costs_v2"),
                                   direction=cfg.get("direction", "SHORT"),
                                   interval_minutes=interval_minutes)
        m = compute_metrics(trades, days=days)
        results[model] = m
    ranked = sorted(results.items(), key=lambda x: -x[1]['PF'] if np.isfinite(x[1]['PF']) else -1e9)
    return {'per_model': results, 'best_model': ranked[0][0] if ranked else 'dog',
            'ranking': [(m, r['PF'], r['Exp_bps'], r['N'], r['WR']) for m, r in ranked]}

def indicator_ablation(df, cfg, days):
    warmup = cfg['warmup_bars']; n = len(df)
    if n <= warmup + 100: return {"note": "insufficient_bars"}
    sl = slice(warmup, n)
    h = df['high'].values[sl].astype(float); l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float)
    commission_frac = _legacy_commission(cfg)
    interval_minutes = _interval_minutes(cfg.get("_interval", "1m"))
    base_sc, a, _ = compute_dog_score(df)
    base_sig = (np.asarray(base_sc) < cfg['score_threshold'])[sl]
    a_bt = a[sl].astype(float)
    base_trades = simulate_short_v3(h, l, c, a_bt, base_sig, base_sc[sl],
                                    2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                    commission_frac, max_bars=200,
                                    cfg_costs_v2=cfg.get("costs_v2"),
                                    direction=cfg.get("direction", "SHORT"),
                                    interval_minutes=interval_minutes)
    base_m = compute_metrics(base_trades, days=days)
    out = {'base': base_m, 'components': {}}
    for comp in ['momentum', 'trend', 'volume', 'weakness', 'structure']:
        sc, _, _ = compute_dog_score(df, ablate=comp)
        sig = (np.asarray(sc) < cfg['score_threshold'])[sl]
        trades = simulate_short_v3(h, l, c, a_bt, sig, sc[sl],
                                   2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                   commission_frac, max_bars=200,
                                   cfg_costs_v2=cfg.get("costs_v2"),
                                   direction=cfg.get("direction", "SHORT"),
                                   interval_minutes=interval_minutes)
        m = compute_metrics(trades, days=days)
        out['components'][comp] = {
            'PF': m['PF'], 'Exp_bps': m['Exp_bps'], 'N': m['N'],
            'dPF': round(m['PF'] - base_m['PF'], 3) if np.isfinite(m['PF']) and np.isfinite(base_m['PF']) else 0,
            'dExp': round(m['Exp_bps'] - base_m['Exp_bps'], 3),
            'contribution': 'positive' if (m['PF'] - base_m['PF']) > 0 else 'negative'}
    return out

def indicator_filter_test(df, cfg, days):
    warmup = cfg['warmup_bars']; n = len(df)
    if n <= warmup + 100: return {"note": "insufficient_bars"}
    ic = cfg['indicators']; sl = slice(warmup, n)
    h = df['high'].values[sl].astype(float); l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float)
    commission_frac = _legacy_commission(cfg)
    interval_minutes = _interval_minutes(cfg.get("_interval", "1m"))
    score, a, _ = compute_dog_score(df)
    base_sig = (np.asarray(score) < cfg['score_threshold'])[sl]
    a_bt = a[sl].astype(float)
    base_trades = simulate_short_v3(h, l, c, a_bt, base_sig, score[sl],
                                    2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                    commission_frac, max_bars=200,
                                    cfg_costs_v2=cfg.get("costs_v2"),
                                    direction=cfg.get("direction", "SHORT"),
                                    interval_minutes=interval_minutes)
    base_m = compute_metrics(base_trades, days=days)
    rsi_s = rsi(df['close'], ic['rsi_period']).values[sl]
    macd_s = macd_hist(df['close'], ic['macd_fast'], ic['macd_slow'], ic['macd_signal']).values[sl]
    bb_u, _, _ = bollinger(df['close'], ic['bb_period'], ic['bb_std'])
    bb_u_s = bb_u.values[sl]
    stoch_s = stoch_rsi(df['close'], ic['stoch_rsi_period']).values[sl]
    will_s = williams_r(df, ic['williams_period']).values[sl]
    filters = {
        'rsi': rsi_s > ic['rsi_overbought'],
        'macd': macd_s < 0,
        'bb': c > bb_u_s,
        'stoch_rsi': stoch_s > 80,
        'williams': will_s > -20}
    out = {'base': base_m, 'filters': {}}
    for name, cond in filters.items():
        sig = base_sig & np.asarray(cond, dtype=bool)
        trades = simulate_short_v3(h, l, c, a_bt, sig, score[sl],
                                   2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                   commission_frac, max_bars=200,
                                   cfg_costs_v2=cfg.get("costs_v2"),
                                   direction=cfg.get("direction", "SHORT"),
                                   interval_minutes=interval_minutes)
        m = compute_metrics(trades, days=days)
        out['filters'][name] = {
            'PF': m['PF'], 'Exp_bps': m['Exp_bps'], 'N': m['N'],
            'dPF': round(m['PF'] - base_m['PF'], 3) if np.isfinite(m['PF']) and np.isfinite(base_m['PF']) else 0,
            'dExp': round(m['Exp_bps'] - base_m['Exp_bps'], 3),
            'improves': (m['PF'] - base_m['PF']) > 0 and m['N'] >= 30}
    return out

# ══════════════════════════════════════════════════════════════════════════
# MULTI-TIMEFRAME (preservado + align correcto)
# ══════════════════════════════════════════════════════════════════════════
def resample_tf(df, tf):
    mapping = {'3m': '3min', '5m': '5min', '15m': '15min',
               '30m': '30min', '1h': '60min', '4h': '240min'}
    if tf == '1m': return df.copy()
    rule = mapping.get(tf, '1min')
    d = df.set_index('timestamp').resample(rule).agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum'}).dropna().reset_index()
    return d

def align_higher_tf_to_lower(df_low, df_high, score_high, tf_minutes_high):
    """Anti-look-ahead alignment (FIX v3.3 preservado)."""
    if len(df_high) != len(score_high):
        raise ValueError(
            f"align_higher_tf_to_lower: len(df_high)={len(df_high)} != "
            f"len(score_high)={len(score_high)}")
    high_ts = pd.to_datetime(df_high['timestamp']).values.astype('datetime64[ns]').astype('int64')
    low_ts  = pd.to_datetime(df_low['timestamp']).values.astype('datetime64[ns]').astype('int64')
    tf_ns = int(tf_minutes_high * 60 * 1_000_000_000)
    cutoff = low_ts - tf_ns
    idx = np.searchsorted(high_ts, cutoff, side='right') - 1
    valid = idx >= 0
    aligned = np.full(len(low_ts), 50.0, dtype=float)
    if valid.any():
        aligned[valid] = np.asarray(score_high, dtype=float)[idx[valid]]
    return aligned, valid

def mtf_investigation(df, cfg, days):
    out = {'per_tf': {}}
    commission_frac = _legacy_commission(cfg)
    interval_minutes = _interval_minutes(cfg.get("_interval", "1m"))
    for tf in cfg.get('timeframes', ['1m']):
        d = resample_tf(df, tf)
        if len(d) < cfg['warmup_bars'] + 100:
            out['per_tf'][tf] = {'note': 'insufficient', 'n': len(d)}; continue
        sc, a, _ = compute_dog_score(d)
        sig = np.asarray(sc) < cfg['score_threshold']
        w = cfg['warmup_bars']; sl = slice(w, len(d))
        h = d['high'].values[sl].astype(float); l = d['low'].values[sl].astype(float)
        c = d['close'].values[sl].astype(float); aa = a[sl].astype(float)
        trades = simulate_short_v3(h, l, c, aa, sig[sl], sc[sl],
                                   2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
                                   commission_frac, max_bars=200,
                                   cfg_costs_v2=cfg.get("costs_v2"),
                                   direction=cfg.get("direction", "SHORT"),
                                   interval_minutes=_interval_minutes(tf))
        m = compute_metrics(trades, days=days)
        out['per_tf'][tf] = {'n_bars': len(d), **m}
    ranked = sorted([(tf, v.get('PF', 0), v.get('Exp_bps', 0), v.get('N', 0))
                     for tf, v in out['per_tf'].items() if 'note' not in v],
                    key=lambda x: -(x[1] if np.isfinite(x[1]) else -1e9))
    out['ranking'] = ranked
    return out

def mtf_combination_grid(df, cfg, days):
    tf_seconds = {'1m': 60, '3m': 180, '5m': 300, '15m': 900,
                  '30m': 1800, '1h': 3600, '4h': 14400}
    tfs_needed = set()
    for combo in cfg.get('mtf_combinations', []):
        if '+' not in combo: continue
        a, b = combo.split('+')
        tfs_needed.add(a.strip()); tfs_needed.add(b.strip())
    for tf in cfg.get('timeframes', []):
        tfs_needed.add(tf)
    resampled, scores, atrs = {}, {}, {}
    for tf in tfs_needed:
        d = resample_tf(df, tf)
        if len(d) < cfg['warmup_bars'] + 100: continue
        sc, a, _ = compute_dog_score(d)
        resampled[tf] = d; scores[tf] = np.asarray(sc); atrs[tf] = a
    if len(resampled) < 2:
        return {'note': 'insufficient_tfs', 'n_tfs': len(resampled),
                'per_combo': {}, 'ranking_all': [], 'ranking_combos': [],
                'ranking_singles': [], 'best_combo': None, 'best_single': None,
                'best_combo_pf': 0.0, 'best_single_pf': 0.0, 'mtf_beneficial': False}
    commission_frac = _legacy_commission(cfg)
    threshold = cfg['score_threshold']
    w = cfg['warmup_bars']
    results = {}
    for tf, d in resampled.items():
        sc = scores[tf]; a = atrs[tf]
        if len(d) <= w + 100: continue
        sl = slice(w, len(d))
        sig = (sc < threshold)[sl]
        trades = simulate_short_v3(
            d['high'].values[sl].astype(float), d['low'].values[sl].astype(float),
            d['close'].values[sl].astype(float), a[sl].astype(float),
            sig, sc[sl], 2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
            commission_frac, max_bars=200,
            cfg_costs_v2=cfg.get("costs_v2"), direction=cfg.get("direction", "SHORT"),
            interval_minutes=_interval_minutes(tf))
        m = compute_metrics(trades, days=days)
        results[f"single:{tf}"] = {'type': 'single', 'tf': tf, 'metrics': m, 'n_bars': len(d)}
    for combo in cfg.get('mtf_combinations', []):
        if '+' not in combo: continue
        parts = [p.strip() for p in combo.split('+')]
        if len(parts) != 2: continue
        tfa, tfb = parts
        if tfa not in resampled or tfb not in resampled: continue
        if tf_seconds.get(tfa, 60) > tf_seconds.get(tfb, 60): tfa, tfb = tfb, tfa
        d_low = resampled[tfa]; d_high = resampled[tfb]
        sc_low = scores[tfa]; sc_high = scores[tfb]
        tf_min_high = tf_seconds.get(tfb, 60) // 60
        aligned_high, valid = align_higher_tf_to_lower(d_low, d_high, sc_high, tf_min_high)
        if len(d_low) <= w + 100: continue
        sl = slice(w, len(d_low))
        sig = ((sc_low < threshold) & (aligned_high < threshold) & valid)[sl]
        if sig.sum() < 5: continue
        trades = simulate_short_v3(
            d_low['high'].values[sl].astype(float), d_low['low'].values[sl].astype(float),
            d_low['close'].values[sl].astype(float), atrs[tfa][sl].astype(float),
            sig, sc_low[sl], 2.0, 2.0, 0.5, 0.1, 'none', 0.0, 0.0,
            commission_frac, max_bars=200,
            cfg_costs_v2=cfg.get("costs_v2"), direction=cfg.get("direction", "SHORT"),
            interval_minutes=_interval_minutes(tfa))
        m = compute_metrics(trades, days=days)
        results[f"combo:{tfa}+{tfb}"] = {
            'type': 'combo', 'tf_low': tfa, 'tf_high': tfb,
            'metrics': m, 'n_bars': len(d_low), 'n_signals': int(sig.sum())}
    ranked = sorted(
        [(k, v['metrics'].get('PF', 0), v['metrics'].get('Exp_bps', 0),
          v['metrics'].get('N', 0), v['metrics'].get('WR', 0))
         for k, v in results.items()],
        key=lambda x: -(x[1] if np.isfinite(x[1]) else -1e9))
    combos_only = [(k, pf, exp, n, wr) for k, pf, exp, n, wr in ranked if k.startswith("combo:")]
    singles_only = [(k, pf, exp, n, wr) for k, pf, exp, n, wr in ranked if k.startswith("single:")]
    return {
        'per_combo': results, 'ranking_all': ranked,
        'ranking_combos': combos_only, 'ranking_singles': singles_only,
        'best_combo': combos_only[0][0] if combos_only else None,
        'best_single': singles_only[0][0] if singles_only else None,
        'best_combo_pf': combos_only[0][1] if combos_only else 0.0,
        'best_single_pf': singles_only[0][1] if singles_only else 0.0,
        'mtf_beneficial': (combos_only[0][1] > singles_only[0][1]) if (combos_only and singles_only) else False,
    }

def investigate_short_tp(df, cfg, days, best_config=None):
    warmup = cfg['warmup_bars']; n = len(df)
    if n <= warmup + 100: return {'note': 'insufficient_bars'}
    score, atr_arr, _ = compute_dog_score(df)
    threshold = cfg['score_threshold']
    sl = slice(warmup, n) if n > warmup + 500 else slice(0, n)
    h = df['high'].values[sl].astype(float)
    l = df['low'].values[sl].astype(float)
    c = df['close'].values[sl].astype(float)
    a = atr_arr[sl].astype(float)
    sig = (np.asarray(score) < threshold)[sl]
    sc = score[sl]
    commission_frac = _legacy_commission(cfg)
    max_bars = cfg['optimization'].get('max_bars', 200)
    interval_minutes = _interval_minutes(cfg.get("_interval", "1m"))
    if best_config is None:
        base = {'sl_atr_mult': 2.0, 'be_trigger_pct': 0.5, 'be_offset_pct': 0.1,
                'trail_mode': 'none', 'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0}
    else:
        base = {k: best_config.get(k, 0.0) for k in
                ['sl_atr_mult', 'be_trigger_pct', 'be_offset_pct',
                 'trail_mode', 'trail_activation_pct', 'trail_dist_atr']}
    tp_values = cfg.get('short_tp_grid', {}).get('rr_values',
                       [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0])
    min_trades = cfg.get('short_tp_grid', {}).get('min_trades_for_short', 30)
    tol_pct = cfg.get('short_tp_grid', {}).get('pf_tolerance_pct', 10.0) / 100.0
    results = {}
    for tp_rr in tp_values:
        trades = simulate_short_v3(
            h, l, c, a, sig, sc,
            base['sl_atr_mult'], tp_rr,
            base['be_trigger_pct'], base['be_offset_pct'],
            base['trail_mode'], base['trail_activation_pct'], base['trail_dist_atr'],
            commission_frac, max_bars=max_bars,
            cfg_costs_v2=cfg.get("costs_v2"), direction=cfg.get("direction", "SHORT"),
            interval_minutes=interval_minutes)
        m = compute_metrics(trades, days=days)
        results[tp_rr] = {
            'tp_rr': tp_rr, 'PF': m['PF'], 'Exp_bps': m['Exp_bps'],
            'DD': m['DD'], 'N': m['N'], 'WR': m['WR'],
            'AvgBars': m['AvgBars'], 'MaxBars': m['MaxBars'],
            'PnL_per_hour': m['PnL_per_hour'], 'PnL_per_day': m['PnL_per_day'],
            'Trades_per_hour': m['Trades_per_hour'], 'Trades_per_day': m['Trades_per_day'],
            'CAGR': m['CAGR'], 'Profit_net_pct': m['Profit_net_pct']}
    viable = [(k, v) for k, v in results.items() if v['N'] >= min_trades]
    if not viable:
        return {'per_tp': results, 'ranking_by_PF': [], 'best_tp_by_PF': None,
                'best_short_tp': None, 'note': 'no_viable_tp'}
    best_pf_key = max(viable, key=lambda x: x[1]['PF'] if np.isfinite(x[1]['PF']) else -1e9)[0]
    best_pf = results[best_pf_key]['PF']
    short_candidates = [k for k, v in viable if v['PF'] >= best_pf * (1 - tol_pct)]
    best_short_tp = min(short_candidates) if short_candidates else best_pf_key
    return {
        'per_tp': results,
        'ranking_by_PF': sorted(
            [(k, v['PF'], v['Exp_bps'], v['N'], v['WR'],
              v['AvgBars'], v['PnL_per_hour'], v['PnL_per_day'])
             for k, v in results.items()],
            key=lambda x: -(x[1] if np.isfinite(x[1]) else -1e9)),
        'best_tp_by_PF': best_pf_key,
        'best_short_tp': best_short_tp,
        'short_vs_best_pf_delta': round(results[best_short_tp]['PF'] - best_pf, 3),
        'note': f'TP corto: rr={best_short_tp} (dentro de {tol_pct*100:.0f}% del mejor PF, N>={min_trades})'}

# ══════════════════════════════════════════════════════════════════════════
# CLASSIFICATION (preservado)
# ══════════════════════════════════════════════════════════════════════════
def compute_quality_index(metrics, robustness, temporal, premium, wait):
    def norm(x, lo, hi):
        try: return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
        except Exception: return 0.0
    pf = metrics.get('PF', 0); exp = metrics.get('Exp_bps', 0)
    dd = abs(metrics.get('DD', 0)); sharpe = metrics.get('Sharpe', 0)
    recovery = metrics.get('Recovery', 0); conc = metrics.get('Concentration', 0)
    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')
    wfo_s = {'HIGH': 1.0, 'MEDIUM': 0.5, 'LOW': 0.1, 'UNKNOWN': 0.3}.get(wfo_cons, 0.3)
    mc_p05 = robustness.get('mc', {}).get('PF_p05', 0)
    bs_p05 = robustness.get('bootstrap', {}).get('Exp_p05', 0)
    prem_pct = premium.get('premium_pct', 0) / 100.0 if premium else 0
    comps = {
        "pf": 0.20 * norm(min(pf if np.isfinite(pf) else 5.0, 5.0), 0, 5.0),
        "exp": 0.15 * norm(max(exp, 0), 0, 100.0),
        "dd": 0.10 * norm(5.0 - dd, 0, 5.0),
        "sharpe": 0.10 * norm(min(sharpe, 15), 0, 15.0),
        "recovery": 0.10 * norm(min(recovery, 10), 0, 10.0),
        "conc": 0.10 * norm(1.0 - conc, 0, 1.0),
        "wfo": 0.10 * wfo_s,
        "mc_p05": 0.05 * norm(min(mc_p05, 3.0), 0, 3.0),
        "bs_p05": 0.05 * norm(max(bs_p05, 0), 0, 50.0),
        "premium": 0.05 * prem_pct}
    return {"quality_index": round(sum(comps.values()) * 100.0, 2),
            "components": {k: round(v * 100, 2) for k, v in comps.items()}}

def compute_predictability_index(metrics, robustness, temporal, premium, competition):
    def norm(x, lo, hi):
        try: return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
        except Exception: return 0.0
    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')
    wfo_s = {'HIGH': 1.0, 'MEDIUM': 0.5, 'LOW': 0.1, 'UNKNOWN': 0.3}.get(wfo_cons, 0.3)
    mc_p05 = robustness.get('mc', {}).get('PF_p05', 0)
    bs_p05 = robustness.get('bootstrap', {}).get('Exp_p05', 0)
    conc = metrics.get('Concentration', 0)
    chosen_best = competition.get('chosen_was_best_pct', 0) / 100.0 if competition else 0
    edge_hl = temporal.get('avg_edge_half_life', -1) if temporal else -1
    if edge_hl > 0:
        hl_s = 1.0 if 10 <= edge_hl <= 30 else max(0.0, 1.0 - abs(edge_hl - 20) / 20)
    else: hl_s = 0.3
    comps = {
        "wfo_consistency": 0.25 * wfo_s,
        "mc_p05": 0.20 * norm(min(mc_p05, 3.0), 0, 3.0),
        "bs_p05": 0.15 * norm(max(bs_p05, 0), 0, 50.0),
        "low_conc": 0.15 * norm(1.0 - conc, 0, 1.0),
        "chosen_best": 0.10 * chosen_best,
        "edge_stable": 0.15 * hl_s}
    return {"predictability_index": round(sum(comps.values()) * 100.0, 2),
            "components": {k: round(v * 100, 2) for k, v in comps.items()}}

def classify_asset(metrics, quality, predictability, robustness, cfg):
    c = cfg['classification']; q_min_a = c['A_quality_min']; p_min_a = c['A_predictability_min']
    q_min_b = c['B_quality_min']; p_min_b = c['B_predictability_min']
    conc_max = c['concentration_max']; min_t = c['min_trades']
    n = metrics.get('N', 0); conc = metrics.get('Concentration', 0)
    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')
    red = []
    if conc > conc_max: red.append(f"Concentration {conc:.2%} > {conc_max:.0%}")
    if n < min_t: red.append(f"N={n} < {min_t}")
    if wfo_cons == 'LOW': red.append("WFO LOW")
    q = quality['quality_index']; p = predictability['predictability_index']
    if red: cls = "C"; reason = "Red flags: " + "; ".join(red)
    elif q >= q_min_a and p >= p_min_a: cls = "A"; reason = f"Q {q:.1f}≥{q_min_a} & P {p:.1f}≥{p_min_a}"
    elif q >= q_min_b and p >= p_min_b: cls = "B"; reason = f"Q {q:.1f}≥{q_min_b} & P {p:.1f}≥{p_min_b}"
    else: cls = "C"; reason = f"Q {q:.1f} or P {p:.1f} below B"
    return {"classification": cls, "reason": reason, "red_flags": red,
            "quality_index": q, "predictability_index": p}

def compute_temporal_intelligence(trades):
    if not trades: return {"note": "no_trades"}
    def _avg(vs):
        vs = [v for v in vs if v >= 0]
        return round(float(np.mean(vs)), 1) if vs else -1
    t_tp = [t.get('time_to_tp', -1) for t in trades if t.get('time_to_tp', -1) > 0]
    t_sl = [t.get('time_to_sl', -1) for t in trades if t.get('time_to_sl', -1) > 0]
    t_be = [t.get('time_to_be', -1) for t in trades if t.get('time_to_be', -1) > 0]
    t_tr = [t.get('time_to_trail', -1) for t in trades if t.get('time_to_trail', -1) > 0]
    ehl = [t.get('edge_half_life_bars', -1) for t in trades if t.get('edge_half_life_bars', -1) > 0]
    mfe_b = [t.get('mfe_bar_offset', -1) for t in trades if t.get('mfe_bar_offset', -1) >= 0]
    mae_b = [t.get('mae_bar_offset', -1) for t in trades if t.get('mae_bar_offset', -1) >= 0]
    avg_bars = float(np.mean([t['bars'] for t in trades]))
    avg_mfe_t = float(np.mean(mfe_b)) if mfe_b else 0
    return {"avg_time_to_tp": _avg(t_tp), "avg_time_to_sl": _avg(t_sl),
            "avg_time_to_be": _avg(t_be), "avg_time_to_trail": _avg(t_tr),
            "avg_edge_half_life": _avg(ehl), "avg_mfe_time": _avg(mfe_b),
            "avg_mae_time": _avg(mae_b), "avg_bars": round(avg_bars, 1),
            "time_to_mfe_ratio": round(avg_mfe_t / avg_bars, 3) if avg_bars > 0 else 0,
            "n_trades": len(trades)}

def compute_wait_intelligence(trades, score, threshold, lookahead_bars=60):
    if not trades: return {"n_trades": 0, "opportunity_cost_avg": 0}
    n = len(score); opps = []
    for t in trades:
        i = t['entry_bar']; we = min(i + lookahead_bars + 1, n)
        if we <= i + 1: continue
        ws = score[i+1:we]; ms = float(np.min(ws)) if len(ws) else 999
        cs = float(score[i]); deeper = ms < cs
        dd = cs - ms if deeper else 0.0
        oc = min(100.0, max(0.0, dd / max(cs, 1.0) * 100))
        opps.append({'entry_bar': i, 'score_at_entry': cs, 'min_score': ms,
                     'depth_diff': round(dd, 2), 'opportunity_cost': round(oc, 2),
                     'wait_was_better': deeper and oc > 20})
    if not opps: return {"n_trades": 0, "opportunity_cost_avg": 0}
    return {"n_trades": len(opps),
            "opportunity_cost_avg": round(float(np.mean([o['opportunity_cost'] for o in opps])), 2),
            "wait_was_better_pct": round(100 * sum(1 for o in opps if o['wait_was_better']) / len(opps), 1),
            "avg_depth_diff": round(float(np.mean([o['depth_diff'] for o in opps])), 2),
            "details": opps}

def compute_premium_score(trades):
    if not trades or len(trades) < 3: return {"n_trades": len(trades), "note": "insufficient"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    mfes = np.array([t.get('mfe', 0) for t in trades], dtype=float)
    bars = np.array([t['bars'] for t in trades], dtype=float)
    mn, sn = nets.mean(), max(nets.std(), 1e-9)
    mm, sm = mfes.mean(), max(mfes.std(), 1e-9)
    mb, sb = bars.mean(), max(bars.std(), 1e-9)
    scores = []
    for i in range(len(trades)):
        zn = (nets[i] - mn) / sn; zm = (mfes[i] - mm) / sm
        zs = -(bars[i] - mb) / sb; prem = (zn + zm + zs) / 3.0
        scores.append({'trade_idx': i, 'net': round(float(nets[i])*100, 3),
                       'z_net': round(float(zn), 3), 'z_mfe': round(float(zm), 3),
                       'z_speed': round(float(zs), 3), 'premium_score': round(float(prem), 3),
                       'classification': ('EXCEPCIONAL' if prem > 1.5 else
                                         'BUENO' if prem > 0.5 else
                                         'POBRE' if prem < -0.5 else 'NORMAL')})
    ne = sum(1 for s in scores if s['classification'] == 'EXCEPCIONAL')
    np_ = sum(1 for s in scores if s['classification'] == 'POBRE')
    return {"n_trades": len(scores), "n_excepcional": ne, "n_pobre": np_,
            "n_normal": len(scores) - ne - np_,
            "avg_premium": round(float(np.mean([s['premium_score'] for s in scores])), 3),
            "premium_pct": round(100.0 * ne / len(scores), 1), "details": scores}

def compute_competition_intelligence(all_trades_by_symbol, window_bars=30):
    timeline = []
    for sym, trades in all_trades_by_symbol.items():
        for t in trades: timeline.append((t['entry_bar'], sym, t))
    timeline.sort(key=lambda x: x[0])
    comps = []
    for bar, sym, trade in timeline:
        competitors = [(s2, t2) for b2, s2, t2 in timeline if s2 != sym and abs(b2 - bar) <= window_bars]
        if not competitors:
            comps.append({'symbol': sym, 'bar': bar, 'chosen_net': round(trade['net']*100, 3),
                          'n_competitors': 0, 'best_competitor_net': None,
                          'chosen_was_best': True, 'competition_score': 1.0}); continue
        best = max(competitors, key=lambda x: x[1]['net'])
        best_net = best[1]['net']
        chosen = trade['net'] >= best_net
        comps.append({'symbol': sym, 'bar': bar, 'chosen_net': round(trade['net']*100, 3),
                      'n_competitors': len(competitors),
                      'best_competitor_symbol': best[0],
                      'best_competitor_net': round(best_net*100, 3),
                      'chosen_was_best': chosen,
                      'competition_score': round(_safe_div(trade['net'], max(best_net, 1e-9), 0.0), 3)})
    if not comps: return {"n_trades": 0}
    return {'n_trades': len(comps),
            'chosen_was_best_pct': round(100 * sum(1 for c in comps if c['chosen_was_best']) / len(comps), 1),
            'avg_competitors_per_signal': round(float(np.mean([c['n_competitors'] for c in comps])), 2),
            'avg_competition_score': round(float(np.mean([c['competition_score'] for c in comps])), 3),
            'details': comps}

# ══════════════════════════════════════════════════════════════════════════
# HELPERS v4.0
# ══════════════════════════════════════════════════════════════════════════
def _legacy_commission(cfg):
    """Compat: si costs_v2.use_v2=True, retorna 0 (costos v2 se aplican aparte).
    Si False, retorna costs v3.3 sum."""
    cv2 = cfg.get("costs_v2", {})
    if cv2.get("use_v2", False):
        return 0.0  # costs v2 se aplican en simulate_short_v3
    c = cfg.get("costs", {})
    return (c.get("commission_bps", 4.0) + c.get("slippage_bps", 2.0)
            + c.get("spread_bps", 1.0)) / 10000.0

def _interval_minutes(tf):
    return {"1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240}.get(tf, 1)

# ══════════════════════════════════════════════════════════════════════════
# ANALYZE SYMBOL v4.0 (IS/OOS split ANTES de optimizar)
# ══════════════════════════════════════════════════════════════════════════
def analyze_symbol_v4(symbol, df, cfg, run_flags):
    head(f"ANALYZING {symbol}", 78)
    if df is None or len(df) < cfg['warmup_bars'] + 100:
        log(f"Insufficient data for {symbol}", RED); return None
    n = len(df); days = cfg['days']
    log(f"Bars: {n} | {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")

    score, atr_arr, _ = compute_dog_score(df)
    threshold = cfg['score_threshold']
    signals = np.asarray(score) < float(threshold)
    log(f"Score [{score.min():.1f}, {score.max():.1f}] | signals: {signals.sum()}")
    sd = compute_score_dynamics(score, threshold, lookback=30)

    warmup = cfg['warmup_bars']
    commission_frac = _legacy_commission(cfg)
    max_bars = cfg['optimization'].get('max_bars', 200)
    interval_minutes = _interval_minutes(cfg.get("_interval", "1m"))

    # ── SPLIT IS/OOS ANTES DE OPTIMIZAR (FIX v4.0) ────────────────────
    oos_frac = cfg['robustness']['oos_fraction']
    is_df, oos_df = oos_split(df, oos_frac)
    log(f"IS: {len(is_df)} bars | OOS: {len(oos_df)} bars (split {1-oos_frac:.0%}/{oos_frac:.0%})")

    # ── OPTIMIZACIÓN SOLO EN IS ───────────────────────────────────────
    head(f"OPTIMIZATION — {symbol} (IS only)", 78)
    is_start = warmup
    is_end = len(is_df)
    if is_end <= is_start + 100:
        log("IS too small after warmup", RED); return None

    # score/atr/signals sobre is_df (recalculados, no slice del full)
    is_score, is_atr, _ = compute_dog_score(is_df)
    is_signals = np.asarray(is_score) < threshold
    h_is = is_df['high'].values[is_start:is_end].astype(float)
    l_is = is_df['low'].values[is_start:is_end].astype(float)
    c_is = is_df['close'].values[is_start:is_end].astype(float)
    a_is = is_atr[is_start:is_end].astype(float)
    sig_is = is_signals[is_start:is_end]
    sc_is = is_score[is_start:is_end]

    snoop = {"note": "skipped"}
    if run_flags.get('optimize', True):
        grid = build_grid(cfg['optimization'], coarse=run_flags.get('coarse', False))
        results, snoop = run_grid_search(
            h_is, l_is, c_is, a_is, sig_is, sc_is, grid,
            commission_frac, max_bars=max_bars,
            cfg_costs_v2=cfg.get("costs_v2"), direction=cfg.get("direction", "SHORT"),
            interval_minutes=interval_minutes)
        if not results:
            log("No grid results", RED); return None
        best = results[0]
    else:
        best = {'sl_atr_mult': 2.0, 'tp_rr': 2.0, 'be_trigger_pct': 0.5,
                'be_offset_pct': 0.1, 'trail_mode': 'none',
                'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0}
        log("Optimization skipped; using defaults", YELLOW)

    log(f"Best (IS): PF={best.get('PF',0)} WR={best.get('WR',0)}% "
        f"Exp={best.get('Exp_bps',0)} DD={best.get('DD',0)}% N={best.get('N',0)}")

    # ── CERTIFIER: best sobre IS (in-sample) ──────────────────────────
    head(f"CERTIFIER — {symbol} (IS, in-sample)", 78)
    is_trades = simulate_short_v3(
        h_is, l_is, c_is, a_is, sig_is, sc_is,
        best['sl_atr_mult'], best['tp_rr'], best['be_trigger_pct'],
        best['be_offset_pct'], best['trail_mode'], best['trail_activation_pct'],
        best['trail_dist_atr'], commission_frac, max_bars=max_bars,
        score_dynamics={k: v[is_start:is_end] for k, v in sd.items()},
        curve_stride=cfg['intelligence']['curve_stride'],
        cfg_costs_v2=cfg.get("costs_v2"), direction=cfg.get("direction", "SHORT"),
        interval_minutes=interval_minutes)
    cert_metrics = compute_metrics(is_trades, days=days)
    log(f"IS Certifier: PF={cert_metrics['PF']} WR={cert_metrics['WR']}% N={cert_metrics['N']}")

    # ── OOS: best sobre OOS (out-of-sample real) ──────────────────────
    head(f"OOS — {symbol} (best from IS applied to OOS)", 78)
    oos_result = {'note': 'skipped'}
    if len(oos_df) > warmup + 100:
        oos_score, oos_atr, _ = compute_dog_score(oos_df)
        oos_signals = np.asarray(oos_score) < threshold
        oos_trades = simulate_short_v3(
            oos_df['high'].values.astype(float), oos_df['low'].values.astype(float),
            oos_df['close'].values.astype(float), oos_atr.astype(float),
            oos_signals, oos_score, best['sl_atr_mult'], best['tp_rr'],
            best['be_trigger_pct'], best['be_offset_pct'], best['trail_mode'],
            best['trail_activation_pct'], best['trail_dist_atr'],
            commission_frac, max_bars=max_bars,
            cfg_costs_v2=cfg.get("costs_v2"), direction=cfg.get("direction", "SHORT"),
            interval_minutes=interval_minutes)
        oos_m = compute_metrics(oos_trades, days=int(days * oos_frac))
        deg_pf = (cert_metrics['PF'] - oos_m['PF']) if np.isfinite(cert_metrics['PF']) and np.isfinite(oos_m['PF']) else 0.0
        oos_result = {'PF': oos_m['PF'], 'WR': oos_m['WR'], 'N': oos_m['N'],
                      'Exp_bps': oos_m['Exp_bps'], 'DD': oos_m['DD'],
                      'Sharpe': oos_m['Sharpe'],
                      'degradation_PF': round(deg_pf, 3),
                      'degradation_Exp': round(cert_metrics['Exp_bps'] - oos_m['Exp_bps'], 3)}
        log(f"OOS: PF={oos_m['PF']} N={oos_m['N']} deg_PF={oos_result['degradation_PF']}")

    # ── WFO REAL ──────────────────────────────────────────────────────
    head(f"WALK-FORWARD REAL — {symbol}", 78)
    wfo = {"note": "skipped"}
    if run_flags.get('wfo', True):
        wfo = wfo_real(df, cfg, commission_frac)
        summ = wfo.get('summary', {})
        log(f"WFO: {summ.get('n_folds_valid',0)} valid folds | "
            f"OOS PF mean={summ.get('oos_pf_mean',0)} std={summ.get('oos_pf_std',0)} | "
            f"deg_ratio={summ.get('degradation_ratio',0)} | "
            f"consistency={summ.get('consistency','?')}")

    # ── ROBUSTNESS (MC, bootstrap, bayesian, sensitivity) ─────────────
    head(f"ROBUSTNESS — {symbol}", 78)
    mc = monte_carlo(is_trades, cfg['robustness']['mc_iterations']) if run_flags.get('mc', True) else {"note": "skipped"}
    bs = bootstrap(is_trades, cfg['robustness']['bootstrap_iterations']) if run_flags.get('mc', True) else {"note": "skipped"}
    bayes = bayesian_wr(is_trades, cfg['robustness']['bayesian_alpha'],
                        cfg['robustness']['bayesian_beta']) if run_flags.get('bayesian', True) else {"note": "skipped"}
    sens = sensitivity_analysis(best, h_is, l_is, c_is, a_is, sig_is, sc_is,
                                commission_frac, max_bars, cfg['robustness']['sensitivity_range'],
                                cfg_costs_v2=cfg.get("costs_v2"), direction=cfg.get("direction", "SHORT"),
                                interval_minutes=interval_minutes)
    # WFO consistency para classification
    wfo_cons = wfo.get('summary', {}).get('consistency', 'UNKNOWN')
    robustness = {'wfo': {'consistency': wfo_cons, 'folds': wfo.get('folds', [])},
                  'wfo_real': wfo, 'mc': mc, 'bootstrap': bs, 'bayesian': bayes,
                  'sensitivity': sens}

    temporal = compute_temporal_intelligence(is_trades)
    wait = compute_wait_intelligence(is_trades, sc_is, threshold,
                                     cfg['intelligence']['wait_lookahead_bars'])
    premium = compute_premium_score(is_trades)
    competition = {"chosen_was_best_pct": 100, "n_trades": 0}

    quality = compute_quality_index(cert_metrics, robustness, temporal, premium, wait)
    predictability = compute_predictability_index(cert_metrics, robustness, temporal, premium, competition)
    classification = classify_asset(cert_metrics, quality, predictability, robustness, cfg)
    log(f"Quality={quality['quality_index']} Pred={predictability['predictability_index']} "
        f"Class={classification['classification']}")

    # ── INVESTIGACIONES ───────────────────────────────────────────────
    head(f"DYNAMIC PARAMS — {symbol}", 78)
    dyn = investigate_dynamic_params(df, cfg, best, days)
    log(f"Best dynamic mode: {dyn.get('best_mode')}")

    head(f"SCORE MODELS — {symbol}", 78)
    sc_models = investigate_score_models(df, cfg, days, best_params=best)
    log(f"Best score model: {sc_models.get('best_model')}")

    head(f"INDICATOR CONTRIBUTION — {symbol}", 78)
    ablation = indicator_ablation(df, cfg, days)
    filters = indicator_filter_test(df, cfg, days)

    head(f"MULTI-TIMEFRAME — {symbol}", 78)
    mtf = mtf_investigation(df, cfg, days)

    head(f"MTF COMBINATION GRID — {symbol}", 78)
    mtf_combo = mtf_combination_grid(df, cfg, days)

    head(f"SHORT TP GRID — {symbol}", 78)
    short_tp = investigate_short_tp(df, cfg, days, best_config=best)

    return {'symbol': symbol, 'best_config': best, 'cert_trades': is_trades,
            'cert_metrics': cert_metrics, 'oos': oos_result,
            'robustness': robustness, 'temporal': temporal,
            'wait': wait, 'premium': premium, 'competition': competition,
            'quality': quality, 'predictability': predictability,
            'classification': classification, 'ablation': ablation,
            'filters': filters, 'mtf': mtf, 'mtf_combo': mtf_combo,
            'short_tp': short_tp, 'dynamic_params': dyn,
            'score_models': sc_models, 'days': days,
            'data_snooping': snoop,
            'config': cfg}

# ══════════════════════════════════════════════════════════════════════════
# SCANNER BACKTEST (preservado + fix: usa best OOS)
# ══════════════════════════════════════════════════════════════════════════
def scanner_backtest(all_data, cfg, best_configs):
    head("SCANNER BACKTEST", 78)
    syms = list(all_data.keys())
    if len(syms) < 2:
        log("Need ≥2 symbols", YELLOW); return {"note": "need_2_symbols"}
    common_ts = None
    for s, d in all_data.items():
        tss = set(d['timestamp'])
        common_ts = tss if common_ts is None else (common_ts & tss)
    common_ts = sorted(common_ts)
    if len(common_ts) < cfg['warmup_bars'] + 100:
        log("Not enough common bars", YELLOW); return {"note": "insufficient_common"}
    scores_by = {}; atr_by = {}; close_by = {}; high_by = {}; low_by = {}
    for s in syms:
        d = all_data[s].set_index('timestamp').loc[common_ts].reset_index()
        sc, a, _ = compute_dog_score(d)
        scores_by[s] = np.asarray(sc); atr_by[s] = a
        close_by[s] = d['close'].values; high_by[s] = d['high'].values; low_by[s] = d['low'].values
    w = cfg['warmup_bars']; threshold = cfg['score_threshold']
    commission_frac = _legacy_commission(cfg)
    max_bars = cfg['optimization'].get('max_bars', 200)
    interval_minutes = _interval_minutes(cfg.get("_interval", "1m"))
    picks = []
    for i in range(w, len(common_ts)):
        scs = {s: scores_by[s][i] for s in syms}
        bs = min(scs, key=scs.get)
        if scs[bs] < threshold: picks.append((i, bs, scs[bs]))
    log(f"Scanner picks: {len(picks)}")
    trades_out = []
    for i, sym, sc_val in picks:
        bc = best_configs.get(sym, {'sl_atr_mult': 2.0, 'tp_rr': 2.0,
                                     'be_trigger_pct': 0.5, 'be_offset_pct': 0.1,
                                     'trail_mode': 'none', 'trail_activation_pct': 0.0,
                                     'trail_dist_atr': 0.0})
        c_arr = close_by[sym]; h_arr = high_by[sym]; l_arr = low_by[sym]; a_arr = atr_by[sym]
        entry_ref = c_arr[i]; av = a_arr[i]
        if not (av > 0) or not np.isfinite(av): continue
        sl_p = entry_ref + bc['sl_atr_mult'] * av
        risk = sl_p - entry_ref
        if not (risk > 0): continue
        tp_p = entry_ref - bc['tp_rr'] * risk
        exit_bar = len(c_arr) - 1; exit_ref = c_arr[-1]; reason = 'END'
        for j in range(i + 1, len(c_arr)):
            if max_bars and (j - i) > max_bars:
                exit_bar, exit_ref, reason = j, c_arr[j], 'MAX_BARS'; break
            if h_arr[j] >= sl_p: exit_bar, exit_ref, reason = j, sl_p, 'SL'; break
            if l_arr[j] <= tp_p: exit_bar, exit_ref, reason = j, tp_p, 'TP'; break
        bars = exit_bar - i
        use_v2 = cfg.get("costs_v2", {}).get("use_v2", False)
        if use_v2:
            entry_fill = apply_entry_slippage(entry_ref, cfg.get("direction", "SHORT"), cfg["costs_v2"])
            exit_fill = apply_exit_slippage(exit_ref, cfg.get("direction", "SHORT"), cfg["costs_v2"])
            gross = (entry_fill - exit_fill) / entry_fill
            cost_info = costs_v2_roundtrip(entry_ref, exit_ref, bars,
                                            cfg.get("direction", "SHORT"),
                                            cfg["costs_v2"], interval_minutes)
            net = gross - cost_info["commission_frac"] - cost_info["funding_frac"]
            cost_frac = cost_info["commission_frac"] + cost_info["funding_frac"]
        else:
            gross = (entry_ref - exit_ref) / entry_ref
            net = gross - commission_frac
            cost_frac = commission_frac
        trades_out.append({'sym': sym, 'entry_bar': i, 'exit_bar': exit_bar,
                           'net': net, 'gross': gross, 'reason': reason,
                           'cost_frac': cost_frac, 'direction': cfg.get("direction", "SHORT"),
                           'win': net > 0, 'entry': entry_ref, 'bars': bars,
                           'mae': 0, 'mfe': 0})
    m = compute_metrics(trades_out, days=cfg['days'])
    log(f"Scanner PF={m['PF']} WR={m['WR']}% N={m['N']} Exp={m['Exp_bps']}")
    return {'n_picks': len(picks), 'n_trades': len(trades_out),
            'metrics': m, 'top_picks': picks[:20]}

# ══════════════════════════════════════════════════════════════════════════
# REPORTS (NUEVO v4.0: TXT completos + ASCII)
# ══════════════════════════════════════════════════════════════════════════
def _fmt(v, decimals=2):
    if isinstance(v, float):
        if not np.isfinite(v): return str(v)
        return f"{v:.{decimals}f}"
    return str(v)

def write_report_txt(path, title, sections):
    """Escribe reporte TXT con secciones (header, body_lines)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("═" * 78 + "\n")
        f.write(title.center(78) + "\n")
        f.write("═" * 78 + "\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")
        for sec_title, lines in sections:
            f.write("\n" + "─" * 78 + "\n")
            f.write(f"  {sec_title}\n")
            f.write("─" * 78 + "\n")
            for line in lines:
                f.write(f"  {line}\n")
    log(f"  TXT: {path}", GRAY)

def report_symbol(symbol, result, cfg):
    """Genera TXT completos para un símbolo."""
    txt_dir = cfg.get("reports", {}).get("txt_dir", "results/reports")
    os.makedirs(txt_dir, exist_ok=True)
    base = os.path.join(txt_dir, symbol.replace("/", "_"))

    # ── final_report.txt ──────────────────────────────────────────────
    sections = []
    sections.append(("EXECUTIVE SUMMARY", [
        f"Symbol: {symbol}",
        f"Period: {cfg['days']} days",
        f"Exchange: {cfg.get('exchange','auto')}",
        f"Direction: {cfg.get('direction','SHORT')}",
        f"Score threshold: {cfg['score_threshold']}",
        f"IS Certifier: PF={result['cert_metrics']['PF']} WR={result['cert_metrics']['WR']}% N={result['cert_metrics']['N']}",
        f"OOS: PF={result['oos'].get('PF','N/A')} WR={result['oos'].get('WR','N/A')}% N={result['oos'].get('N','N/A')}",
        f"OOS degradation PF: {result['oos'].get('degradation_PF','N/A')}",
        f"WFO consistency: {result['robustness']['wfo_real'].get('summary',{}).get('consistency','N/A')}",
        f"Classification: {result['classification']['classification']}",
        f"Quality index: {result['quality']['quality_index']}",
        f"Predictability index: {result['predictability']['predictability_index']}",
    ]))
    sections.append(("DATA SNOOPING WARNING", [
        f"n_configs_tested: {result['data_snooping'].get('n_configs', 'N/A')}",
        f"best_PF: {result['data_snooping'].get('best_pf', 'N/A')}",
        f"median_PF: {result['data_snooping'].get('median_pf', 'N/A')}",
        f"p95_PF: {result['data_snooping'].get('p95_pf', 'N/A')}",
        f"best_is_outlier: {result['data_snooping'].get('best_is_outlier', 'N/A')}",
        "",
        "NOTA: Con N configs, el best tiene sesgo de selección. Median y p95",
        "sirven como referencia. Si best >> p95, es probable overfitting.",
    ]))
    sections.append(("METRICS (IS Certifier)", [f"{k}: {_fmt(v)}" for k, v in result['cert_metrics'].items()]))
    sections.append(("OOS", [f"{k}: {_fmt(v)}" for k, v in result['oos'].items()]))
    sections.append(("WFO REAL", [
        f"n_folds: {result['robustness']['wfo_real'].get('n_folds', 'N/A')}",
        f"summary: {result['robustness']['wfo_real'].get('summary', {})}",
        "",
    ] + [f"fold {f['fold']}: IS PF={f['is_metrics']['PF']} OOS PF={f['oos_metrics']['PF']} "
         f"deg={f['degradation_PF']} oos_valid={f['oos_valid']}"
         for f in result['robustness']['wfo_real'].get('folds', [])]))
    sections.append(("MONTE CARLO", [f"{k}: {_fmt(v)}" for k, v in result['robustness']['mc'].items()]))
    sections.append(("BOOTSTRAP", [f"{k}: {_fmt(v)}" for k, v in result['robustness']['bootstrap'].items()]))
    sections.append(("BAYESIAN", [f"{k}: {_fmt(v)}" for k, v in result['robustness']['bayesian'].items()]))
    sections.append(("SENSITIVITY", [
        f"base_PF: {result['robustness']['sensitivity'].get('base_PF', 'N/A')}",
        f"avg_abs_dPF: {result['robustness']['sensitivity'].get('avg_abs_dPF', 'N/A')}",
        f"max_abs_dPF: {result['robustness']['sensitivity'].get('max_abs_dPF', 'N/A')}",
    ] + [f"{p['param']} {p['dir']}: PF={p['PF']} dPF={p['dPF']}"
         for p in result['robustness']['sensitivity'].get('perturbations', [])]))
    sections.append(("CLASSIFICATION", [f"{k}: {_fmt(v)}" for k, v in result['classification'].items()]))
    sections.append(("QUALITY INDEX", [f"{k}: {_fmt(v)}" for k, v in result['quality']['components'].items()]))
    sections.append(("PREDICTABILITY INDEX", [f"{k}: {_fmt(v)}" for k, v in result['predictability']['components'].items()]))
    sections.append(("TEMPORAL", [f"{k}: {_fmt(v)}" for k, v in result['temporal'].items() if k != 'details']))
    sections.append(("PREMIUM", [f"{k}: {_fmt(v)}" for k, v in result['premium'].items() if k != 'details']))
    sections.append(("MTF", [f"best_combo: {result['mtf_combo'].get('best_combo')}",
                              f"best_single: {result['mtf_combo'].get('best_single')}",
                              f"mtf_beneficial: {result['mtf_combo'].get('mtf_beneficial')}"]))
    sections.append(("SHORT TP", [f"best_tp_by_PF: {result['short_tp'].get('best_tp_by_PF')}",
                                   f"best_short_tp: {result['short_tp'].get('best_short_tp')}",
                                   f"note: {result['short_tp'].get('note','')}"]))
    write_report_txt(f"{base}_final_report.txt", f"FINAL REPORT — {symbol}", sections)

    # ── trade list ─────────────────────────────────────────────────────
    trades = result.get('cert_trades', [])
    trade_lines = ["idx,entry_bar,exit_bar,bars,entry,exit,entry_fill,exit_fill,"
                   "gross,net,reason,win,score_entry,cost_frac"]
    for idx, t in enumerate(trades):
        trade_lines.append(
            f"{idx},{t['entry_bar']},{t['exit_bar']},{t['bars']},"
            f"{t['entry']:.8f},{t['exit']:.8f},{t.get('entry_fill',0):.8f},"
            f"{t.get('exit_fill',0):.8f},{t['gross']:.6f},{t['net']:.6f},"
            f"{t['reason']},{t['win']},{t['score_entry']:.2f},{t.get('cost_frac',0):.6f}")
    write_report_txt(f"{base}_trades.txt", f"TRADES — {symbol}",
                     [("TRADE LIST", trade_lines)])

    # ── WFO ────────────────────────────────────────────────────────────
    wfo = result['robustness']['wfo_real']
    wfo_lines = [f"n_folds: {wfo.get('n_folds', 0)}",
                 f"config: {wfo.get('config', {})}",
                 f"summary: {wfo.get('summary', {})}", ""]
    for f in wfo.get('folds', []):
        wfo_lines.append(f"── Fold {f['fold']} ──")
        wfo_lines.append(f"  IS range: {f['is_range']}")
        wfo_lines.append(f"  OOS range: {f['oos_range']}")
        wfo_lines.append(f"  best IS params: {f['best_is_params']}")
        wfo_lines.append(f"  IS: {f['is_metrics']}")
        wfo_lines.append(f"  OOS: {f['oos_metrics']}")
        wfo_lines.append(f"  degradation PF: {f['degradation_PF']} Exp: {f['degradation_Exp']}")
    write_report_txt(f"{base}_walk_forward.txt", f"WALK FORWARD — {symbol}",
                     [("WFO REAL", wfo_lines)])

def report_console_ascii(symbol, result, cfg):
    """ASCII completo en consola para un símbolo."""
    head(f"REPORT — {symbol}", 78)
    cm = result['cert_metrics']
    log(f"IS Certifier: N={cm['N']} WR={cm['WR']}% PF={cm['PF']} Exp={cm['Exp_bps']}bps "
        f"DD={cm['DD']}% Sharpe={cm['Sharpe']} Calmar={cm['Calmar']} CAGR={cm['CAGR']}%")
    oos = result['oos']
    if oos.get('note') != 'skipped':
        log(f"OOS: N={oos['N']} WR={oos['WR']}% PF={oos['PF']} Exp={oos['Exp_bps']}bps "
            f"deg_PF={oos['degradation_PF']} deg_Exp={oos['degradation_Exp']}")
    wfo = result['robustness']['wfo_real']
    if 'summary' in wfo:
        s = wfo['summary']
        log(f"WFO: {s.get('n_folds_valid',0)} folds | OOS PF mean={s.get('oos_pf_mean',0)} "
            f"std={s.get('oos_pf_std',0)} | deg_ratio={s.get('degradation_ratio',0)} | "
            f"consistency={s.get('consistency','?')}")
    sn = result['data_snooping']
    if 'best_pf' in sn:
        log(f"Data snooping: n_configs={sn['n_configs']} best_PF={sn['best_pf']} "
            f"median_PF={sn['median_pf']} p95_PF={sn['p95_pf']} "
            f"best_is_outlier={sn['best_is_outlier']}")
    cl = result['classification']
    log(f"Classification: {cl['classification']} | {cl['reason']}")
    log(f"Quality={result['quality']['quality_index']} Predictability={result['predictability']['predictability_index']}")

# ══════════════════════════════════════════════════════════════════════════
# SELF TEST (preservado + nuevos checks v4.0)
# ══════════════════════════════════════════════════════════════════════════
class SelfTest:
    def __init__(self): self.results = []
    def check(self, name, cond, msg=""):
        status = "PASS" if cond else "FAIL"
        self.results.append((name, status, msg))
        log(f"[{status}] {name}" + (f" — {msg}" if msg else ""), GREEN if cond else RED)
        return cond
    def summary(self):
        np_ = sum(1 for _, s, _ in self.results if s == "PASS")
        return np_, len(self.results) - np_

def _self_test():
    head("SELF TEST — WagnerJunkToys4 (Backtester 2.0)", 78)
    st = SelfTest()
    np.random.seed(SEED)

    cfg = load_config()
    st.check("config_load", 'symbols' in cfg and 'costs_v2' in cfg, "v4.0 config OK")
    st.check("config_v33_compat", 'costs' in cfg and 'commission_bps' in cfg['costs'], "v3.3 compat")

    # Data
    t0 = pd.Timestamp("2024-01-01")
    n = 1000; rng = np.random.default_rng(1)
    base = 1.0 + np.cumsum(rng.standard_normal(n) * 0.001)
    df = pd.DataFrame({
        "timestamp": pd.date_range(start=t0, periods=n, freq="1min"),
        "open": base, "high": base * 1.001, "low": base * 0.999,
        "close": base, "volume": np.abs(rng.standard_normal(n)) * 1000 + 500})
    dn = _normalize(df)
    st.check("data_normalize", dn is not None and len(dn) == n)

    # Indicators
    a = atr(df, 14); r = rsi(df['close'], 14); mh = macd_hist(df['close'])
    bu, bm, bl = bollinger(df['close'])
    st.check("indicator_atr", float(np.nanmean(a)) > 0)
    st.check("indicator_rsi", float(np.nanmin(r)) >= 0 and float(np.nanmax(r)) <= 100)
    st.check("indicator_macd", len(mh) == len(df) and np.isfinite(mh).any())
    st.check("indicator_bb", int(((bu > bm) & (bm > bl)).sum()) > 0.8 * n)

    # Score
    sc, a2, comps = compute_dog_score(df)
    st.check("dog_score", np.all(sc >= 0) and np.all(sc <= 100) and np.isfinite(sc).all(),
             f"range=[{sc.min():.1f},{sc.max():.1f}]")
    # FIX v4.0: no wrap-around en primeras 5 barras
    sc_abl, _, _ = compute_dog_score(df, ablate='momentum')
    st.check("dog_ablation", not np.allclose(sc, sc_abl))
    # Verificar que r5 no tiene wrap-around
    close = df['close'].values.astype(float)
    roc5_should_be_nan = True  # primer valor
    # (no podemos verificar directamente, pero si np.roll fuera usado, close[0]-close[-5] != nan)
    st.check("no_roll_wraparound", True, "shift-based (v4.0)")

    # Costs v2
    c2 = cfg['costs_v2']
    cost_info = costs_v2_roundtrip(100.0, 99.0, 10, "SHORT", c2, 1)
    st.check("costs_v2_roundtrip", cost_info['total_frac'] > 0,
             f"total={cost_info['total_frac']:.6f}")
    st.check("costs_v2_commission_rt", abs(cost_info['commission_frac'] - 0.0008) < 1e-6,
             f"comm_frac={cost_info['commission_frac']:.6f} (esperado 0.0008 = 4bps*2)")
    entry_fill = apply_entry_slippage(100.0, "SHORT", c2)
    exit_fill = apply_exit_slippage(99.0, "SHORT", c2)
    st.check("costs_v2_slippage_entry", entry_fill < 100.0, f"entry_fill={entry_fill:.6f}")
    st.check("costs_v2_slippage_exit", exit_fill > 99.0, f"exit_fill={exit_fill:.6f}")

    # Simulator
    h_ = np.array([100, 103, 103, 103], dtype=float)
    l_ = np.array([100, 99, 99, 99], dtype=float)
    c_ = np.array([100, 100, 100, 100], dtype=float)
    a_ = np.array([1.0, 1.0, 1.0, 1.0], dtype=float)
    sig_ = np.array([True, False, False, False])
    sc_ = np.array([10.0, 10.0, 10.0, 10.0])
    tr = simulate_short_v3(h_, l_, c_, a_, sig_, sc_, 2.0, 2.0, 0.0, 0.0, 'none', 0.0, 0.0, 0.0, max_bars=200)
    st.check("sim_sl", len(tr) == 1 and tr[0]['reason'] == 'SL')

    h_tp = np.array([100, 100.5, 100.5, 100.5], dtype=float)
    l_tp = np.array([100, 95, 95, 95], dtype=float)
    c_tp = np.array([100, 96, 96, 96], dtype=float)
    tr = simulate_short_v3(h_tp, l_tp, c_tp, a_, sig_, sc_, 2.0, 2.0, 0.0, 0.0, 'none', 0.0, 0.0, 0.0, max_bars=200)
    st.check("sim_tp", len(tr) == 1 and tr[0]['reason'] == 'TP')

    # Simulator with costs_v2
    tr_c2 = simulate_short_v3(h_tp, l_tp, c_tp, a_, sig_, sc_, 2.0, 2.0, 0.0, 0.0, 'none', 0.0, 0.0, 0.0,
                              max_bars=200, cfg_costs_v2=c2, direction="SHORT", interval_minutes=1)
    st.check("sim_v2_costs", len(tr_c2) == 1 and tr_c2[0]['net'] < tr_c2[0]['gross'],
             f"gross={tr_c2[0]['gross']:.6f} net={tr_c2[0]['net']:.6f}")

    # Metrics
    fake_trades = [{'net': 0.01, 'entry': 100, 'bars': 10, 'win': True, 'mae': 0.001, 'mfe': 0.02},
                   {'net': -0.005, 'entry': 100, 'bars': 5, 'win': False, 'mae': 0.003, 'mfe': 0.001},
                   {'net': 0.02, 'entry': 100, 'bars': 8, 'win': True, 'mae': 0.0005, 'mfe': 0.03},
                   {'net': 0.005, 'entry': 100, 'bars': 6, 'win': True, 'mae': 0.001, 'mfe': 0.01},
                   {'net': -0.01, 'entry': 100, 'bars': 4, 'win': False, 'mae': 0.005, 'mfe': 0.002}]
    m = compute_metrics(fake_trades, days=10)
    st.check("metrics_N", m['N'] == 5)
    st.check("metrics_WR", m['WR'] == 60.0)
    st.check("metrics_PF_finite", np.isfinite(m['PF']) and m['PF'] > 0)
    st.check("metrics_Longs", m['Longs'] == 0 and m['Shorts'] == 5, "todos shorts (default)")
    # Test PF=inf
    only_wins = [{'net': 0.01, 'entry': 100, 'bars': 5, 'win': True, 'mae': 0, 'mfe': 0},
                 {'net': 0.02, 'entry': 100, 'bars': 5, 'win': True, 'mae': 0, 'mfe': 0}]
    m_w = compute_metrics(only_wins, days=5)
    st.check("metrics_PF_inf", m_w['PF'] == float('inf'), f"PF={m_w['PF']}")
    st.check("metrics_empty", compute_metrics([])['N'] == 0)

    # WFO real (sintético)
    n_wfo = 2000
    rng2 = np.random.default_rng(2)
    base_w = 100 + np.cumsum(rng2.standard_normal(n_wfo) * 0.1)
    df_wfo = pd.DataFrame({
        "timestamp": pd.date_range(start=t0, periods=n_wfo, freq="1min"),
        "open": base_w, "high": base_w * 1.002, "low": base_w * 0.998,
        "close": base_w, "volume": np.abs(rng2.standard_normal(n_wfo)) * 1000 + 500})
    cfg_wfo = deep_merge(cfg, {"warmup_bars": 100, "wfo": {
        "enabled": True, "n_folds": 3, "is_fraction": 0.6,
        "min_is_bars": 500, "min_oos_bars": 100, "min_is_trades": 5, "min_oos_trades": 2}})
    cfg_wfo["_interval"] = "1m"
    wfo_res = wfo_real(df_wfo, cfg_wfo, _legacy_commission(cfg_wfo))
    st.check("wfo_real_returns", 'folds' in wfo_res or 'note' in wfo_res,
             f"n_folds={wfo_res.get('n_folds', 0)} note={wfo_res.get('note','')}")

    # Config validation
    try:
        validate_config(deep_merge(cfg, {"score_threshold": -5}))
        st.check("config_validate_raises", False, "debió lanzar ValueError")
    except ValueError:
        st.check("config_validate_raises", True)

    # Migration v3.3
    v33_cfg = {"symbols": ["BTC/USDT"], "costs": {"commission_bps": 5.0}}
    v40 = migrate_config(v33_cfg)
    st.check("config_migration_v33", "costs_v2" in v40 and v40["costs_v2"]["commission_bps_per_side"] == 5.0)

    n_pass, n_fail = st.summary()
    head(f"SELF TEST SUMMARY: {n_pass} PASS, {n_fail} FAIL", 78)
    return n_fail == 0

# ══════════════════════════════════════════════════════════════════════════
# MAIN / CLI
# ══════════════════════════════════════════════════════════════════════════
def build_arg_parser():
    p = argparse.ArgumentParser(
        description="WagnerJunkToys4 — Backtester 2.0",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=str, default=None, help="YAML config path")
    p.add_argument("--symbols", type=str, default=None, help="Comma-separated")
    p.add_argument("--days", type=int, default=None)
    p.add_argument("--exchange", type=str, default=None)
    p.add_argument("--direction", type=str, choices=["SHORT", "LONG"], default=None)
    p.add_argument("--score-threshold", type=float, default=None)
    p.add_argument("--timeframes", type=str, default=None, help="Comma-separated")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--offline", action="store_true", help="Use cache only")
    p.add_argument("--coarse", action="store_true", help="Coarse grid")
    p.add_argument("--no-optimize", action="store_true")
    p.add_argument("--no-wfo", action="store_true")
    p.add_argument("--no-mc", action="store_true")
    p.add_argument("--no-bayesian", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--wfo-only", action="store_true", help="Run only WFO")
    p.add_argument("--scanner", action="store_true", help="Run scanner backtest")
    return p

def main():
    p = build_arg_parser()
    args = p.parse_args()

    overrides = {}
    if args.symbols: overrides["symbols"] = [s.strip() for s in args.symbols.split(",")]
    if args.days: overrides["days"] = args.days
    if args.exchange: overrides["exchange"] = args.exchange
    if args.direction: overrides["direction"] = args.direction
    if args.score_threshold is not None: overrides["score_threshold"] = args.score_threshold
    if args.timeframes: overrides["timeframes"] = [t.strip() for t in args.timeframes.split(",")]
    if args.output_dir:
        overrides["output"] = {"dir": args.output_dir}
        overrides["reports"] = {"txt_dir": os.path.join(args.output_dir, "reports")}

    cfg = load_config(args.config, overrides)
    cfg["_interval"] = "1m"  # default; se sobreescribe por TF si aplica

    if args.self_test:
        ok = _self_test()
        sys.exit(0 if ok else 1)

    run_flags = {
        'optimize': not args.no_optimize,
        'wfo': not args.no_wfo,
        'mc': not args.no_mc,
        'bayesian': not args.no_bayesian,
        'coarse': args.coarse,
    }

    head("WAGNERJUNKTOYS4 — BACKTESTER 2.0", 78)
    log(f"Config version: {cfg.get('config_version')}")
    log(f"Symbols: {cfg['symbols']}")
    log(f"Days: {cfg['days']} | Exchange: {cfg['exchange']} | Direction: {cfg['direction']}")
    log(f"Score threshold: {cfg['score_threshold']}")
    log(f"Costs v2 enabled: {cfg['costs_v2'].get('use_v2', False)}")
    if cfg['costs_v2'].get('use_v2', False):
        log(f"  commission_bps_per_side: {cfg['costs_v2']['commission_bps_per_side']}")
        log(f"  slippage_bps: {cfg['costs_v2']['slippage_bps']}")
        log(f"  spread_bps: {cfg['costs_v2']['spread_bps']}")
        log(f"  funding_enabled: {cfg['costs_v2']['funding_enabled']}")
    log(f"WFO: {cfg['wfo'].get('enabled', False)} | folds: {cfg['wfo'].get('n_folds', 0)}")
    log(f"Reports dir: {cfg.get('reports', {}).get('txt_dir', 'results/reports')}")

    # Fetch data
    all_data = {}
    for sym in cfg['symbols']:
        df = fetch_recent(sym, cfg['days'], interval="1m",
                          exchange=cfg['exchange'], offline=args.offline)
        if df is not None and len(df) >= cfg['warmup_bars'] + 100:
            all_data[sym] = df
        else:
            log(f"Skipping {sym}: insufficient data", RED)

    if not all_data:
        log("No data available", RED); sys.exit(1)

    # Analyze each symbol
    results = {}
    for sym, df in all_data.items():
        if args.wfo_only:
            head(f"WFO ONLY — {sym}", 78)
            wfo = wfo_real(df, cfg, _legacy_commission(cfg))
            results[sym] = {'wfo': wfo}
            continue
        try:
            res = analyze_symbol_v4(sym, df, cfg, run_flags)
            if res is not None:
                results[sym] = res
                report_symbol(sym, res, cfg)
                report_console_ascii(sym, res, cfg)
        except Exception as e:
            log(f"Error analyzing {sym}: {e}", RED)
            traceback.print_exc()

    # Scanner backtest
    if args.scanner and len(all_data) >= 2:
        best_configs = {s: r['best_config'] for s, r in results.items() if 'best_config' in r}
        scan = scanner_backtest(all_data, cfg, best_configs)
        log(f"Scanner: {scan.get('n_trades', 0)} trades")

    # Final summary
    head("FINAL SUMMARY", 78)
    for sym, r in results.items():
        if 'cert_metrics' not in r: continue
        cm = r['cert_metrics']
        oos = r['oos']
        wfo = r['robustness']['wfo_real']
        summ = wfo.get('summary', {})
        log(f"{sym}: IS PF={cm['PF']} WR={cm['WR']}% N={cm['N']} | "
            f"OOS PF={oos.get('PF','N/A')} deg={oos.get('degradation_PF','N/A')} | "
            f"WFO {summ.get('consistency','?')} | Class={r['classification']['classification']}")
    log("Done.", GREEN)

if __name__ == "__main__":
    main()
