#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
streamlit_scanner.py — Dashboard del Scanner.
Pestañas: Scanner, Research, Timeframes, MTF, Management Lab,
          Compatibility, Configuración.
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd
import streamlit as st

from scanner_engine import load_config, scan_market

BASE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.join(BASE, "results", "scanner_lab")
CFG_PATH = os.path.join(BASE, "scanner_config.yaml")


def _load_json(name):
    p = os.path.join(LAB_DIR, name)
    if not os.path.exists(p):
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


st.set_page_config(page_title="Wagner Junk Toys Scanner", layout="wide")
st.title("Wagner Junk Toys — Scanner & Management Lab")

tabs = st.tabs([
    "Scanner", "Research", "Timeframes", "MTF",
    "Management Lab", "Compatibility", "Configuración",
])

# ── 0. Scanner ────────────────────────────────────────────────────────────
with tabs[0]:
    st.header("Señales actuales")
    if st.button("Ejecutar scan"):
        try:
            cfg = load_config(CFG_PATH)
            out = scan_market(cfg, mode="manual")
            st.success(f"Señales: {out['n_signals']} · "
                       f"activos: {out['n_scanned']} · "
                       f"saltados: {len(out['skipped_unapproved'])}")
            if out["signals"]:
                st.dataframe(pd.DataFrame(out["signals"]))
            st.subheader("Diagnóstico por activo")
            if out["per_asset"]:
                st.dataframe(pd.DataFrame(out["per_asset"]))
        except Exception as e:
            st.error(str(e))

# ── 1. Research ───────────────────────────────────────────────────────────
with tabs[1]:
    st.header("Research — estados y validación")
    rep = _load_json("research_report.json")
    if not rep:
        st.info("Ejecutá `python run_scanner.py lab` primero.")
    else:
        rows = []
        for a in rep.get("timeframe_analysis", []):
            if "error" in a:
                rows.append({"symbol": a["symbol"],
                             "timeframe": a["timeframe"],
                             "status": "ERROR",
                             "error": a["error"]})
                continue
            cls = a.get("classification", {})
            val = a.get("validation", {})
            m = a.get("metrics_full", {})
            rows.append({
                "symbol": a["symbol"], "timeframe": a["timeframe"],
                "n_signals": a.get("n_signals"),
                "N": m.get("N"), "PF": m.get("PF"),
                "WR": m.get("WR"), "DD": m.get("DD"),
                "n_oos": val.get("n_oos"),
                "pbo": val.get("pbo"), "dsr": val.get("dsr"),
                "status": cls.get("status"),
                "approved": cls.get("approved"),
                "signal_file_hash": a.get("signal_file_hash"),
            })
        st.dataframe(pd.DataFrame(rows))
        st.caption("PBO/DSR ausentes se muestran como None, nunca 0.0. "
                   "El estado y approved se calculan sobre muestra OOS.")

# ── 2. Timeframes ─────────────────────────────────────────────────────────
with tabs[2]:
    st.header("Estudio independiente por timeframe")
    rep = _load_json("research_report.json")
    if not rep or not rep.get("timeframe_rankings"):
        st.info("Ejecutá `python run_scanner.py lab` primero.")
    else:
        for comp in rep["timeframe_rankings"]:
            st.subheader(comp["symbol"])
            st.info(comp["conclusion"])
            if comp.get("ranking"):
                st.dataframe(pd.DataFrame(comp["ranking"]))
            st.caption("Cada TF se analizó de forma independiente sin "
                       "información de los otros.")

# ── 3. MTF ────────────────────────────────────────────────────────────────
with tabs[3]:
    st.header("MTF — validación contra TF base individual")
    rep = _load_json("research_report.json")
    if not rep or not rep.get("mtf_analysis"):
        st.info("Ejecutá `python run_scanner.py lab --mtf` para generar "
                "resultados MTF. Solo se evalúa después del estudio "
                "individual por TF.")
    else:
        for m in rep["mtf_analysis"]:
            if "error" in m:
                st.warning(f"{m.get('mtf')}: {m['error']}")
                continue
            st.subheader(f"{m['symbol']} — {m['mtf']}")
            st.write(f"**Veredicto:** {m['verdict']}")
            cols = st.columns(3)
            cols[0].metric("PF MTF", m["metrics"]["PF"])
            cols[1].metric("PF base",
                           m["base_metrics"].get("PF", 0))
            cols[2].metric("Δ PF",
                           m.get("pf_delta_vs_base") or 0)
            st.caption(f"signal_file_hash MTF: "
                       f"`{m.get('signal_file_hash')}`")

# ── 4. Management Lab ─────────────────────────────────────────────────────
with tabs[4]:
    st.header("Management Lab — Grid Search de gestión")
    rep = _load_json("research_report.json")
    if not rep:
        st.info("Ejecutá `python run_scanner.py lab` primero.")
    else:
        for entry in rep.get("variants_matrix", []):
            st.subheader(
                f"{entry['symbol']} {entry['timeframe']} · "
                f"signal_file_hash={entry['signal_file_hash']}")
            rows = []
            for v in entry["variants"]:
                m = v["metrics"]
                rows.append({
                    "policy": v["label"],
                    "N": m["N"], "PF": m["PF"], "WR": m["WR"],
                    "DD": m["DD"], "Exp_bps": m["Exp_bps"],
                    "exit_reasons": m.get("exit_reason_counts"),
                })
            df_v = pd.DataFrame(rows).sort_values("PF", ascending=False)
            st.dataframe(df_v)
            st.caption("Todas las variantes comparten el mismo "
                       "signal_file_hash. Diferencias = solo gestión.")
        if rep.get("best_combinations"):
            st.subheader("Ranking global TF + gestión")
            st.dataframe(pd.DataFrame(rep["best_combinations"][:50]))

# ── 5. Compatibility ──────────────────────────────────────────────────────
with tabs[5]:
    st.header("Compatibility — señal nueva vs legacy")
    comp = _load_json("compat_report.json")
    if not comp:
        st.info("Ejecutá `python run_scanner.py compat --symbol ETH/USDT "
                "--timeframe 4h` para generar el reporte.")
    else:
        st.json(comp)
        st.caption(comp.get("legacy_note", ""))

# ── 6. Configuración ──────────────────────────────────────────────────────
with tabs[6]:
    st.header("Configuración actual")
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH, "r", encoding="utf-8") as f:
            st.code(f.read(), language="yaml")
    else:
        st.warning("scanner_config.yaml no existe todavía.")
