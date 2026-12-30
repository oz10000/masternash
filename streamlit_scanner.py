#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""streamlit_scanner.py — Dashboard (restaurado + Management Lab)."""
from __future__ import annotations
import os, json
import pandas as pd
import streamlit as st
from scanner_engine import load_config, scan_market

BASE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.join(BASE, "results", "scanner_lab")


def _load_json(name):
    p = os.path.join(LAB_DIR, name)
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


st.set_page_config(page_title="Wagner Junk Toys Scanner", layout="wide")
st.title("Wagner Junk Toys — Scanner & Management Lab")
tabs = st.tabs(["Scanner", "Research", "Management Lab", "Compatibility"])

with tabs[0]:
    st.header("Señales actuales")
    if st.button("Ejecutar scan"):
        out = scan_market(load_config(), mode="manual")
        st.dataframe(pd.DataFrame(out["signals"]))

with tabs[1]:
    st.header("Research — estados")
    rep = _load_json("research_report.json")
    if rep:
        rows = []
        for a in rep.get("assets", []):
            m = a.get("base_metrics", {})
            rows.append({"symbol": a.get("symbol"),
                         "tf": a.get("timeframe"),
                         "N": m.get("N"), "PF": m.get("PF"),
                         "WR": m.get("WR"), "DD": m.get("DD")})
        st.dataframe(pd.DataFrame(rows))

with tabs[2]:
    st.header("Management Lab — misma señal, distinta gestión")
    rep = _load_json("research_report.json")
    if rep:
        for a in rep.get("assets", []):
            st.subheader(f"{a['symbol']} {a['timeframe']} · "
                         f"{a['signal_file_hash']}")
            rows = [{"policy": v["policy"],
                     **{k: v["metrics"].get(k) for k in ("N","PF","WR","DD")}}
                    for v in a.get("variants", [])]
            st.dataframe(pd.DataFrame(rows).sort_values("PF", ascending=False))

with tabs[3]:
    st.header("Compatibility")
    comp = _load_json("compat_report.json")
    if comp:
        st.json(comp)
