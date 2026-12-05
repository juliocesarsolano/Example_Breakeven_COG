"""Au break-even cut-off grade - Streamlit front end."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.config import deep_update, load_config, mettype_list
from src.cutoff import solve_cutoff
from src.economics import BlockInputs, compute_block_value, route_label

APP_VERSION = "2.0"
CFG_PATH = Path(__file__).resolve().parent / "config" / "cutoff_params.yml"

COST_LABELS = {
    "IncrementalMining": "Incremental mining",
    "Rehandle": "Ore rehandle",
    "IncrementalTSF": "Incremental TSF",
    "ProcessVariable": "Process variable",
    "ProcessFixed": "Process fixed + power",
    "Limestone": "Limestone",
    "OtherProcessAllocation": "Other allocations",
    "GandA": "G&A",
    "CSR": "CSR",
    "Closure": "Closure",
    "Sustaining": "Ore sustaining capital",
}

st.set_page_config(page_title="Au Cut-off Grade", page_icon=":material/analytics:", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem;}
h1 {font-weight: 650; letter-spacing: -0.02em;}
[data-testid="stMetric"] {
    background: #F3F5F8; border: 1px solid #E1E5EB; border-radius: 8px; padding: 0.9rem 1rem;
}
[data-testid="stMetricLabel"] p {font-size: 0.85rem; color: #4A5565;}
[data-testid="stSidebar"] h3 {font-size: 0.95rem; margin-top: 0.6rem;}
.app-footer {color: #6B7280; font-size: 0.8rem; border-top: 1px solid #E1E5EB; padding-top: 0.6rem; margin-top: 2rem;}
</style>
""",
    unsafe_allow_html=True,
)


# =============================================================================
# Configuration and cached calculations
# =============================================================================
@st.cache_data(show_spinner=False)
def _load(path: str) -> Dict[str, Any]:
    return load_config(path)


@st.cache_data(show_spinner=False, max_entries=5000)
def cutoff_cached(cfg_json: str, mt: str, s: float, s2: float, dil: float, price: float,
                  method: str, f: float, basis: str, solver: str) -> Dict[str, Any]:
    cfg = json.loads(cfg_json)
    blk = BlockInputs(au_gt=0.0, s_total_pct=s, s2_pct=s2, dilution_pct=dil)
    r = solve_cutoff(cfg, mt, blk, price, method, f, basis, solver=solver, tol_f=1e-9)
    if r.au_cutoff_gt is None:
        return {"cutoff": None, "message": r.message}
    o = r.at_solution
    return {
        "cutoff": r.au_cutoff_gt,
        "boundary": r.at_bin_boundary,
        "recovery": o.au_recovery_fraction,
        "rec_flo": o.recovery.aurec_flo_fraction,
        "rec_pox": o.recovery.aurec_pox_fraction,
        "rec_flot_conc": o.recovery.flot_recovery_fraction,
        "mass_pull": o.recovery.mass_pull_pct,
        "au_conc": o.recovery.au_concentrate_gt,
        "source": o.recovery.source,
        "revenue": o.revenue_usd_per_t,
        "cost": -o.total_cost_usd_per_t,
        "costs": {k: -v for k, v in o.cost_breakdown.items() if k != "TotalCost"},
    }


@st.cache_data(show_spinner=False)
def grade_curve(cfg_json: str, mt: str, s: float, s2: float, dil: float, price: float,
                method: str, f: float, basis: str) -> pd.DataFrame:
    cfg = json.loads(cfg_json)
    blk = BlockInputs(au_gt=0.0, s_total_pct=s, s2_pct=s2, dilution_pct=dil)
    rows = []
    for au in np.round(np.arange(0.20, 4.0001, 0.01), 4):
        o = compute_block_value(cfg, mt, replace(blk, au_gt=float(au)), price, method, f, basis)
        rows.append({"Au (g/t)": float(au), "Recovery (%)": o.au_recovery_fraction * 100,
                     "Block value (USD/t)": o.block_value_usd_per_t})
    return pd.DataFrame(rows)


def fmt(x: float | None, nd: int = 3, suffix: str = "") -> str:
    return "—" if x is None else f"{x:,.{nd}f}{suffix}"


try:
    cfg = _load(str(CFG_PATH))
    mettypes = mettype_list(cfg)
except Exception as exc:  # startup guard
    st.error(f"Configuration could not be loaded: {exc}")
    st.stop()

methods = cfg["metallurgical_models"]["methods"]
method_keys = list(methods)
prices = cfg["economic_parameters"]["prices"]
default_split = float(cfg["processing"]["flo_split_default"])

# =============================================================================
# Sidebar
# =============================================================================
with st.sidebar:
    st.markdown("### Scenario")
    context = st.segmented_control(
        "Classification", ["reserve", "resource"], default="reserve",
        format_func=str.capitalize, key="context",
    ) or "reserve"
    if st.session_state.get("context_prev") != context:
        st.session_state["au_price"] = float(prices[context]["au_usd_per_oz"])
        st.session_state["context_prev"] = context
    au_price = st.number_input("Au price (USD/oz)", min_value=100.0, step=50.0, key="au_price")

    st.markdown("### Block")
    mettype = st.selectbox("MetType", mettypes, index=mettypes.index("movc") if "movc" in mettypes else 0,
                           key="mettype")
    c1, c2 = st.columns(2)
    s_total = c1.number_input("Total S (%)", 0.0, 30.0, 9.10, 0.1, format="%.2f", key="s_total")
    s2 = c2.number_input("S2 (%)", 0.0, 30.0, 7.92, 0.1, format="%.2f", key="s2")
    dilution = st.number_input("Dilution (%)", 0.0, 50.0, 0.0, 0.5, format="%.2f", key="dilution")
    if s2 > s_total:
        st.warning("S2 exceeds Total S.")

    st.markdown("### Processing")
    route = st.segmented_control(
        "Route", ["Flotation", "Blend", "Direct POX"], default="Blend", key="route"
    ) or "Blend"
    if route == "Blend":
        pct = st.slider("Feed to flotation (%)", 0.0, 100.0, round(default_split * 100, 2), 0.01, format="%.2f",
                        help="The remainder of the feed is processed by direct POX.", key="flo_pct")
        flo_fraction = pct / 100.0
    else:
        flo_fraction = 1.0 if route == "Flotation" else 0.0
    method = st.selectbox("Recovery model", method_keys, format_func=lambda k: methods[k]["label"], key="method")

    st.markdown("### Economics")
    power = st.number_input("Power (USD/kWh)", 0.0, 1.0,
                            float(cfg["economic_parameters"]["power_usd_per_kwh"]), 0.001, format="%.4f",
                            key="power")
    royalty_pct = st.number_input("Royalty (%)", 0.0, 50.0,
                                  float(cfg["economic_parameters"]["royalty_fraction"]) * 100, 0.1, format="%.2f",
                                  key="royalty")

    with st.expander("Advanced settings"):
        basis = st.radio(
            "Direct-POX recovery basis", ["head", "concentrate"],
            format_func=lambda k: "Head grade" if k == "head" else "Concentrate grade",
            help="Grade used in the POX recovery curve for the direct-POX share of the feed.",
            key="basis",
        )
        solver = st.radio("Root finder", ["brent", "bisection"], format_func=str.capitalize, key="solver")

cfg_run = deep_update(cfg, {"economic_parameters": {
    "power_usd_per_kwh": float(power), "royalty_fraction": float(royalty_pct) / 100.0}})
cfg_json = json.dumps(cfg_run, sort_keys=True)


def run(mt: str, meth: str | None = None, f: float | None = None, price: float | None = None) -> Dict[str, Any]:
    return cutoff_cached(
        cfg_json, mt, float(s_total), float(s2), float(dilution),
        float(au_price if price is None else price), meth or method,
        float(flo_fraction if f is None else f), basis, solver,
    )


# =============================================================================
# Header
# =============================================================================
st.title("Au Break-even Cut-off Grade")
st.markdown(
    "Calculates the gold grade at which a block's net revenue equals its ore processing cost, "
    "by MetType, processing route and sulphur content."
)
st.caption(
    f"{context.capitalize()} · Au {au_price:,.0f} USD/oz · {mettype} · {route_label(flo_fraction)} · "
    f"{methods[method]['label']}"
)

res = run(mettype)

tab_main, tab_mt, tab_sens, tab_method = st.tabs(["Cut-off", "By MetType", "Sensitivity", "Methodology"])

# =============================================================================
# Cut-off
# =============================================================================
with tab_main:
    if res["cutoff"] is None:
        st.error("No break-even grade found for the current inputs. " + res.get("message", ""))
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Au cut-off grade", fmt(res["cutoff"], 3, " g/t"))
        k2.metric("Au recovery at cut-off", fmt(res["recovery"] * 100, 1, " %"))
        k3.metric("Total ore cost", fmt(res["cost"], 2, " USD/t"))
        k4.metric("Net revenue at cut-off", fmt(res["revenue"], 2, " USD/t"))
        if res["boundary"]:
            st.info("The cut-off falls on a recovery-bin limit, where block value changes in a step.")

        left, right = st.columns([3, 2], gap="large")
        with left:
            st.markdown("##### Ore cost breakdown (USD/t)")
            dfc = pd.DataFrame(
                [{"Component": COST_LABELS.get(k, k), "USD/t": v} for k, v in res["costs"].items()]
            ).sort_values("USD/t", ascending=False)
            bars = alt.Chart(dfc).mark_bar(cornerRadiusEnd=2).encode(
                x=alt.X("USD/t:Q", title="USD/t (negative = credit)"),
                y=alt.Y("Component:N", sort=None, title=None),
                color=alt.condition(alt.datum["USD/t"] < 0, alt.value("#7FA7C9"), alt.value("#1F4E79")),
                tooltip=["Component", alt.Tooltip("USD/t:Q", format=",.3f")],
            )
            st.altair_chart(bars.properties(height=330))
        with right:
            st.markdown("##### Recovery at cut-off")
            detail = pd.DataFrame([
                ("Recovery basis", res["source"].replace("table", "bin").capitalize()),
                ("Flotation route recovery", fmt(res["rec_flo"] * 100, 2, " %")),
                ("Direct POX recovery", fmt(res["rec_pox"] * 100, 2, " %")),
                ("Flotation recovery to concentrate", fmt(res["rec_flot_conc"] * 100, 2, " %")),
                ("Mass pull", fmt(res["mass_pull"], 2, " %")),
                ("Concentrate grade", fmt(res["au_conc"], 3, " g/t")),
            ], columns=["Item", "Value"])
            st.dataframe(detail, hide_index=True, width="stretch")

# =============================================================================
# By MetType
# =============================================================================
with tab_mt:
    blend_f = flo_fraction if 0.0 < flo_fraction < 1.0 else default_split
    routes = {"Flotation": 1.0, f"Blend {blend_f:.2%}": blend_f, "Direct POX": 0.0}
    rows = []
    for mt in mettypes:
        for rname, f in routes.items():
            r = run(mt, f=f)
            ok = r["cutoff"] is not None
            rows.append({
                "MetType": mt, "Route": rname,
                "Cut-off (g/t)": r["cutoff"],
                "Recovery (%)": r["recovery"] * 100 if ok else None,
                "Ore cost (USD/t)": r["cost"] if ok else None,
            })
    dmt = pd.DataFrame(rows)

    chart = alt.Chart(dmt.dropna()).mark_bar().encode(
        x=alt.X("MetType:N", title=None, sort=mettypes),
        xOffset=alt.XOffset("Route:N", sort=list(routes)),
        y=alt.Y("Cut-off (g/t):Q"),
        color=alt.Color("Route:N", sort=list(routes),
                        scale=alt.Scale(domain=list(routes), range=["#1F4E79", "#4F81B0", "#A9C4DE"]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["MetType", "Route", alt.Tooltip("Cut-off (g/t):Q", format=".3f"),
                 alt.Tooltip("Recovery (%):Q", format=".1f")],
    )
    st.altair_chart(chart.properties(height=320))

    wide = dmt.pivot(index="MetType", columns="Route", values="Cut-off (g/t)")[list(routes)].reindex(mettypes)
    st.dataframe(
        wide.reset_index(), hide_index=True, width="stretch",
        column_config={c: st.column_config.NumberColumn(c, format="%.3f g/t") for c in routes},
    )

    with st.expander("Full results"):
        st.dataframe(
            dmt, hide_index=True, width="stretch",
            column_config={
                "Cut-off (g/t)": st.column_config.NumberColumn(format="%.4f"),
                "Recovery (%)": st.column_config.NumberColumn(format="%.2f"),
                "Ore cost (USD/t)": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    with st.expander("Recovery model comparison"):
        comp = []
        for mt in mettypes:
            row = {"MetType": mt}
            for mk in method_keys:
                row[methods[mk]["label"]] = run(mt, meth=mk)["cutoff"]
            comp.append(row)
        st.caption(f"Route: {route_label(flo_fraction)}")
        st.dataframe(
            pd.DataFrame(comp), hide_index=True, width="stretch",
            column_config={methods[mk]["label"]: st.column_config.NumberColumn(format="%.3f g/t")
                           for mk in method_keys},
        )

    st.download_button(
        "Download results (CSV)",
        dmt.assign(Classification=context, Au_price_usd_oz=au_price, Total_S_pct=s_total, S2_pct=s2,
                   Dilution_pct=dilution, Power_usd_kwh=power, Royalty_pct=royalty_pct,
                   Recovery_model=methods[method]["label"]).to_csv(index=False).encode("utf-8"),
        file_name=f"au_cutoff_{context}_{au_price:.0f}.csv",
        mime="text/csv",
    )

# =============================================================================
# Sensitivity
# =============================================================================
with tab_sens:
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("##### Cut-off vs Au price")
        dp = pd.DataFrame([{"Au price (USD/oz)": p, "Cut-off (g/t)": run(mettype, price=float(p))["cutoff"]}
                           for p in np.arange(1500.0, 3500.01, 100.0)]).dropna()
        line = alt.Chart(dp).mark_line(point=True, color="#1F4E79").encode(
            x=alt.X("Au price (USD/oz):Q", scale=alt.Scale(zero=False)),
            y=alt.Y("Cut-off (g/t):Q", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("Au price (USD/oz):Q", format=",.0f"), alt.Tooltip("Cut-off (g/t):Q", format=".3f")],
        )
        here = alt.Chart(pd.DataFrame({"x": [au_price]})).mark_rule(color="#C0392B", strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart((line + here).properties(height=300))
    with c2:
        st.markdown("##### Cut-off vs feed to flotation")
        dfg = pd.DataFrame([{"Feed to flotation (%)": f * 100, "Cut-off (g/t)": run(mettype, f=float(f))["cutoff"]}
                            for f in np.round(np.arange(0.0, 1.0001, 0.05), 4)]).dropna()
        line2 = alt.Chart(dfg).mark_line(point=True, color="#1F4E79").encode(
            x="Feed to flotation (%):Q",
            y=alt.Y("Cut-off (g/t):Q", scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("Feed to flotation (%):Q", format=".0f"),
                     alt.Tooltip("Cut-off (g/t):Q", format=".3f")],
        )
        here2 = alt.Chart(pd.DataFrame({"x": [flo_fraction * 100]})).mark_rule(
            color="#C0392B", strokeDash=[4, 4]).encode(x="x:Q")
        st.altair_chart((line2 + here2).properties(height=300))

    st.markdown("##### Recovery and block value vs Au grade")
    dc = grade_curve(cfg_json, mettype, float(s_total), float(s2), float(dilution), float(au_price),
                     method, float(flo_fraction), basis)
    base = alt.Chart(dc).encode(x=alt.X("Au (g/t):Q"))
    rec_c = base.mark_line(color="#1F4E79").encode(
        y=alt.Y("Recovery (%):Q", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("Au (g/t):Q", format=".2f"), alt.Tooltip("Recovery (%):Q", format=".2f")])
    bv_c = base.mark_line(color="#1F4E79").encode(
        y="Block value (USD/t):Q",
        tooltip=[alt.Tooltip("Au (g/t):Q", format=".2f"), alt.Tooltip("Block value (USD/t):Q", format=".2f")])
    zero = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#9CA3AF").encode(y="y:Q")
    c3, c4 = st.columns(2, gap="large")
    c3.altair_chart(rec_c.properties(height=260))
    c4.altair_chart((bv_c + zero).properties(height=260))

# =============================================================================
# Methodology
# =============================================================================
with tab_method:
    t = cfg["metallurgical_models"]["recovery_table"]
    fl = cfg["metallurgical_models"]["flotation"]
    px = cfg["metallurgical_models"]["pox"]
    mp = fl["mass_pull"]
    red = methods["ltp2026"]["flotation_reduction_pts"]
    lo, mg = t["au_low_max_gt"], t["au_medium_max_gt"]
    s1, s2b = t["s_bin_1_max_pct"], t["s_bin_2_max_pct"]
    st.markdown(
        f"""
**Break-even condition.** The cut-off is the Au grade at which block value is zero, with Ag set to 0 g/t:

`Block value = Au / 31.1035 × Recovery × (Price − Selling cost) × (1 − Royalty) − Ore cost`

**Ore cost (USD/t).** Incremental mining and TSF (ore relative to waste), ore rehandle, process variable cost as
a function of Total S, process fixed and power, limestone, other allocations, G&A, CSR, closure and ore
sustaining capital. Annual fixed costs are spread over {cfg['processing']['throughput_mtpa']} Mtpa.

**Processing route.** A share of the feed is floated (concentrate to POX, flotation tails recovery
{fl['tails_recovery_fraction']:.0%}) and the remainder goes to direct POX. Recoveries and costs are weighted by
that share.

**Solution.** The lowest grade with a sign change in block value is bracketed and solved with Brent's
method or bisection.

Results are planning scenarios and do not replace the approved cut-off grades.
"""
    )

    st.markdown("#### Recovery models")
    st.markdown(
        f"""
Au recovery is built from three pieces, all per MetType:

- **Flotation recovery to concentrate** (%): `recF = S2·Fa + (S2/Au)·Fb + Fc/Au + Fd − reduction`
- **Mass pull** (%): `MP = {mp['slope']}·S2 + {mp['intercept']}`; concentrate grade = Au × recF / MP.
- **POX recovery** (%): `{px['intercept_pct']} + {px['slope_pct_per_gt']}·grade` for grade ≤ {px['grade_limit_gt']} g/t,
  otherwise {px['max_pct']}.

The flotation route recovers `recF × POX(concentrate grade) + (1 − recF) × {fl['tails_recovery_fraction']}`
(flotation tails). The direct-POX route recovers `POX(head grade)`.

**{methods['ltp2026']['label']}** (default)

| In-situ Au (g/t) | Flotation recovery | POX recovery |
|---|---|---|
| < {lo} | Table, by Total S bin: L1 (S < {s1} %), L2 ({s1}–{s2b} %), L3 (≥ {s2b} %); minus {red} pts | Table, same bin |
| {lo} – {mg} | Table, bin MG (no S dependence); minus {red} pts | Table, bin MG |
| ≥ {mg} | Formula with reduction = {red} pts | POX curve |

Inside each bin the recovery is constant, so block value changes in steps. At {lo} and {mg} g/t the
recovery jumps from one bin to the next (or to the formula).

**{methods['continuous']['label']}**

Formula and POX curve over the full grade range, with no table and no reduction. Recovery varies
smoothly with grade.
"""
    )

    with st.expander("Recovery parameters by MetType"):
        st.caption("Flotation formula constants")
        st.dataframe(pd.DataFrame(fl["constants_by_mettype"]).T, width="stretch")
        st.caption(f"Tabulated recoveries (%): flotation to concentrate (before the {red} pt reduction) / POX")
        rows = {
            b: {m: f"{v[0] * 100:.1f} / {v[1] * 100:.1f}" for m, v in t[b].items()}
            for b in ("L1", "L2", "L3", "MG")
        }
        st.dataframe(pd.DataFrame(rows).T, width="stretch")

# =============================================================================
# Footer
# =============================================================================
try:
    cfg_hash = hashlib.sha256(CFG_PATH.read_bytes()).hexdigest()[:12]
except OSError:
    cfg_hash = "n/a"
st.markdown(
    f'<div class="app-footer">Mineral Resources · Pueblo Viejo · v{APP_VERSION} · '
    f'parameters {cfg.get("metadata", {}).get("generated_on", "")} ({cfg_hash}) · '
    f'Developed by Julio César Solano Arroyo</div>',
    unsafe_allow_html=True,
)
