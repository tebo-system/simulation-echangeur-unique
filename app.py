#!/usr/bin/env python3
"""Dashboard Streamlit interactif pour la simulation d'échangeurs."""

from __future__ import annotations

import os
from typing import Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from simulation import (
    CP_AIR_DEFAULT,
    EXCHANGER_DEPTH_M,
    RHO_AIR_DEFAULT,
    V_F1_M3H_DEFAULT,
    V_F3_M3H_DEFAULT,
    AirInput,
    E1,
    FinGeometry,
    HeatTransferParams,
    RefrigerantInput,
    SimulationConfig,
    SimulationResult,
    air_block_endpoint_path,
    air_boundary_field,
    air_side_ht_from_geometry,
    capacity_from_volume_m3h,
    cell_enthalpy,
    cell_endpoint_temperatures,
    describe_outputs,
    e1_refrigerant_boundary_field,
    fin_wall_temperatures_along_path,
    l4c4_target_cell,
    list_fluids,
    mix_T_F3_in,
    previous_serpentine_cell,
    refrigerant_row_endpoints,
    refrigerant_th_along_path,
    saturated_liquid_residual,
    solve,
    temperatures_along_path,
    temperatures_within_cells_along_path,
    tune_pressure_for_saturated_liquid,
)


def build_config_from_sidebar() -> SimulationConfig:
    st.sidebar.header("Paramètres de simulation")

    st.sidebar.subheader("Frigorigène")
    fluids = list_fluids()
    default_idx = fluids.index("R290") if "R290" in fluids else 0
    fluid = st.sidebar.selectbox("Fluide", fluids, index=default_idx)
    T_in = st.sidebar.number_input(
        "Tin frigorigène [°C]",
        value=80.0,
        step=0.5,
        format="%.2f",
    )
    mass_flow = st.sidebar.number_input(
        "Débit massique [kg/s]",
        value=0.003,
        min_value=1e-6,
        step=0.001,
        format="%.4f",
    )
    if "pending_pressure_bar" in st.session_state:
        st.session_state.pressure_bar = float(st.session_state.pop("pending_pressure_bar"))
    if "pressure_bar" not in st.session_state:
        st.session_state.pressure_bar = 16.0
    pressure_bar = st.sidebar.number_input(
        "Pression circuit [bar]",
        min_value=0.01,
        step=0.1,
        format="%.2f",
        key="pressure_bar",
        help=(
            "Pression uniforme du circuit. Utiliser "
            "« Auto-régler P (liquide L4C4) » pour placer le front "
            "liquide juste en L4C4 (h≤h_f) avec l'amont encore diphasique."
        ),
    )
    st.sidebar.caption(
        "Cible auto-P : **L4C4** liquide + cellule amont serpentin **non** liquide "
        "(E1 locale row=3, col=3)."
    )

    st.sidebar.subheader("Air")
    T_F1_in = st.sidebar.number_input(
        "Tin F1 [°C]",
        value=-10.0,
        step=0.5,
        format="%.2f",
    )
    T_F2_in = st.sidebar.number_input(
        "Tin F2 [°C]",
        value=18.0,
        step=0.5,
        format="%.2f",
    )
    st.sidebar.caption(
        "Débits [m³/h] : **F1** et **F3** contrôlés ; **F2 = F3 − F1**. "
        "F1 et F2 se **mélangent** (deux Tin) → Tin F3 ; "
        "seul F3 traverse l'échangeur 4×20 (bas→haut). "
        "F1=0 → mélange = F2 seul."
    )
    V_F1_m3h = st.sidebar.number_input(
        "V̇_F1 [m³/h] — branche froide (mélange)",
        value=float(V_F1_M3H_DEFAULT),
        min_value=0.0,
        step=1.0,
        format="%.1f",
        help=(
            "Débit F1 [m³/h] entrant dans le mélange amont. "
            "Ne traverse pas l'échangeur. 0 = F3 alimenté par F2 seul."
        ),
    )
    V_F3_m3h = st.sidebar.number_input(
        "V̇_F3 [m³/h] — air à travers E1 (4×20)",
        value=float(V_F3_M3H_DEFAULT),
        min_value=0.0,
        step=5.0,
        format="%.1f",
        help=(
            "Débit F3 [m³/h] à travers l'échangeur unique (bas→haut). "
            "Doit être > F1. F2 = F3 − F1."
        ),
    )
    if float(V_F3_m3h) <= float(V_F1_m3h):
        st.sidebar.error("V̇_F3 doit être **strictement supérieur** à V̇_F1 (F2 = F3 − F1).")
        V_F3_m3h = float(V_F1_m3h) + 1.0
    V_F2_m3h = float(V_F3_m3h) - float(V_F1_m3h)
    C_F1_info = capacity_from_volume_m3h(float(V_F1_m3h), RHO_AIR_DEFAULT, CP_AIR_DEFAULT)
    C_F2_info = capacity_from_volume_m3h(float(V_F2_m3h), RHO_AIR_DEFAULT, CP_AIR_DEFAULT)
    C_F3_info = capacity_from_volume_m3h(float(V_F3_m3h), RHO_AIR_DEFAULT, CP_AIR_DEFAULT)
    st.sidebar.caption(
        f"F2 dérivé = {V_F2_m3h:.1f} m³/h · "
        f"C_F1 ≈ {C_F1_info:.2f} · C_F2 ≈ {C_F2_info:.2f} · C_F3 ≈ {C_F3_info:.2f} W/K"
    )

    st.sidebar.subheader("Géométrie ailettes (tôles ondulées)")
    st.sidebar.caption(
        "Cellule **2 cm** (axe air) × **4 cm** (largeur), "
        f"profondeur **{EXCHANGER_DEPTH_M*100:.0f} cm**. "
        "h air dérivé (surface 3D + convection compacte) ; "
        "ha dérivé sur la face F3 (20 colonnes)."
    )
    fin_pitch_mm = st.sidebar.number_input(
        "Pas d'ailettes [mm]",
        value=2.0,
        min_value=0.2,
        step=0.1,
        format="%.2f",
    )
    fin_thickness_mm = st.sidebar.number_input(
        "Épaisseur ailette [mm]",
        value=0.1,
        min_value=0.01,
        step=0.01,
        format="%.2f",
    )
    tube_pitch_mm = st.sidebar.number_input(
        "Pas de tubes [mm]",
        value=20.0,
        min_value=1.0,
        step=1.0,
        format="%.1f",
    )
    tube_od_mm = st.sidebar.number_input(
        "Ø extérieur tube [mm] (hyp.)",
        value=5.0,
        min_value=1.0,
        step=0.5,
        format="%.1f",
        help="Non fourni dans le cahier des charges — hypothèse documentée pour A_tube et trous d'ailettes.",
    )
    corr_area = st.sidebar.slider(
        "Facteur d'aire ondulée f_aire",
        min_value=1.10,
        max_value=1.30,
        value=1.20,
        step=0.01,
        help="Aire développée / aire projetée (amplitude ondulation ≈ 0,4 mm).",
    )

    fin_geom = FinGeometry(
        fin_pitch_m=float(fin_pitch_mm) * 1e-3,
        fin_thickness_m=float(fin_thickness_mm) * 1e-3,
        tube_pitch_m=float(tube_pitch_mm) * 1e-3,
        tube_od_m=float(tube_od_mm) * 1e-3,
        corrugation_area_factor=float(corr_area),
        depth_m=EXCHANGER_DEPTH_M,
    )
    derived_e1 = air_side_ht_from_geometry(
        fin_geom,
        V_m3h=float(V_F3_m3h),
        n_cols_face=20,
    )
    st.sidebar.caption(
        f"n_fins≈{derived_e1.n_fins:.1f} · A≈{derived_e1.area*1e4:.1f} cm²/cell "
        f"(profondeur {EXCHANGER_DEPTH_M*100:.0f} cm)\n\n"
        f"E1 h≈**{derived_e1.h:.1f}** (U≈{derived_e1.U_max:.2f} m/s, V̇_F3, 20 cols)"
    )
    T_mix_preview = (
        (capacity_from_volume_m3h(float(V_F1_m3h)) * float(T_F1_in)
         + capacity_from_volume_m3h(float(V_F2_m3h)) * float(T_F2_in))
        / max(capacity_from_volume_m3h(float(V_F3_m3h)), 1e-30)
        if float(V_F1_m3h) > 0
        else float(T_F2_in)
    )
    st.sidebar.caption(f"Tin F3 (mélange) ≈ **{T_mix_preview:.2f}** °C")

    override_h = st.sidebar.checkbox("Forcer h manuellement", value=False)
    if override_h:
        h = st.sidebar.number_input(
            "h air forcé [W/(m²·K)]",
            value=float(max(derived_e1.h, 1.0)),
            min_value=1e-6,
            step=5.0,
            format="%.1f",
        )
    else:
        h = derived_e1.h
    area = derived_e1.area

    return SimulationConfig(
        refrigerant=RefrigerantInput(
            fluid=fluid,
            T_in=float(T_in),
            mass_flow=float(mass_flow),
            pressure_Pa=float(pressure_bar) * 1e5,
        ),
        air=AirInput(
            T_F1_in=float(T_F1_in),
            T_F2_in=float(T_F2_in),
            V_F1_m3h=float(V_F1_m3h),
            V_F3_m3h=float(V_F3_m3h),
        ),
        heat_transfer=HeatTransferParams(
            h=float(h),
            area=float(area),
            derived=derived_e1,
            derived_e1=derived_e1,
            forced_h=bool(override_h),
        ),
        fin_geometry=fin_geom,
    )


def _shared_temperature_ylim(*series: np.ndarray) -> tuple[float, float]:
    """Échelle Y commune pour comparer courbes air et frigorigène."""
    finite = np.concatenate([np.asarray(s, dtype=float).ravel() for s in series])
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0
    t_min = float(finite.min())
    t_max = float(finite.max())
    if abs(t_max - t_min) < 1e-9:
        pad = 1.0
    else:
        pad = 0.05 * (t_max - t_min)
    return t_min - pad, t_max + pad


def _map_color_limits(result: SimulationResult) -> tuple[float, float]:
    air_b, _ = air_boundary_field(result)
    e1_b = e1_refrigerant_boundary_field(result)
    finite = np.concatenate(
        [
            result.T_air[np.isfinite(result.T_air)],
            result.T_ref[np.isfinite(result.T_ref)],
            air_b[np.isfinite(air_b)],
            e1_b[np.isfinite(e1_b)],
        ]
    )
    if finite.size == 0:
        return 0.0, 1.0
    vmin = float(finite.min())
    vmax = float(finite.max())
    if abs(vmax - vmin) < 1e-9:
        vmax = vmin + 1.0
    return vmin, vmax


def _plotly_heatmap(
    z: np.ndarray,
    *,
    title: str,
    x_labels: list[str],
    y_labels: list[str],
    hover: np.ndarray,
    vmin: float,
    vmax: float,
    gap_x0: float | None = None,
    gap_x1: float | None = None,
):
    """Heatmap Plotly avec tooltip T à 0,1 °C."""
    import plotly.graph_objects as go

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=list(range(z.shape[1])),
            y=list(range(z.shape[0])),
            customdata=hover,
            text=hover,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale="RdBu_r",
            zmin=vmin,
            zmax=vmax,
            colorbar={"title": "°C"},
            xgap=1,
            ygap=1,
        )
    )
    if gap_x0 is not None and gap_x1 is not None:
        for x in (gap_x0, gap_x1):
            fig.add_vline(x=x, line_width=1, line_dash="dash", line_color="black", opacity=0.7)
    fig.update_layout(
        title=title,
        xaxis={
            "title": "Colonnes",
            "tickmode": "array",
            "tickvals": list(range(len(x_labels))),
            "ticktext": x_labels,
            "side": "bottom",
        },
        yaxis={
            "title": "Lignes",
            "tickmode": "array",
            "tickvals": list(range(len(y_labels))),
            "ticktext": y_labels,
            "autorange": "reversed",
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        margin={"l": 60, "r": 20, "t": 50, "b": 60},
        height=280,
    )
    return fig


def make_temperature_maps_plotly(result: SimulationResult):
    """Cartes 2D Plotly — E1 unique aux frontières."""
    geom = result.geom
    vmin, vmax = _map_color_limits(result)
    n_rows = geom.n_rows
    n_cols = geom.n_cols

    z_air, y_air = air_boundary_field(result)
    hover_air = np.empty(z_air.shape, dtype=object)
    for i in range(z_air.shape[0]):
        for j in range(z_air.shape[1]):
            v = z_air[i, j]
            if np.isfinite(v):
                hover_air[i, j] = (
                    f"Air E1<br>{y_air[i]}<br>col {j}<br>T = {v:.1f} °C"
                )
            else:
                hover_air[i, j] = ""
    x_air = [f"c{c}" for c in range(n_cols)]
    fig_air = _plotly_heatmap(
        z_air,
        title=(
            "Carte air (°C) — frontières "
            f"({n_rows + 1} lignes) — F3↑ (mélange F1+F2 amont)"
        ),
        x_labels=x_air,
        y_labels=y_air,
        hover=hover_air,
        vmin=vmin,
        vmax=vmax,
    )

    e1_b = e1_refrigerant_boundary_field(result)
    n_b = n_cols + 1
    hover_ref = np.empty(e1_b.shape, dtype=object)
    x_labels = ["G"] + [f"c{c}|c{c + 1}" for c in range(n_cols - 1)] + ["D"]
    for i in range(n_rows):
        for c in range(n_b):
            v = float(e1_b[i, c])
            hover_ref[i, c] = (
                f"Ref frontière<br>L{i + 1}, {x_labels[c]}<br>T = {v:.1f} °C"
            )
    y_ref = [f"L{j + 1}" for j in range(n_rows)]
    fig_ref = _plotly_heatmap(
        e1_b,
        title=(
            "Carte frigorigène (°C) — frontières verticales "
            f"({n_b} cols — inlet / inter / outlet)"
        ),
        x_labels=x_labels,
        y_labels=y_ref,
        hover=hover_ref,
        vmin=vmin,
        vmax=vmax,
    )
    return fig_air, fig_ref


def make_results_figure(result: SimulationResult) -> plt.Figure:
    """Courbe T air/ref/ailette (Tin→Tout / cellule) + diagramme T–h."""
    o = result.outputs
    fluid = result.fluid
    path = result.path
    n_cells = len(path)
    n_sub = 10
    x_prof, T_air_prof, T_ref_prof = temperatures_within_cells_along_path(
        result, n_sub=n_sub
    )
    T_air_in, T_air_out, T_ref_in, T_ref_out = cell_endpoint_temperatures(result)
    T_fin_cell = fin_wall_temperatures_along_path(result)
    # T_fin lumped constant sur [i, i+1] — même x-index cellule que air/ref
    T_fin_prof = np.empty_like(T_air_prof)
    for i in range(n_cells):
        sl = slice(i * n_sub, i * n_sub + n_sub + 1)
        T_fin_prof[sl] = T_fin_cell[i]
    cell_idx = np.arange(n_cells)
    cell_mid = cell_idx + 0.5


    h_ref_path, T_ref_th = refrigerant_th_along_path(result)
    y_lo, y_hi = _shared_temperature_ylim(
        T_air_prof,
        T_ref_prof,
        T_fin_prof,
        T_ref_th,
        T_air_in,
        T_air_out,
        T_ref_in,
        T_ref_out,
        T_fin_cell,
    )
    T_air_ends, air_labels = air_block_endpoint_path(result)
    air_steps = np.arange(len(T_air_ends))

    T_op_min = float(min(np.min(T_ref_th), np.min(T_air_ends), result.config.refrigerant.T_in))
    T_op_max = float(max(np.max(T_ref_th), np.max(T_air_ends), o.T_ref_out))
    margin = max(5.0, 0.25 * (T_op_max - T_op_min + 1e-6))
    T_curve_min = T_op_min - margin - 10.0
    T_curve_max = T_op_max + margin + 10.0
    T_iso, h_iso = fluid.isobar_enthalpy_curve(T_curve_min, T_curve_max)

    fig, (ax_T, ax_h) = plt.subplots(
        1,
        2,
        figsize=(14, 5.2),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.2, 1.0]},
    )

    # Profils Tin→Tout (~10 pts/cellule) + marqueurs Tin/Tout
    ax_T.plot(
        x_prof,
        T_air_prof,
        "-",
        color="#264653",
        lw=1.5,
        label="T air (Tin→Tout)",
    )
    ax_T.plot(
        x_prof,
        T_ref_prof,
        "-",
        color="#e76f51",
        lw=1.5,
        label="T frigorigène (Tin→Tout)",
    )
    ax_T.plot(
        x_prof,
        T_fin_prof,
        "-",
        color="#2a9d8f",
        lw=1.6,
        label="T ailette / paroi (série ha_air, h_i)",
    )
    ax_T.plot(
        cell_idx,
        T_air_in,
        "o",
        color="#264653",
        ms=4.0,
        mfc="white",
        mew=1.2,
        label="Air Tin",
    )
    ax_T.plot(
        cell_idx + 1.0,
        T_air_out,
        "s",
        color="#264653",
        ms=3.5,
        label="Air Tout",
    )
    ax_T.plot(
        cell_idx,
        T_ref_in,
        "o",
        color="#e76f51",
        ms=4.0,
        mfc="white",
        mew=1.2,
        label="Ref Tin",
    )
    ax_T.plot(
        cell_idx + 1.0,
        T_ref_out,
        "s",
        color="#e76f51",
        ms=3.5,
        label="Ref Tout",
    )
    ax_T.plot(
        cell_mid,
        T_fin_cell,
        "D",
        color="#2a9d8f",
        ms=3.5,
        mfc="white",
        mew=1.1,
        label="T_fin (centre cellule)",
    )
    ax_T.set_ylim(y_lo, y_hi)
    ax_T.set_xlabel("Indice cellule le long du serpentin (Tin → Tout / cellule)")
    ax_T.set_ylabel("Température [°C]")
    ax_T.set_title("T air, frigorigène & ailette — Tin/Tout + T_fin par cellule")
    ax_T.grid(True, alpha=0.3)
    ax_T.legend(loc="best", fontsize=7)

    ax_h.plot(
        h_iso,
        T_iso,
        color="#1f4e79",
        lw=2.0,
        label=f"Isobare P={fluid.pressure_Pa / 1e5:.2f} bar",
    )
    ax_h.plot(
        h_ref_path,
        T_ref_th,
        "o-",
        color="#e76f51",
        ms=3.0,
        lw=1.6,
        label="Frigorigène (h solveur, 1 pt / cellule)",
    )
    sat = fluid.saturation_temperatures()
    if sat is not None:
        t_l, t_v = sat
        ax_h.axhline(t_l, color="#2a9d8f", ls=":", lw=1.2, label=f"Tsat≈{t_l:.1f} °C")
        if abs(t_v - t_l) > 0.05:
            ax_h.axhline(t_v, color="#2a9d8f", ls="--", lw=1.0)
        sat_h = fluid.saturation_enthalpies()
        if sat_h is not None:
            h_f, h_g = sat_h[0] / 1000.0, sat_h[1] / 1000.0
            ax_h.axvspan(h_f, h_g, color="#2a9d8f", alpha=0.08, label="Zone diphasique")

    # Air : 5 frontières/échangeur (Tin + interfaces + Tout), E2↓ puis E1↑
    ax_h_air = ax_h.twiny()
    ax_h_air.plot(
        air_steps,
        T_air_ends,
        "s--",
        color="#264653",
        ms=6,
        lw=1.6,
        label="Air (frontières F3↑, Tin mélange → haut)",
    )
    ax_h_air.set_xlim(-0.5, len(air_steps) - 0.5)
    ax_h_air.set_xticks(air_steps)
    ax_h_air.set_xticklabels(air_labels, fontsize=7, rotation=30, ha="left")
    ax_h_air.set_xlabel("Parcours air (frontières Tin/inter/Tout) — pas une enthalpie")

    th_ylo, th_yhi = _shared_temperature_ylim(T_ref_th, T_ref_prof, T_air_ends)
    ax_h.set_ylim(th_ylo, th_yhi)

    ax_h.set_xlabel("Enthalpie frigorigène h [kJ/kg]")
    ax_h.set_ylabel("Température [°C]")
    ax_h.set_title(f"Diagramme T–h — {fluid.label} ({fluid.backend})")
    ax_h.grid(True, alpha=0.3)

    handles_h, labels_h = ax_h.get_legend_handles_labels()
    handles_a, labels_a = ax_h_air.get_legend_handles_labels()
    ax_h.legend(handles_h + handles_a, labels_h + labels_a, loc="best", fontsize=7)

    fig.suptitle(
        "Simulation Échangeur unique — E1 4×20 (air×ref frontières)",
        fontsize=11,
    )
    return fig


def render_metrics(result: SimulationResult) -> None:
    o = result.outputs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tin F1 (mélange)", f"{o.T_F1_out:.2f} °C")
    c2.metric("T mélange → F3", f"{o.T_F3_in:.2f} °C")
    c3.metric("Tout F3 (haut)", f"{o.T_F3_out:.2f} °C")
    c4.metric("Tout frigorigène", f"{o.T_ref_out:.2f} °C")

    p1, p2, p3 = st.columns(3)
    p1.metric(
        "P frigorigène (bilan)",
        f"{o.Q_ref_W:.1f} W",
        help=(
            "Puissance échangée côté frigorigène : Σ ha_eff·(T_ref−T_air) "
            "avec ha_eff = série (ha air + tube×contact), T_ref = T(h,P). "
            ">0 si le frigorigène se refroidit."
        ),
    )
    p2.metric(
        "Puissance côté air",
        f"{o.Q_air_W:.1f} W",
        help="C_F3·(T_F3_out−T_F3_in) ; >0 si l'air se réchauffe.",
    )
    p3.metric(
        "ṁ·cp·ΔT (solveur)",
        f"{o.Q_cp_W:.1f} W",
        help="Équivalent du modèle linéaire à cp constant ; peut différer de ṁ·Δh réel.",
    )

    u_all = result.u_ref_e1.ravel()
    tau_all = result.tau_ref_e1.ravel()
    rho_all = result.rho_ref_e1.ravel()
    st.caption(
        f"Frigorigène tube : u ∈ [{float(np.min(u_all)):.2f}, {float(np.max(u_all)):.2f}] m/s · "
        f"ρ ∈ [{float(np.min(rho_all)):.1f}, {float(np.max(rho_all)):.1f}] kg/m³ · "
        f"τ ∈ [{float(np.min(tau_all))*1e3:.1f}, {float(np.max(tau_all))*1e3:.1f}] ms "
        f"(ṁ constant, ρ(P,h) CoolProp ; plus lent → plus d’échange)"
    )


def run_solve(config: SimulationConfig) -> SimulationResult:
    return solve(config)


def main() -> None:
    st.set_page_config(
        page_title="Simulation Échangeur Unique 4×20",
        layout="wide",
    )
    st.title("Simulation Échangeur Unique (4×20)")
    st.caption(
        "Échangeur unique 4×20 — régime permanent, serpentin type E1 "
        "(entrée haut-gauche → sortie bas-gauche). "
        "Air : F1+F2 se mélangent → F3 traverse l'échangeur bas→haut. "
        "Dashboard sur le port **8503** (original : 8502)."
    )

    config = build_config_from_sidebar()
    run_clicked = st.sidebar.button("Lancer le calcul", type="primary", use_container_width=True)
    auto_p_clicked = st.sidebar.button(
        "Auto-régler P (liquide L4C4)",
        use_container_width=True,
        help=(
            "Brent sur f(P)=h−h_f à L4C4 : front liquide juste en L4C4 "
            "(h≤h_f) et amont serpentin encore diphasique/vapeur (h>h_f)."
        ),
    )

    if "result" not in st.session_state:
        st.session_state.result = None
    if "last_error" not in st.session_state:
        st.session_state.last_error = None
    if "tune_info" not in st.session_state:
        st.session_state.tune_info = None

    if auto_p_clicked:
        st.session_state.last_error = None
        with st.spinner("Recherche de P (encadrement + Brent)…"):
            try:
                tune = tune_pressure_for_saturated_liquid(config)
                st.session_state.pending_pressure_bar = float(tune.pressure_bar)
                st.session_state.result = tune.result
                st.session_state.tune_info = tune.message
                st.session_state.tune_converged = bool(
                    tune.converged and tune.front_ok
                )
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.session_state.result = None
                st.session_state.tune_info = None
                st.session_state.last_error = str(exc)

    if run_clicked:
        st.session_state.last_error = None
        st.session_state.tune_info = None
        with st.spinner("Calcul en cours…"):
            try:
                st.session_state.result = run_solve(config)
            except Exception as exc:  # noqa: BLE001 — afficher l'erreur dans l'UI
                st.session_state.result = None
                st.session_state.last_error = str(exc)

    if st.session_state.last_error:
        st.error(f"Échec du calcul : {st.session_state.last_error}")

    result: Optional[SimulationResult] = st.session_state.result
    if result is None:
        st.info(
            "Réglez les paramètres dans la barre latérale, puis "
            "**Lancer le calcul** ou **Auto-régler P (liquide L4C4)**."
        )
        return

    if st.session_state.tune_info:
        if st.session_state.get("tune_converged", True):
            st.success(st.session_state.tune_info)
        else:
            st.warning(st.session_state.tune_info)

    st.subheader("Résultats")
    render_metrics(result)
    try:
        cell = l4c4_target_cell(result.geom)
        prev = previous_serpentine_cell(result.geom, cell)
        h_cell = cell_enthalpy(result, cell)
        h_prev = cell_enthalpy(result, prev)
        resid = saturated_liquid_residual(result, cell)
        resid_prev = saturated_liquid_residual(result, prev)
        x_cell = float(result.fluid.quality_from_enthalpy(h_cell))
        x_prev = float(result.fluid.quality_from_enthalpy(h_prev))
        sat = result.fluid.saturation_enthalpies()
        hf = sat[0] / 1000.0 if sat else float("nan")
        front = "OK" if (resid <= 0.0 and resid_prev > 0.0) else "hors cible"
        st.caption(
            f"L4C4 {cell} : h={h_cell/1000.0:.2f} kJ/kg, h_f={hf:.2f} kJ/kg, "
            f"h−h_f={resid:.1f} J/kg, x={x_cell:.4f} "
            f"(≤0 = liquide) · amont {prev} : h−h_f={resid_prev:.1f} J/kg, "
            f"x={x_prev:.4f} (>0 = encore diphasique/vapeur) · front {front}"
        )
    except Exception as exc:  # noqa: BLE001
        st.caption(f"L4C4 : indisponible ({exc})")
    with st.expander("Détails fluide / bilans", expanded=False):
        st.code(describe_outputs(result))

    st.markdown("#### Cartes 2D (survol → T à 0,1 °C)")
    fig_air, fig_ref = make_temperature_maps_plotly(result)
    st.plotly_chart(fig_air, width="stretch")
    st.plotly_chart(fig_ref, width="stretch")
    st.caption(
        "Températures aux **frontières** — "
        f"**{result.geom.n_rows + 1} lignes air** (Tout haut … Tin bas mélange). "
        f"Frigorigène : **{result.geom.n_cols + 1} colonnes** (bords G/D + interfaces)."
    )

    fig = make_results_figure(result)
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


if __name__ == "__main__":
    # Permet un smoke-test hors Streamlit : SIM_SMOKE=1 python app.py
    if os.environ.get("SIM_SMOKE") == "1":
        cfg = SimulationConfig()
        res = run_solve(cfg)
        assert res.geom.n_rows == 4 and res.geom.n_cols == 20
        assert len(res.path) == 4 * 20
        # Serpentin : start top-left, end bottom-left
        assert res.path[0] == (E1, 0, 0)
        assert res.path[-1] == (E1, 0, 3)
        fig = make_results_figure(res)
        assert fig is not None
        assert np.isfinite(res.outputs.T_F3_out)
        plt.close(fig)
        fig_air, fig_ref = make_temperature_maps_plotly(res)
        assert fig_air is not None and fig_ref is not None
        T_ends, labels = air_block_endpoint_path(res)
        assert len(T_ends) == res.geom.n_rows + 1
        assert labels[0] == "E1-in"
        air_b, air_ylab = air_boundary_field(res)
        assert air_b.shape == (res.geom.n_rows + 1, res.geom.n_cols)
        assert len(air_ylab) == res.geom.n_rows + 1
        assert np.allclose(air_b[-1, 0], res.outputs.T_F3_in)
        e1_b = e1_refrigerant_boundary_field(res)
        assert e1_b.shape == (res.geom.n_rows, res.geom.n_cols + 1)
        assert np.all(np.isfinite(e1_b))
        ends = refrigerant_row_endpoints(res)
        assert len(ends["E1"]) == res.geom.n_rows and ends["E2"] == []
        for row, t_in, t_out in ends["E1"]:
            assert np.isclose(t_in, e1_b[row, 0]) or np.isclose(t_in, e1_b[row, -1])
            assert np.isclose(t_out, e1_b[row, 0]) or np.isclose(t_out, e1_b[row, -1])

        from simulation import RefrigerantInput, AirInput

        cfg_lo = SimulationConfig(
            refrigerant=RefrigerantInput(mass_flow=0.003),
            air=AirInput(T_F1_in=-10.0, T_F2_in=18.0, V_F1_m3h=30.0, V_F3_m3h=200.0),
        )
        res_lo = run_solve(cfg_lo)
        # Mélange amont : T_F3_in between F1 and F2
        assert res_lo.config.air.T_F1_in < res_lo.outputs.T_F3_in < res_lo.config.air.T_F2_in
        assert abs(res_lo.outputs.T_F1_out - res_lo.config.air.T_F1_in) < 1e-9
        T_air_p, T_ref_p = temperatures_along_path(res_lo)
        h_p, T_th_p = refrigerant_th_along_path(res_lo)
        assert np.all(T_ref_p >= T_air_p - 1e-4), "T_ref < T_air at 3 g/s"
        assert float(np.max(np.abs(T_ref_p - T_th_p))) < 0.05, "T vs T–h mismatch"
        x_w, Ta_w, Tr_w = temperatures_within_cells_along_path(res_lo, n_sub=10)
        assert len(x_w) == len(res_lo.path) * 10 + 1
        Tai, Tao, Tri, Tro = cell_endpoint_temperatures(res_lo)
        assert np.allclose(Tai[0], Ta_w[0]) and np.allclose(Tao[-1], Ta_w[-1])
        from simulation import fin_wall_temperatures_along_path, resolve_exchanger_ha

        T_fin = fin_wall_temperatures_along_path(res_lo)
        assert T_fin.shape == T_air_p.shape
        _, ha_e1, _, _ = resolve_exchanger_ha(res_lo.config)
        for i, cell in enumerate(res_lo.path):
            _, col, row = cell
            ha_e = float(res_lo.ha_eff_e1[row, col])
            if ha_e1 > 0 and ha_e > 0:
                expect = T_air_p[i] + (ha_e / ha_e1) * (T_ref_p[i] - T_air_p[i])
                assert abs(T_fin[i] - expect) < 1e-9
                lo, hi = sorted((T_air_p[i], T_ref_p[i]))
                assert lo - 1e-6 <= T_fin[i] <= hi + 1e-6
        fig2 = make_results_figure(res_lo)
        plt.close(fig2)

        cfg_f3 = SimulationConfig(air=AirInput(V_F1_m3h=5.0, V_F3_m3h=200.0))
        res_f3 = run_solve(cfg_f3)
        dT_f3 = res_f3.outputs.T_F3_out - res_f3.outputs.T_F3_in
        assert dT_f3 > 5.0, f"expected meaningful F3 ΔT, got {dT_f3}"
        assert abs(res_f3.config.air.V_F2_m3h - 195.0) < 1e-9

        # F1=0 : mélange = F2 seul
        cfg0 = SimulationConfig(air=AirInput(V_F1_m3h=0.0, V_F3_m3h=200.0))
        res0 = run_solve(cfg0)
        assert abs(res0.config.air.V_F2_m3h - 200.0) < 1e-9
        assert abs(res0.outputs.T_F3_in - res0.config.air.T_F2_in) < 1e-6
        assert abs(mix_T_F3_in(res0.config.air) - res0.config.air.T_F2_in) < 1e-9

        cell_l4c4 = l4c4_target_cell(res.geom)
        assert cell_l4c4 == (E1, 3, 3)
        assert np.isfinite(cell_enthalpy(res, cell_l4c4))
        assert np.isfinite(saturated_liquid_residual(res, cell_l4c4))
        from simulation import previous_serpentine_cell, liquid_front_ok

        prev_l4c4 = previous_serpentine_cell(res.geom, cell_l4c4)
        assert prev_l4c4 == (E1, 4, 3)
        tune_p = tune_pressure_for_saturated_liquid(cfg)
        assert tune_p.converged and tune_p.front_ok
        assert liquid_front_ok(tune_p.result, tune_p.cell, tune_p.prev_cell)
        assert tune_p.residual_Jkg <= 0.0 and tune_p.prev_residual_Jkg > 0.0
        print(
            "SMOKE_AUTOP_OK",
            f"P={tune_p.pressure_bar:.3f}",
            f"f={tune_p.residual_Jkg:.1f}",
            f"f_prev={tune_p.prev_residual_Jkg:.1f}",
        )

        print("SMOKE_OK", describe_outputs(res).splitlines()[0])
        print(
            "SMOKE_3GS_OK",
            f"T_out={res_lo.outputs.T_ref_out:.2f}",
            f"T_mix={res_lo.outputs.T_F3_in:.2f}",
            f"|T-Th|_max={np.max(np.abs(T_ref_p - T_th_p)):.3e}",
        )
        print(
            "SMOKE_ENDS_OK",
            f"n_air_ends={len(T_ends)}",
            f"n_cols={res.geom.n_cols}",
            f"path={len(res.path)}",
            f"ref_L1={ends['E1'][0][1]:.1f}->{ends['E1'][0][2]:.1f}",
        )
        print(
            "SMOKE_F3_OK",
            f"dT_F3={dT_f3:.2f}",
            f"F1=0_Tmix={res0.outputs.T_F3_in:.2f}",
        )
    else:
        main()
