#!/usr/bin/env python3
"""Exemple : échangeur unique 4×20, serpentin R290, mélange F1+F2→F3, cartes + h(T)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np


def _configure_matplotlib(show: bool) -> None:
    """Agg si headless / --no-show ; sinon backend natif (macOS : MacOSX/TkAgg)."""
    if not show or os.environ.get("MPLBACKEND", "").lower() == "agg":
        import matplotlib

        matplotlib.use("Agg")
        return
    # Laisser le backend par défaut (MacOSX sur MacBook, TkAgg sinon)
    if sys.platform == "darwin":
        try:
            import matplotlib

            # Prefer interactive backends on macOS when displaying
            for candidate in ("MacOSX", "TkAgg"):
                try:
                    matplotlib.use(candidate, force=False)
                    break
                except Exception:
                    continue
        except Exception:
            pass


def build_default_config():
    from simulation import (
        AirInput,
        HeatTransferParams,
        RefrigerantInput,
        SimulationConfig,
    )

    return SimulationConfig(
        refrigerant=RefrigerantInput(
            fluid="R290",
            T_in=80.0,
            mass_flow=0.003,
            pressure_Pa=1_600_000.0,
        ),
        air=AirInput(T_F1_in=-10.0, T_F2_in=18.0, V_F1_m3h=30.0, V_F3_m3h=200.0),
        # h / area dérivés de la géométrie ailettes ondulées (défaut)
        heat_transfer=HeatTransferParams(),
    )


def plot_results(result, out_path: Path, show: bool) -> None:
    import matplotlib.pyplot as plt
    from matplotlib import colors
    from simulation import describe_outputs

    geom = result.geom
    o = result.outputs
    fluid = result.fluid

    # Plage opératoire frigorigène pour le diagramme
    T_op_min = min(result.config.refrigerant.T_in, o.T_ref_out)
    T_op_max = max(result.config.refrigerant.T_in, o.T_ref_out)
    margin = max(5.0, 0.25 * (T_op_max - T_op_min + 1e-6))
    T_curve_min = T_op_min - margin - 10.0
    T_curve_max = T_op_max + margin + 10.0
    T_iso, h_iso = fluid.isobar_enthalpy_curve(T_curve_min, T_curve_max)
    h_in = float(np.asarray(fluid.enthalpy(result.config.refrigerant.T_in))) / 1000.0
    h_out = float(np.asarray(fluid.enthalpy(o.T_ref_out))) / 1000.0

    fig = plt.figure(figsize=(14, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.4, 1.0])

    ax_air = fig.add_subplot(gs[0, 0])
    ax_ref = fig.add_subplot(gs[1, 0])
    ax_h = fig.add_subplot(gs[:, 1])

    cmap = plt.cm.coolwarm.copy()
    cmap.set_bad(color="#e8e8e8")

    finite_maps = np.concatenate(
        [
            result.T_air[np.isfinite(result.T_air)],
            result.T_ref[np.isfinite(result.T_ref)],
        ]
    )
    if finite_maps.size == 0:
        vmin, vmax = 0.0, 1.0
    else:
        vmin, vmax = float(finite_maps.min()), float(finite_maps.max())
        if abs(vmax - vmin) < 1e-9:
            vmax = vmin + 1.0
    shared_norm = colors.Normalize(vmin=vmin, vmax=vmax)

    def _panel(ax, data, title):
        im = ax.imshow(
            data,
            aspect="auto",
            origin="upper",
            cmap=cmap,
            norm=shared_norm,
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel("Colonnes (E1 unique 4×20)")
        ax.set_ylabel("Lignes (1 en haut)")
        ax.set_yticks(range(geom.n_rows))
        ax.set_yticklabels([f"L{j+1}" for j in range(geom.n_rows)])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="°C")

    _panel(ax_air, result.T_air, "Carte air (°C) — F3↑ (mélange F1+F2 amont)")
    _panel(ax_ref, result.T_ref, "Carte frigorigène (°C) — serpentin")

    # Diagramme enthalpique isobare
    ax_h.plot(h_iso, T_iso, color="#1f4e79", lw=2.0, label=f"Isobare P={fluid.pressure_Pa/1e5:.2f} bar")
    # Zone opératoire
    T_band = np.linspace(T_op_min, T_op_max, 50)
    h_band = np.asarray(fluid.enthalpy(T_band), dtype=float) / 1000.0
    ax_h.fill_betweenx(
        T_band,
        h_band.min() - 5,
        h_band.max() + 5,
        color="#f4a261",
        alpha=0.25,
        label="Plage opératoire",
    )
    ax_h.plot([h_in, h_out], [result.config.refrigerant.T_in, o.T_ref_out], "o-", color="#e76f51", lw=2, label="Entrée → sortie")
    sat = fluid.saturation_temperatures()
    if sat is not None:
        t_l, t_v = sat
        ax_h.axhline(t_l, color="#2a9d8f", ls=":", lw=1.2, label=f"Tsat≈{t_l:.1f} °C")
        if abs(t_v - t_l) > 0.05:
            ax_h.axhline(t_v, color="#2a9d8f", ls="--", lw=1.0)

    ax_h.set_xlabel("Enthalpie h [kJ/kg]")
    ax_h.set_ylabel("Température [°C]")
    ax_h.set_title(f"Diagramme enthalpique — {fluid.label} ({fluid.backend})")
    ax_h.grid(True, alpha=0.3)
    ax_h.legend(loc="best", fontsize=8)

    fig.suptitle(
        "Simulation Échangeur unique — E1 4×20\n" + describe_outputs(result).replace("\n", " | "),
        fontsize=10,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    print(f"Figure enregistrée : {out_path.resolve()}")
    if show:
        plt.show()
    else:
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Simulation échangeur (exemple)")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="N'ouvre pas la fenêtre (sauvegarde PNG uniquement, backend Agg)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("figures/simulation_echangeur_unique.png"),
        help="Chemin de la figure PNG",
    )
    args = parser.parse_args(argv)
    show = not args.no_show and not os.environ.get("SIM_HEADLESS")

    _configure_matplotlib(show=show)

    from simulation import describe_outputs, format_map, solve

    config = build_default_config()
    result = solve(config)

    print(describe_outputs(result))
    print()
    print(format_map(result.T_air, "Air"))
    print()
    print(format_map(result.T_ref, "Frigorigène"))

    plot_results(result, args.out, show=show)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
