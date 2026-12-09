"""
Simulation 2D d'un échangeur unique à tubes ailettés (régime permanent).

Disposition : E1 unique 4×20 (ex-E1 4×16 allongé de l'ancienne largeur E2 = 4).

Frigorigène : serpentin type E1 — entrée haut-gauche, snake, sortie bas-gauche ;
fluide choisi dans une liste (défaut R290), pression de circuit configurable,
propriétés via CoolProp (table de secours sinon).

Air : F1 et F2 se mélangent en F3 (deux Tin) ; F3 bas→haut dans l'échangeur.
F1 ne traverse plus de second bloc.

Pilotage via ``SimulationConfig`` / ``config_from_dict``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.optimize import brentq
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

E1 = 1
Cell = Tuple[int, int, int]  # (exchanger_id, col_local, row)


# ---------------------------------------------------------------------------
# Fluides frigorigènes
# ---------------------------------------------------------------------------

# Clé utilisateur → nom CoolProp
FLUID_CHOICES: Dict[str, str] = {
    "R290": "Propane",
    "propane": "Propane",
    "R134a": "R134a",
    "R32": "R32",
    "R410A": "R410A",
    "R1234yf": "R1234yf",
    "R600a": "Isobutane",
}

DEFAULT_FLUID = "R290"

# Tables de secours : cp approx [J/(kg·K)] et h = cp*(T-T_ref) à P~typique
_FALLBACK_CP: Dict[str, float] = {
    "Propane": 1700.0,
    "R134a": 1400.0,
    "R32": 1800.0,
    "R410A": 1600.0,
    "R1234yf": 1300.0,
    "Isobutane": 1650.0,
}


def _coolprop_available() -> bool:
    try:
        import CoolProp  # noqa: F401

        return True
    except ImportError:
        return False


def resolve_fluid_name(spec: str) -> str:
    key = spec.strip()
    if key in FLUID_CHOICES:
        return FLUID_CHOICES[key]
    # accepter directement un nom CoolProp
    upper = key.upper()
    for k, v in FLUID_CHOICES.items():
        if k.upper() == upper or v.upper() == upper:
            return v
    raise KeyError(
        f"Fluide inconnu '{spec}'. Choisir parmi : {', '.join(sorted(set(FLUID_CHOICES)))}"
    )


@dataclass
class FluidState:
    """Propriétés du fluide à la pression de circuit."""

    label: str
    coolprop_name: str
    pressure_Pa: float
    backend: str  # "CoolProp" | "fallback"
    cp: float  # J/(kg·K) effectif autour de T_ref

    def saturation_enthalpies(self) -> Optional[Tuple[float, float]]:
        """(h_f, h_g) [J/kg] à P circuit, si diphasique possible."""
        if self.backend != "CoolProp":
            return None
        try:
            from CoolProp.CoolProp import PropsSI

            h_f = float(PropsSI("H", "P", self.pressure_Pa, "Q", 0, self.coolprop_name))
            h_g = float(PropsSI("H", "P", self.pressure_Pa, "Q", 1, self.coolprop_name))
            return h_f, h_g
        except Exception:
            return None

    def enthalpy_from_quality(self, Q: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Enthalpie massique h(Q) [J/kg] à P circuit (état saturé / diphasique)."""
        q = np.asarray(Q, dtype=float)
        if self.backend == "CoolProp":
            from CoolProp.CoolProp import PropsSI

            def one(qi: float) -> float:
                qi = float(np.clip(qi, 0.0, 1.0))
                return float(
                    PropsSI("H", "P", self.pressure_Pa, "Q", qi, self.coolprop_name)
                )

            if q.ndim == 0:
                return one(float(q))
            return np.vectorize(one)(q)
        sat = self.saturation_enthalpies()
        if sat is None:
            # fallback : pas de latent heat
            href = 200_000.0
            out = href + self.cp * 50.0
            return float(out) if q.ndim == 0 else np.full_like(q, out, dtype=float)
        h_f, h_g = sat
        out = h_f + q * (h_g - h_f)
        return float(out) if out.ndim == 0 else out

    def enthalpy(self, T_C: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Enthalpie massique h(T) [J/kg] à pression de circuit (phases mono uniquement).

        Attention : à T = Tsat, (T, P) ne fixe pas l'état diphasique — CoolProp
        ``H(T,P)`` saute de h_g à h_f de part et d'autre de Tsat. Pour un parcours
        continu (condensation / évaporation), utiliser le bilan énergétique ou
        ``enthalpy_from_quality``.
        """
        T = np.asarray(T_C, dtype=float)
        sat = self.saturation_temperatures()
        if self.backend == "CoolProp":
            from CoolProp.CoolProp import PropsSI

            t_eps = 1e-3  # °C — éviter la singularité exacte T=Tsat

            def one(t: float) -> float:
                if sat is not None:
                    t_l, t_v = sat
                    # Sur le palier : ne pas appeler H(T,P) (ill-posé) → milieu de titre
                    if t_l - t_eps <= t <= t_v + t_eps:
                        return float(self.enthalpy_from_quality(0.5))
                return float(
                    PropsSI(
                        "H",
                        "T",
                        t + 273.15,
                        "P",
                        self.pressure_Pa,
                        self.coolprop_name,
                    )
                )

            if T.ndim == 0:
                return one(float(T))
            return np.vectorize(one)(T)
        # fallback linéaire
        href = 200_000.0
        out = href + self.cp * T
        return float(out) if out.ndim == 0 else out

    def saturation_temperatures(self) -> Optional[Tuple[float, float]]:
        """(T_sat liquide, T_sat vapeur) [°C] à P circuit, si diphasique possible."""
        if self.backend != "CoolProp":
            return None
        try:
            from CoolProp.CoolProp import PropsSI

            t_l = PropsSI("T", "P", self.pressure_Pa, "Q", 0, self.coolprop_name) - 273.15
            t_v = PropsSI("T", "P", self.pressure_Pa, "Q", 1, self.coolprop_name) - 273.15
            return float(t_l), float(t_v)
        except Exception:
            return None

    def quality_from_enthalpy(self, h_Jkg: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Titre massique Q ∈ [0, 1] si h ∈ [h_f, h_g] ; sinon <0 (liq) ou >1 (vap)."""
        h = np.asarray(h_Jkg, dtype=float)
        sat_h = self.saturation_enthalpies()
        if sat_h is None:
            out = np.full_like(h, 0.5, dtype=float)
            return float(out) if out.ndim == 0 else out
        h_f, h_g = sat_h
        dh = max(h_g - h_f, 1e-9)
        out = (h - h_f) / dh
        return float(out) if out.ndim == 0 else out

    def temperature_from_enthalpy(
        self, h_Jkg: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """T(h, P) [°C] : vapeur / palier Tsat (diphasique) / liquide.

        Sur le dôme (h_f ≤ h ≤ h_g) on impose T = Tsat — contrairement à un
        modèle cp-only qui ferait T ≠ Tsat pendant le changement de phase.
        """
        h = np.asarray(h_Jkg, dtype=float)
        sat = self.saturation_temperatures()
        sat_h = self.saturation_enthalpies()
        href = 200_000.0

        if sat is None or sat_h is None or self.backend != "CoolProp":
            out = (h - href) / max(self.cp, 1e-9)
            return float(out) if out.ndim == 0 else out

        from CoolProp.CoolProp import PropsSI

        h_f, h_g = sat_h
        tsat = 0.5 * (sat[0] + sat[1])
        # Marge numérique pour rester sur le palier aux bornes saturées
        eps_h = max(1e-3, 1e-9 * max(abs(h_f), abs(h_g), 1.0))

        def one(hi: float) -> float:
            if h_f - eps_h <= hi <= h_g + eps_h:
                return tsat
            try:
                return float(
                    PropsSI(
                        "T",
                        "P",
                        self.pressure_Pa,
                        "H",
                        float(hi),
                        self.coolprop_name,
                    )
                    - 273.15
                )
            except Exception:
                # Secours local : extrapolation cp autour du dôme
                if hi > h_g:
                    return tsat + (hi - h_g) / max(self.cp, 1e-9)
                return tsat + (hi - h_f) / max(self.cp, 1e-9)

        if h.ndim == 0:
            return one(float(h))
        return np.vectorize(one)(h)

    def density_from_enthalpy(self, h_Jkg: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Masse volumique ρ(P,h) [kg/m³] : vapeur / homogène diphasique / liquide.

        Diphasique : modèle homogène ``1/ρ = x/ρ_g + (1−x)/ρ_f`` (équivalent
        CoolProp ``D(P,H)`` sur le dôme).
        """
        h = np.asarray(h_Jkg, dtype=float)
        sat_h = self.saturation_enthalpies()

        if self.backend != "CoolProp":
            out = np.full_like(h, RHO_REF_FALLBACK, dtype=float)
            return float(out) if out.ndim == 0 else out

        from CoolProp.CoolProp import PropsSI

        if sat_h is None:
            def one_mono(hi: float) -> float:
                try:
                    return float(
                        PropsSI(
                            "D",
                            "P",
                            self.pressure_Pa,
                            "H",
                            float(hi),
                            self.coolprop_name,
                        )
                    )
                except Exception:
                    return RHO_REF_FALLBACK

            if h.ndim == 0:
                return one_mono(float(h))
            return np.vectorize(one_mono)(h)

        h_f, h_g = sat_h
        try:
            rho_f = float(
                PropsSI("D", "P", self.pressure_Pa, "Q", 0, self.coolprop_name)
            )
            rho_g = float(
                PropsSI("D", "P", self.pressure_Pa, "Q", 1, self.coolprop_name)
            )
        except Exception:
            out = np.full_like(h, RHO_REF_FALLBACK, dtype=float)
            return float(out) if out.ndim == 0 else out

        eps_h = max(1e-3, 1e-9 * max(abs(h_f), abs(h_g), 1.0))

        def one(hi: float) -> float:
            if h_f - eps_h <= hi <= h_g + eps_h:
                x = float(np.clip((hi - h_f) / max(h_g - h_f, 1e-9), 0.0, 1.0))
                return 1.0 / (x / max(rho_g, 1e-9) + (1.0 - x) / max(rho_f, 1e-9))
            try:
                return float(
                    PropsSI(
                        "D",
                        "P",
                        self.pressure_Pa,
                        "H",
                        float(hi),
                        self.coolprop_name,
                    )
                )
            except Exception:
                return rho_g if hi > h_g else rho_f

        if h.ndim == 0:
            return one(float(h))
        return np.vectorize(one)(h)

    def transport_from_enthalpy(self, h_Jkg: float) -> Tuple[float, float, float]:
        """(μ [Pa·s], k [W/(m·K)], Pr) à (P,h) — McAdams en diphasique."""
        if self.backend != "CoolProp":
            return MU_REF_FALLBACK, K_REF_FALLBACK, PR_REF_FALLBACK
        from CoolProp.CoolProp import PropsSI

        sat_h = self.saturation_enthalpies()
        h = float(h_Jkg)

        def _props_QH(Q: Optional[float] = None, H: Optional[float] = None) -> Tuple[float, float, float]:
            if Q is not None:
                args = ("P", self.pressure_Pa, "Q", float(Q), self.coolprop_name)
            else:
                args = ("P", self.pressure_Pa, "H", float(H), self.coolprop_name)
            mu = float(PropsSI("V", *args))
            k = float(PropsSI("L", *args))
            try:
                cp = float(PropsSI("Cpmass", *args))
                Pr = max(cp * mu / max(k, 1e-12), 1e-6)
            except Exception:
                Pr = PR_REF_FALLBACK
            return mu, k, Pr

        try:
            if sat_h is not None:
                h_f, h_g = sat_h
                eps_h = max(1e-3, 1e-9 * max(abs(h_f), abs(h_g), 1.0))
                if h_f - eps_h <= h <= h_g + eps_h:
                    x = float(np.clip((h - h_f) / max(h_g - h_f, 1e-9), 0.0, 1.0))
                    mu_f, k_f, Pr_f = _props_QH(Q=0.0)
                    mu_g, k_g, Pr_g = _props_QH(Q=1.0)
                    # McAdams : 1/μ = x/μ_g + (1−x)/μ_f
                    mu = 1.0 / (x / max(mu_g, 1e-12) + (1.0 - x) / max(mu_f, 1e-12))
                    k = x * k_g + (1.0 - x) * k_f
                    Pr = x * Pr_g + (1.0 - x) * Pr_f
                    return float(mu), float(k), float(max(Pr, 1e-6))
            return _props_QH(H=h)
        except Exception:
            return MU_REF_FALLBACK, K_REF_FALLBACK, PR_REF_FALLBACK

    def isobar_enthalpy_curve(
        self, T_min_C: float, T_max_C: float, n: int = 200
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Courbe h(T) isobare continue : liquide → (palier Q) → vapeur."""
        sat = self.saturation_temperatures()
        sat_h = self.saturation_enthalpies()
        if sat is None or sat_h is None or T_max_C <= T_min_C:
            T = np.linspace(T_min_C, T_max_C, n)
            h = np.asarray(self.enthalpy(T), dtype=float)
            return T, h / 1000.0

        t_l, t_v = sat
        h_f, h_g = sat_h
        t_lo = min(t_l, t_v)
        t_hi = max(t_l, t_v)
        # Répartition des points : branches + palier diphasique à Tsat
        n_tp = max(20, n // 5)
        n_rest = max(n - n_tp, 4)
        span_below = max(0.0, t_lo - T_min_C)
        span_above = max(0.0, T_max_C - t_hi)
        span_tot = span_below + span_above
        if span_tot < 1e-12:
            n_below, n_above = n_rest // 2, n_rest - n_rest // 2
        else:
            n_below = int(round(n_rest * span_below / span_tot))
            n_above = n_rest - n_below
        parts_T: List[np.ndarray] = []
        parts_h: List[np.ndarray] = []
        if n_below > 0 and T_min_C < t_lo:
            T_liq = np.linspace(T_min_C, t_lo, n_below, endpoint=False)
            parts_T.append(T_liq)
            parts_h.append(np.asarray(self.enthalpy(T_liq), dtype=float))
        # Palier isotherme diphasique : h_f → h_g à Tsat (courbe isobare continue)
        Q = np.linspace(0.0, 1.0, n_tp)
        parts_T.append(np.full(n_tp, 0.5 * (t_l + t_v)))
        parts_h.append(np.asarray(self.enthalpy_from_quality(Q), dtype=float))
        if n_above > 0 and T_max_C > t_hi:
            T_vap = np.linspace(t_hi, T_max_C, n_above, endpoint=True)
            # éviter le point exact Tsat déjà couvert
            if abs(T_vap[0] - t_hi) < 1e-9 and len(T_vap) > 1:
                T_vap = T_vap[1:]
            if T_vap.size:
                parts_T.append(T_vap)
                parts_h.append(np.asarray(self.enthalpy(T_vap), dtype=float))
        T = np.concatenate(parts_T)
        h = np.concatenate(parts_h)
        # Ordonner pour un tracé T croissant (le palier reste à Tsat)
        order = np.argsort(T, kind="mergesort")
        return T[order], h[order] / 1000.0


def make_fluid_state(
    fluid: str = DEFAULT_FLUID,
    pressure_Pa: float = 1_600_000.0,
    T_ref_C: float = 80.0,
) -> FluidState:
    """Construit l'état fluide (CoolProp prioritaire, sinon table)."""
    name = resolve_fluid_name(fluid)
    label = fluid.strip() if fluid.strip() in FLUID_CHOICES else name

    if _coolprop_available():
        from CoolProp.CoolProp import PropsSI

        try:
            cp = float(PropsSI("Cpmass", "T", T_ref_C + 273.15, "P", pressure_Pa, name))
            return FluidState(
                label=label,
                coolprop_name=name,
                pressure_Pa=pressure_Pa,
                backend="CoolProp",
                cp=cp,
            )
        except Exception:
            pass

    cp = _FALLBACK_CP.get(name, 1500.0)
    return FluidState(
        label=label,
        coolprop_name=name,
        pressure_Pa=pressure_Pa,
        backend="fallback",
        cp=cp,
    )


def list_fluids() -> List[str]:
    """Liste des identifiants fluides proposés à l'utilisateur."""
    return sorted({k for k in FLUID_CHOICES if k.startswith("R") or k == "propane"})


# ---------------------------------------------------------------------------
# Géométrie & serpentin
# ---------------------------------------------------------------------------


@dataclass
class Geometry:
    n_rows: int = 4
    n_cols: int = 20
    """Échangeur unique : 4 lignes × 20 colonnes (ex-E1 16 + ex-E2 4)."""

    @property
    def e1_cols(self) -> int:
        return self.n_cols

    @property
    def e2_cols(self) -> int:
        return 0

    @property
    def gap_cols(self) -> int:
        return 0

    @property
    def total_plot_cols(self) -> int:
        return self.n_cols

    def to_global(self, cell: Cell) -> Tuple[int, int]:
        _, col, row = cell
        return col, row


def build_refrigerant_serpentine(geom: Geometry) -> List[Cell]:
    """Serpentin type E1 : entrée haut-gauche → snake → sortie bas-gauche."""
    if geom.n_rows != 4:
        raise ValueError("Le serpentin documenté est défini pour exactement 4 lignes")
    path: List[Cell] = []
    n = geom.n_cols
    for c in range(n):
        path.append((E1, c, 0))
    for c in range(n - 1, -1, -1):
        path.append((E1, c, 1))
    for c in range(n):
        path.append((E1, c, 2))
    for c in range(n - 1, -1, -1):
        path.append((E1, c, 3))
    return path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class RefrigerantInput:
    fluid: str = DEFAULT_FLUID
    T_in: float = 80.0
    """Température d'entrée [°C]."""
    mass_flow: float = 0.003
    """Débit massique [kg/s]."""
    pressure_Pa: float = 1_600_000.0
    """Pression du circuit frigorigène [Pa] (uniforme)."""


# Air : conversion débit volumique → débit-capacité
# C [W/K] = ρ · (V̇_m3h / 3600) · cp_air
RHO_AIR_DEFAULT = 1.2  # kg/m³
CP_AIR_DEFAULT = 1005.0  # J/(kg·K)
V_F1_M3H_DEFAULT = 30.0  # m³/h
V_F3_M3H_DEFAULT = 200.0  # m³/h (contrôlé utilisateur ; F2 = F3 − F1)
V_F2_M3H_DEFAULT = V_F3_M3H_DEFAULT - V_F1_M3H_DEFAULT  # legacy / info


def capacity_from_volume_m3h(
    V_m3h: float,
    rho: float = RHO_AIR_DEFAULT,
    cp: float = CP_AIR_DEFAULT,
) -> float:
    """C [W/K] = ρ · (V̇ [m³/h] / 3600) · cp_air."""
    return float(rho) * (float(V_m3h) / 3600.0) * float(cp)


def volume_m3h_from_capacity(
    C_WK: float,
    rho: float = RHO_AIR_DEFAULT,
    cp: float = CP_AIR_DEFAULT,
) -> float:
    """Inverse : V̇ [m³/h] = C · 3600 / (ρ · cp)."""
    return float(C_WK) * 3600.0 / (float(rho) * float(cp))


@dataclass
class AirInput:
    T_F1_in: float = -10.0
    T_F2_in: float = 18.0
    V_F1_m3h: float = V_F1_M3H_DEFAULT
    """Débit volumique air F1 [m³/h] (branche froide mélange → F3 ; pas de traversée échangeur)."""
    V_F3_m3h: float = V_F3_M3H_DEFAULT
    """Débit volumique air F3 [m³/h] (traverse l'échangeur unique, bas→haut)."""
    rho_air: float = RHO_AIR_DEFAULT
    """Masse volumique air [kg/m³] pour C = ρ·V̇·cp."""
    cp_air: float = CP_AIR_DEFAULT
    """Capacité thermique massique air [J/(kg·K)]."""

    def __post_init__(self) -> None:
        if self.V_F1_m3h < 0:
            raise ValueError("air.V_F1_m3h >= 0 requis (0 = ventilation coupée)")
        if self.V_F3_m3h <= 0:
            raise ValueError("air.V_F3_m3h > 0 requis")
        if self.V_F3_m3h <= self.V_F1_m3h:
            raise ValueError("air.V_F3_m3h doit être > air.V_F1_m3h (F2 = F3 − F1 ≥ 0)")
        if self.rho_air <= 0 or self.cp_air <= 0:
            raise ValueError("air.rho_air > 0 et air.cp_air > 0 requis")

    @property
    def V_F2_m3h(self) -> float:
        """Débit volumique F2 [m³/h] dérivé : F3 − F1."""
        return float(self.V_F3_m3h) - float(self.V_F1_m3h)

    @property
    def C_F1(self) -> float:
        """Débit-capacité F1 [W/K] dérivé : ρ · (V̇_F1/3600) · cp."""
        return capacity_from_volume_m3h(self.V_F1_m3h, self.rho_air, self.cp_air)

    @property
    def C_F2(self) -> float:
        """Débit-capacité F2 [W/K] dérivé : ρ · (V̇_F2/3600) · cp."""
        return capacity_from_volume_m3h(self.V_F2_m3h, self.rho_air, self.cp_air)

    @property
    def C_F3(self) -> float:
        """Débit-capacité F3 [W/K] dérivé : ρ · (V̇_F3/3600) · cp."""
        return capacity_from_volume_m3h(self.V_F3_m3h, self.rho_air, self.cp_air)


# ---------------------------------------------------------------------------
# Géométrie ailettes ondulées → h air + surface développée par cellule
# ---------------------------------------------------------------------------

# Cellule modèle : 2 cm (axe air) × 4 cm (largeur) ; profondeur échangeur 8 cm
CELL_HEIGHT_M = 0.02  # axe air
CELL_WIDTH_M = 0.04
EXCHANGER_DEPTH_M = 0.08  # profondeur 3D (longueur tubes / empilement ailettes)
TUBE_PITCH_M = 0.02
FIN_PITCH_M = 0.002
FIN_THICKNESS_M = 0.0001
TUBE_OD_M = 0.005  # Ø extérieur tube (hypothèse documentée)
TUBE_WALL_M = 0.0005  # épaisseur paroi tube (hypothèse) → D_i = D_o − 2 e
# Ondulation : amplitude ~0.4 mm, facteur d'aire développée dans [1.1, 1.3]
CORRUGATION_AMPLITUDE_M = 0.0004
CORRUGATION_AREA_FACTOR = 1.20
# Majoration h côté air (ailettes ondulées / Kays–London compact)
CORRUGATION_HT_FACTOR = 1.45
# Côté tube : contact / séjour — plus lent → plus d'échange (facteur sur ha_tube)
REF_CONTACT_EXPONENT = 0.5
REF_CONTACT_FACTOR_MIN = 0.35
REF_CONTACT_FACTOR_MAX = 3.0
# Secours mono-phasique si CoolProp absent
RHO_REF_FALLBACK = 40.0  # kg/m³
MU_REF_FALLBACK = 1.2e-5  # Pa·s
K_REF_FALLBACK = 0.025  # W/(m·K)
PR_REF_FALLBACK = 0.8

# Propriétés air (ordre 0–20 °C) pour corrélation convective
K_AIR = 0.0257  # W/(m·K)
MU_AIR = 1.8e-5  # Pa·s
PR_AIR = 0.71


@dataclass
class FinGeometry:
    """Géométrie ailette / tube pour le calcul h et area côté air."""

    cell_height_m: float = CELL_HEIGHT_M
    cell_width_m: float = CELL_WIDTH_M
    depth_m: float = EXCHANGER_DEPTH_M
    """Profondeur échangeur [m] (axe tubes / empilement ailettes) — défaut 8 cm."""
    tube_pitch_m: float = TUBE_PITCH_M
    fin_pitch_m: float = FIN_PITCH_M
    fin_thickness_m: float = FIN_THICKNESS_M
    tube_od_m: float = TUBE_OD_M
    tube_wall_m: float = TUBE_WALL_M
    corrugation_amplitude_m: float = CORRUGATION_AMPLITUDE_M
    corrugation_area_factor: float = CORRUGATION_AREA_FACTOR
    corrugation_ht_factor: float = CORRUGATION_HT_FACTOR

    def __post_init__(self) -> None:
        if self.cell_height_m <= 0 or self.cell_width_m <= 0:
            raise ValueError("dimensions cellule > 0 requises")
        if self.depth_m <= 0:
            raise ValueError("depth_m > 0 requis (profondeur échangeur)")
        if self.fin_pitch_m <= self.fin_thickness_m:
            raise ValueError("fin_pitch doit être > fin_thickness")
        if not (1.05 <= self.corrugation_area_factor <= 1.4):
            raise ValueError("corrugation_area_factor typiquement dans [1.1, 1.3]")
        if self.tube_od_m <= 0 or self.tube_od_m >= self.tube_pitch_m:
            raise ValueError("0 < tube_od < tube_pitch requis")
        if self.tube_wall_m <= 0 or 2.0 * self.tube_wall_m >= self.tube_od_m:
            raise ValueError("0 < 2·tube_wall < tube_od requis")

    @property
    def n_fins(self) -> float:
        """n_fins ≈ profondeur / pas d'ailette (empilement selon l'axe tubes)."""
        return self.depth_m / self.fin_pitch_m

    @property
    def n_tubes(self) -> float:
        """Nombre de tubes par cellule (largeur / pas de tube)."""
        return self.cell_width_m / self.tube_pitch_m

    @property
    def tube_id_m(self) -> float:
        """Ø intérieur tube [m]."""
        return max(self.tube_od_m - 2.0 * self.tube_wall_m, 1e-6)

    @property
    def tube_inner_area_m2(self) -> float:
        """Section intérieure d'un tube [m²]."""
        return math.pi * self.tube_id_m**2 / 4.0

    @property
    def tube_inner_surface_per_cell_m2(self) -> float:
        """Surface intérieure d'échange par cellule (1 tube × L=depth) [m²]."""
        return math.pi * self.tube_id_m * self.depth_m

    @property
    def fin_spacing_m(self) -> float:
        return self.fin_pitch_m - self.fin_thickness_m

    @property
    def hydraulic_diameter_m(self) -> float:
        """D_h ≈ 2·s pour canaux entre tôles (compact)."""
        return 2.0 * self.fin_spacing_m


@dataclass
class AirSideHTResult:
    h: float
    """Coefficient de convection côté air [W/(m²·K)]."""
    area: float
    """Surface développée par cellule [m²] (ailettes + base tube)."""
    A_fins: float
    A_tube: float
    n_fins: float
    Re: float
    Nu: float
    U_max: float
    D_h: float
    assumptions: str


def developed_area_per_cell(geom: FinGeometry) -> Tuple[float, float, float]:
    """
    Surface développée par cellule : ailettes ondulées + base tube (3D).

    - n_fins ≈ depth / p_f (empilement selon l'axe tubes = profondeur)
    - Aire projetée 2 faces : 2 · (W·H − n_tubes·π·D_o²/4) · n_fins
      (face ailette = largeur × hauteur axe air ; profondeur via n_fins)
    - A_fins = A_proj · f_corr (ondulation, f≈1.1–1.3)
    - A_tube = n_tubes · π · D_o · depth · (s / p_f)
    """
    n_f = geom.n_fins
    n_t = geom.n_tubes
    hole = n_t * math.pi * geom.tube_od_m**2 / 4.0
    A_one_fin_both_sides = 2.0 * max(
        geom.cell_width_m * geom.cell_height_m - hole, 0.0
    )
    A_fins_proj = n_f * A_one_fin_both_sides
    A_fins = A_fins_proj * geom.corrugation_area_factor
    A_tube = (
        n_t
        * math.pi
        * geom.tube_od_m
        * geom.depth_m
        * (geom.fin_spacing_m / geom.fin_pitch_m)
    )
    return A_fins + A_tube, A_fins, A_tube


def free_flow_area_per_cell(geom: FinGeometry) -> float:
    """Section de passage min. par cellule (face frontale W×depth × porosité ailettes)."""
    W_eff = max(geom.cell_width_m - geom.n_tubes * geom.tube_od_m, 1e-9)
    # Face frontale air : largeur utile × profondeur ; porosité s/p_f
    return W_eff * geom.depth_m * (geom.fin_spacing_m / geom.fin_pitch_m)


def air_side_ht_from_geometry(
    geom: FinGeometry | None = None,
    V_m3h: float = V_F1_M3H_DEFAULT,
    n_cols_face: int = 4,
    rho: float = RHO_AIR_DEFAULT,
) -> AirSideHTResult:
    """
    h et area côté air à partir de la géométrie (tôles ondulées).

    Convection : type Dittus–Boelter / compact, majoré pour ondulation
    (esprit Kays–London wavy) :
        Nu = 0.023 · Re_Dh^0.8 · Pr^0.4 · η_corr
        h  = Nu · k_air / D_h
    Vitesse : U = V̇ / (n_cols · A_ff_cell), V̇ en m³/s sur la face
    (face F3 / échangeur unique). Profondeur 8 cm dans A_ff et area.
    """
    geom = geom or FinGeometry()
    A_tot, A_fins, A_tube = developed_area_per_cell(geom)
    A_ff = free_flow_area_per_cell(geom) * max(int(n_cols_face), 1)
    V_m3s = float(V_m3h) / 3600.0
    U = V_m3s / max(A_ff, 1e-12)
    D_h = geom.hydraulic_diameter_m
    Re = rho * U * D_h / MU_AIR
    Re_eff = max(Re, 1.0)
    # Dittus–Boelter (chauffage fluide) × facteur ondulation compact
    Nu_db = 0.023 * (Re_eff**0.8) * (PR_AIR**0.4)
    Nu = Nu_db * geom.corrugation_ht_factor
    h = Nu * K_AIR / D_h
    assumptions = (
        f"Cellule {geom.cell_height_m*100:.0f}×{geom.cell_width_m*100:.0f} cm "
        f"(H air × largeur), profondeur={geom.depth_m*100:.0f} cm; "
        f"S_t={geom.tube_pitch_m*1e3:.0f} mm; "
        f"p_f={geom.fin_pitch_m*1e3:.1f} mm; t_f={geom.fin_thickness_m*1e3:.2f} mm; "
        f"D_o={geom.tube_od_m*1e3:.1f} mm (hyp.); "
        f"ondulation a≈{geom.corrugation_amplitude_m*1e3:.2f} mm, "
        f"f_aire={geom.corrugation_area_factor:.2f}, η_h={geom.corrugation_ht_factor:.2f}; "
        f"Nu=0.023 Re^0.8 Pr^0.4·η_h; U via V̇={V_m3h:.1f} m³/h sur {n_cols_face} cols"
    )
    return AirSideHTResult(
        h=float(h),
        area=float(A_tot),
        A_fins=float(A_fins),
        A_tube=float(A_tube),
        n_fins=float(geom.n_fins),
        Re=float(Re),
        Nu=float(Nu),
        U_max=float(U),
        D_h=float(D_h),
        assumptions=assumptions,
    )


@dataclass
class RefrigerantSideCellResult:
    """Vitesse / séjour / h tube et ha effectif pour une cellule du serpentin."""

    rho: float
    """ρ(P,h) [kg/m³]."""
    u: float
    """Vitesse moyenne tube u = ṁ/(ρ A_i) [m/s]."""
    tau: float
    """Temps de séjour / contact τ = L_cell/u [s]."""
    h_i: float
    """Coefficient de convection côté frigorigène [W/(m²·K)]."""
    ha_ref: float
    """Conductance tube h_i·A_i [W/K] (avant facteur de contact)."""
    contact_factor: float
    """Facteur séjour (>1 si plus lent que la référence vapeur)."""
    ha_eff: float
    """Conductance cellule effective [W/K] : série air + tube×contact."""
    Re: float
    Nu: float
    phase: str
    """\"vapor\" | \"two-phase\" | \"liquid\" | \"unknown\"."""


def refrigerant_phase_label(fluid: FluidState, h_Jkg: float) -> str:
    sat_h = fluid.saturation_enthalpies()
    if sat_h is None:
        return "unknown"
    h_f, h_g = sat_h
    eps_h = max(1e-3, 1e-9 * max(abs(h_f), abs(h_g), 1.0))
    h = float(h_Jkg)
    if h > h_g + eps_h:
        return "vapor"
    if h < h_f - eps_h:
        return "liquid"
    return "two-phase"


def contact_time_factor(
    tau: float,
    tau_ref: float,
    *,
    exponent: float = REF_CONTACT_EXPONENT,
    f_min: float = REF_CONTACT_FACTOR_MIN,
    f_max: float = REF_CONTACT_FACTOR_MAX,
) -> float:
    """Plus lent (τ ↑) → plus d'échange : f = clip((τ/τ_ref)^n)."""
    ratio = float(tau) / max(float(tau_ref), 1e-12)
    return float(np.clip(ratio**exponent, f_min, f_max))


def combine_air_and_refrigerant_ha(ha_air: float, ha_tube: float) -> float:
    """Série thermique : 1/ha_eff = 1/ha_air + 1/ha_tube (ha_air conservé)."""
    if ha_air <= 0.0:
        return 0.0
    if ha_tube <= 0.0:
        return 0.0
    return float(1.0 / (1.0 / ha_air + 1.0 / ha_tube))


def refrigerant_side_cell(
    fluid: FluidState,
    h_Jkg: float,
    m_dot: float,
    ha_air: float,
    fin: FinGeometry,
    *,
    tau_ref: float,
) -> RefrigerantSideCellResult:
    """ρ(P,h) → u → τ → h_i → ha_eff (air ha en série, contact amplifie le tube).

    ṁ constant ; A_i et L_cell = profondeur tube (axe ailettes).
    """
    m_dot = max(float(m_dot), 1e-12)
    rho = max(float(fluid.density_from_enthalpy(h_Jkg)), 1e-9)
    A_c = max(fin.tube_inner_area_m2, 1e-12)
    L = max(fin.depth_m, 1e-12)
    A_i = max(fin.tube_inner_surface_per_cell_m2, 1e-12)
    D_i = max(fin.tube_id_m, 1e-6)

    u = m_dot / (rho * A_c)
    tau = L / max(u, 1e-12)
    mu, k, Pr = fluid.transport_from_enthalpy(h_Jkg)
    Re = rho * u * D_i / max(mu, 1e-12)
    Re_eff = max(Re, 1.0)
    # Refroidissement du fluide dans le tube (n=0.3)
    Nu = 0.023 * (Re_eff**0.8) * (max(Pr, 1e-6) ** 0.3)
    h_i = Nu * k / D_i
    ha_ref = h_i * A_i
    f_c = contact_time_factor(tau, tau_ref)
    ha_tube = ha_ref * f_c
    ha_eff = combine_air_and_refrigerant_ha(ha_air, ha_tube)
    return RefrigerantSideCellResult(
        rho=float(rho),
        u=float(u),
        tau=float(tau),
        h_i=float(h_i),
        ha_ref=float(ha_ref),
        contact_factor=float(f_c),
        ha_eff=float(ha_eff),
        Re=float(Re),
        Nu=float(Nu),
        phase=refrigerant_phase_label(fluid, h_Jkg),
    )


def vapor_reference_residence(
    fluid: FluidState, m_dot: float, fin: FinGeometry
) -> float:
    """τ de référence = séjour à densité vapeur saturée (ou ρ fallback)."""
    m_dot = max(float(m_dot), 1e-12)
    A_c = max(fin.tube_inner_area_m2, 1e-12)
    L = max(fin.depth_m, 1e-12)
    rho_v = RHO_REF_FALLBACK
    sat_h = fluid.saturation_enthalpies()
    if sat_h is not None and fluid.backend == "CoolProp":
        try:
            from CoolProp.CoolProp import PropsSI

            rho_v = float(
                PropsSI("D", "P", fluid.pressure_Pa, "Q", 1, fluid.coolprop_name)
            )
        except Exception:
            rho_v = float(fluid.density_from_enthalpy(sat_h[1]))
    elif sat_h is not None:
        rho_v = float(fluid.density_from_enthalpy(sat_h[1]))
    u_v = m_dot / (max(rho_v, 1e-9) * A_c)
    return L / max(u_v, 1e-12)


def default_heat_transfer_params(
    V_m3h: float = V_F3_M3H_DEFAULT,
    n_cols_face: int = 20,
) -> "HeatTransferParams":
    ht = air_side_ht_from_geometry(V_m3h=V_m3h, n_cols_face=n_cols_face)
    return HeatTransferParams(h=ht.h, area=ht.area, derived=ht)


@dataclass
class HeatTransferParams:
    h: float = 0.0
    area: float = 0.0
    derived: Optional[AirSideHTResult] = field(default=None, repr=False)
    """Résultat géométrique face unique (V̇_F3, n_cols)."""
    derived_e1: Optional[AirSideHTResult] = field(default=None, repr=False)
    """Alias de ``derived`` (compat)."""
    forced_h: bool = False
    """Si True, impose ``h`` (area reste géométrique 3D)."""

    def __post_init__(self) -> None:
        if self.h <= 0 or self.area <= 0:
            d = air_side_ht_from_geometry(
                V_m3h=V_F3_M3H_DEFAULT, n_cols_face=20
            )
            if self.h <= 0:
                self.h = d.h
            if self.area <= 0:
                self.area = d.area
            if self.derived is None:
                self.derived = d
        if self.derived_e1 is None:
            self.derived_e1 = self.derived


@dataclass
class ExchangerConfig:
    n_rows: int
    n_cols: int
    side: str = "unique"


def default_exchanger_configs() -> List[ExchangerConfig]:
    return [ExchangerConfig(n_rows=4, n_cols=20, side="unique")]


@dataclass
class SimulationConfig:
    refrigerant: RefrigerantInput = field(default_factory=RefrigerantInput)
    air: AirInput = field(default_factory=AirInput)
    heat_transfer: HeatTransferParams = field(default_factory=HeatTransferParams)
    geometry: Geometry = field(default_factory=Geometry)
    fin_geometry: FinGeometry = field(default_factory=FinGeometry)
    exchangers: List[ExchangerConfig] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.exchangers:
            self.exchangers = default_exchanger_configs()
        if self.refrigerant.mass_flow <= 0:
            raise ValueError("refrigerant.mass_flow doit être > 0")
        if self.refrigerant.pressure_Pa <= 0:
            raise ValueError("refrigerant.pressure_Pa doit être > 0")
        if self.heat_transfer.h <= 0 or self.heat_transfer.area <= 0:
            raise ValueError("heat_transfer.h > 0 et area > 0 requis")

    def resolved_geometry(self) -> Geometry:
        ex = self.exchangers[0]
        for item in self.exchangers[1:]:
            if item.n_rows != ex.n_rows or item.n_cols != ex.n_cols:
                raise ValueError("un seul échangeur : n_rows/n_cols homogènes requis")
        return Geometry(n_rows=ex.n_rows, n_cols=ex.n_cols)


def _air_volume_from_dict(
    air_d: dict,
    key_v: str,
    key_c: str,
    default_v: float,
    rho: float,
    cp: float,
) -> float:
    """Préfère V̇ [m³/h] ; sinon convertit un C_F legacy [W/K]."""
    if key_v in air_d:
        return float(air_d[key_v])
    if key_c in air_d:
        return volume_m3h_from_capacity(float(air_d[key_c]), rho, cp)
    return default_v


def config_from_dict(data: dict) -> SimulationConfig:
    ref_d = data.get("refrigerant", {})
    air_d = data.get("air", {})
    ht_d = data.get("heat_transfer", {})
    geom_d = data.get("geometry", {})
    fin_d = data.get("fin_geometry", {})
    ex_d = data.get("exchangers")
    exchangers = []
    if ex_d:
        for item in ex_d:
            exchangers.append(
                ExchangerConfig(
                    n_rows=int(item["n_rows"]),
                    n_cols=int(item["n_cols"]),
                    side=str(item["side"]),
                )
            )
    rho = float(air_d.get("rho_air", RHO_AIR_DEFAULT))
    cp = float(air_d.get("cp_air", CP_AIR_DEFAULT))
    V_F1 = _air_volume_from_dict(
        air_d, "V_F1_m3h", "C_F1", V_F1_M3H_DEFAULT, rho, cp
    )
    if "V_F3_m3h" in air_d or "C_F3" in air_d:
        V_F3 = _air_volume_from_dict(
            air_d, "V_F3_m3h", "C_F3", V_F3_M3H_DEFAULT, rho, cp
        )
    else:
        # Legacy : F2 saisi → F3 = F1 + F2
        V_F2_legacy = _air_volume_from_dict(
            air_d, "V_F2_m3h", "C_F2", V_F2_M3H_DEFAULT, rho, cp
        )
        V_F3 = V_F1 + V_F2_legacy
    fin_geom = FinGeometry(
        cell_height_m=float(fin_d.get("cell_height_m", CELL_HEIGHT_M)),
        cell_width_m=float(fin_d.get("cell_width_m", CELL_WIDTH_M)),
        depth_m=float(fin_d.get("depth_m", EXCHANGER_DEPTH_M)),
        tube_pitch_m=float(fin_d.get("tube_pitch_m", TUBE_PITCH_M)),
        fin_pitch_m=float(fin_d.get("fin_pitch_m", FIN_PITCH_M)),
        fin_thickness_m=float(fin_d.get("fin_thickness_m", FIN_THICKNESS_M)),
        tube_od_m=float(fin_d.get("tube_od_m", TUBE_OD_M)),
        corrugation_amplitude_m=float(
            fin_d.get("corrugation_amplitude_m", CORRUGATION_AMPLITUDE_M)
        ),
        corrugation_area_factor=float(
            fin_d.get("corrugation_area_factor", CORRUGATION_AREA_FACTOR)
        ),
        corrugation_ht_factor=float(
            fin_d.get("corrugation_ht_factor", CORRUGATION_HT_FACTOR)
        ),
    )
    n_cols = 20
    n_rows = 4
    if exchangers:
        n_cols = int(exchangers[0].n_cols)
        n_rows = int(exchangers[0].n_rows)
    elif "n_cols" in geom_d:
        n_cols = int(geom_d["n_cols"])
        n_rows = int(geom_d.get("n_rows", 4))
    derived = air_side_ht_from_geometry(
        fin_geom, V_m3h=V_F3, n_cols_face=n_cols, rho=rho
    )
    forced_h = bool(ht_d.get("forced_h", False))
    h_val = float(ht_d["h"]) if "h" in ht_d else derived.h
    area_val = float(ht_d["area"]) if "area" in ht_d else derived.area
    return SimulationConfig(
        refrigerant=RefrigerantInput(
            fluid=str(ref_d.get("fluid", DEFAULT_FLUID)),
            T_in=float(ref_d.get("T_in", 80.0)),
            mass_flow=float(ref_d.get("mass_flow", 0.003)),
            pressure_Pa=float(ref_d.get("pressure_Pa", 1_600_000.0)),
        ),
        air=AirInput(
            T_F1_in=float(air_d.get("T_F1_in", -10.0)),
            T_F2_in=float(air_d.get("T_F2_in", 18.0)),
            V_F1_m3h=V_F1,
            V_F3_m3h=V_F3,
            rho_air=rho,
            cp_air=cp,
        ),
        heat_transfer=HeatTransferParams(
            h=h_val,
            area=area_val,
            derived=derived,
            derived_e1=derived,
            forced_h=forced_h,
        ),
        geometry=Geometry(n_rows=n_rows, n_cols=n_cols),
        fin_geometry=fin_geom,
        exchangers=exchangers,
    )


# ---------------------------------------------------------------------------
# Résultats
# ---------------------------------------------------------------------------


@dataclass
class MixResult:
    C_F1: float
    C_F2: float
    C_F3: float
    T_F1_out: float
    T_F2: float
    T_F3_in: float


@dataclass
class SimulationOutputs:
    T_F3_out: float
    T_F1_out: float
    T_ref_out: float
    T_F3_in: float
    Q_ref_W: float = 0.0
    """Puissance échangée frigorigène [W] : Σ ha·(T_ref−T_air) le long du serpentin. >0 si le fluide se refroidit."""
    Q_air_W: float = 0.0
    """Puissance côté air [W] : C_F3·(T_F3_out−T_F3_in). >0 si l'air se réchauffe."""
    Q_cp_W: float = 0.0
    """Équivalent solveur à cp constant : ṁ·cp·(T_in − T_out) [W] (cohérent avec le modèle linéaire)."""
    Q_method: str = "energy_balance"
    """Méthode pour Q_ref_W : \"energy_balance\" (Σ ha·ΔT) — évite le saut H(T,P) à Tsat."""


@dataclass
class SimulationResult:
    T_air: np.ndarray
    T_ref: np.ndarray
    geom: Geometry
    path: List[Cell]
    config: SimulationConfig
    fluid: FluidState
    mix: MixResult
    outputs: SimulationOutputs
    T_air_e1: np.ndarray
    T_ref_e1: np.ndarray
    T_air_e2: np.ndarray
    T_ref_e2: np.ndarray
    h_ref_e1: np.ndarray
    """Enthalpie frigorigène [J/kg] par cellule E1 (même indexation que T_ref_e1)."""
    h_ref_e2: np.ndarray
    """Enthalpie frigorigène [J/kg] par cellule E2 (même indexation que T_ref_e2)."""
    rho_ref_e1: np.ndarray
    """ρ(P,h) [kg/m³] par cellule E1."""
    rho_ref_e2: np.ndarray
    u_ref_e1: np.ndarray
    """Vitesse frigorigène u=ṁ/(ρ A_i) [m/s] par cellule E1."""
    u_ref_e2: np.ndarray
    tau_ref_e1: np.ndarray
    """Temps de séjour / contact τ=L/u [s] par cellule E1."""
    tau_ref_e2: np.ndarray
    h_i_e1: np.ndarray
    """h convection côté frigorigène [W/(m²·K)] E1."""
    h_i_e2: np.ndarray
    ha_eff_e1: np.ndarray
    """ha effectif cellule [W/K] (série air + tube×contact) E1."""
    ha_eff_e2: np.ndarray

    @property
    def T_mean(self) -> np.ndarray:
        return 0.5 * (self.T_air + self.T_ref)


# ---------------------------------------------------------------------------
# Solveur
# ---------------------------------------------------------------------------


def _active_cells(geom: Geometry) -> List[Cell]:
    cells: List[Cell] = []
    for r in range(geom.n_rows):
        for c in range(geom.n_cols):
            cells.append((E1, c, r))
    return cells


def _mono_enthalpy_at_T(fluid: FluidState, T_C: float, *, liquid: bool) -> float:
    """h(T,P) mono-phasique [J/kg], en évitant la singularité exacte T=Tsat."""
    sat = fluid.saturation_temperatures()
    t_eps = 1e-2
    T_use = float(T_C)
    if sat is not None:
        t_l, t_v = sat
        if liquid:
            T_use = min(T_use, t_l - t_eps)
        else:
            T_use = max(T_use, t_v + t_eps)
    if fluid.backend == "CoolProp":
        from CoolProp.CoolProp import PropsSI

        try:
            return float(
                PropsSI(
                    "H",
                    "T",
                    T_use + 273.15,
                    "P",
                    fluid.pressure_Pa,
                    fluid.coolprop_name,
                )
            )
        except Exception:
            pass
    href = 200_000.0
    return href + max(fluid.cp, 1e-9) * T_use


def _clamp_T_between(T: float, T_a: float, T_b: float) -> float:
    """Clamp T dans l'intervalle fermé [min(T_a,T_b), max(T_a,T_b)]."""
    lo, hi = (T_a, T_b) if T_a <= T_b else (T_b, T_a)
    return float(min(max(T, lo), hi))


def _solve_cell_outlet_state(
    fluid: FluidState,
    h_up: float,
    T_air: float,
    ha: float,
    m_dot: float,
) -> Tuple[float, float]:
    """Bilan cellule : ṁ·(h_up − h) = ha·(T(h,P) − T_air). Retourne (h, T) sortie.

    Priorité au palier diphasique (T = Tsat) ; sinon branche mono via T(h,P).

    Invariants physiques (échangeur : le frigorigène et l'air s'équilibrent) :
    - T_out est toujours entre T_up et T_air (jamais au-delà de T_air) ;
    - le bracket de recherche couvre h(T_air)↔h_up, pas un span arbitraire trop court
      (sinon Brent rate la racine et l'ancien fallback cp vapeur faisait T ≪ T_air).
    """
    m_dot = max(float(m_dot), 1e-12)
    coef = float(ha) / m_dot  # J/(kg·K)
    sat = fluid.saturation_temperatures()
    sat_h = fluid.saturation_enthalpies()
    T_air = float(T_air)
    h_up = float(h_up)

    # Sans dôme (fallback cp) : modèle linéaire équivalent NTU
    if sat is None or sat_h is None:
        href = 200_000.0
        cp = max(fluid.cp, 1e-9)
        T_up = (h_up - href) / cp
        C = m_dot * cp
        T = (C * T_up + ha * T_air) / (C + ha)
        T = _clamp_T_between(T, T_up, T_air)
        h = href + cp * T
        return float(h), float(T)

    h_f, h_g = sat_h
    tsat = 0.5 * (sat[0] + sat[1])
    T_up = float(fluid.temperature_from_enthalpy(h_up))
    if abs(T_up - T_air) < 1e-9:
        return h_up, T_up

    target = h_up + coef * T_air

    # Candidat diphasique (T fixe = Tsat) — forme fermée
    h_tp = h_up - coef * (tsat - T_air)
    if h_f <= h_tp <= h_g:
        return float(h_tp), float(tsat)

    def f_res(h: float) -> float:
        return h + coef * float(fluid.temperature_from_enthalpy(h)) - target

    def _brent_on(h_lo: float, h_hi: float) -> Optional[float]:
        if h_hi < h_lo:
            h_lo, h_hi = h_hi, h_lo
        if h_hi - h_lo < 1e-9:
            return None
        flo, fhi = f_res(h_lo), f_res(h_hi)
        if not (np.isfinite(flo) and np.isfinite(fhi)):
            return None
        if flo * fhi > 0:
            return None
        lo, hi = h_lo, h_hi
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            fm = f_res(mid)
            if not np.isfinite(fm) or abs(fm) < 1e-4 or hi - lo < 1e-3:
                return mid
            if flo * fm <= 0:
                hi, fhi = mid, fm
            else:
                lo, flo = mid, fm
        return 0.5 * (lo + hi)

    def _ntu_fallback(*, liquid: bool) -> Tuple[float, float]:
        """Secours NTU local : T entre T_up et T_air, h = h_mono(T)."""
        cp = max(fluid.cp, 1e-9)
        # cp local plus réaliste près de T_up
        try:
            from CoolProp.CoolProp import PropsSI

            T_prop = T_up
            if liquid:
                T_prop = min(T_prop, tsat - 1e-2)
            else:
                T_prop = max(T_prop, tsat + 1e-2)
            cp = max(
                float(
                    PropsSI(
                        "Cpmass",
                        "T",
                        T_prop + 273.15,
                        "P",
                        fluid.pressure_Pa,
                        fluid.coolprop_name,
                    )
                ),
                1e-9,
            )
        except Exception:
            pass
        T = (m_dot * cp * T_up + ha * T_air) / (m_dot * cp + ha)
        T = _clamp_T_between(T, T_up, T_air)
        h = _mono_enthalpy_at_T(fluid, T, liquid=liquid)
        return float(h), float(T)

    def _finish(h: float, *, liquid: bool) -> Tuple[float, float]:
        T = float(fluid.temperature_from_enthalpy(h))
        T_c = _clamp_T_between(T, T_up, T_air)
        if abs(T_c - T) > 1e-6:
            # Recaler h sur la borne physique (typiquement T_air)
            if abs(T_c - T_air) <= abs(T_c - T_up):
                h = _mono_enthalpy_at_T(fluid, T_c, liquid=liquid)
            else:
                h = h_up
            T = T_c
        return float(h), float(T)

    # Branche vapeur (h ≥ h_g) : bracket entre h_up et h_eq(T_air) côté vapeur
    if h_tp > h_g:
        if T_up > T_air:
            h_hi = max(h_up, h_g)
            h_eq = _mono_enthalpy_at_T(fluid, T_air, liquid=False)
            h_lo = min(h_eq, h_hi) - abs(coef) * 5.0 - 1e3
            h_lo = max(h_lo, h_g)
        else:
            h_lo = max(h_up, h_g)
            h_eq = _mono_enthalpy_at_T(fluid, T_air, liquid=False)
            h_hi = max(h_eq, h_lo) + abs(coef) * 5.0 + 1e3
        # Élargir si pas de changement de signe
        for _ in range(25):
            h_v = _brent_on(h_lo, h_hi)
            if h_v is not None and h_v >= h_g - 1e-3:
                return _finish(h_v, liquid=False)
            if T_up > T_air:
                h_lo -= abs(coef) * 20.0 + 5e3
                h_lo = max(h_lo, h_g) if h_lo > h_g else h_lo
                # si on descend sous h_g, laisser le TP / liquide gérer ailleurs
                if h_lo < h_g:
                    break
            else:
                h_hi += abs(coef) * 20.0 + 5e3
        return _ntu_fallback(liquid=False)

    # Branche liquide (h ≤ h_f) : bracket h(T_air)_liq ↔ min(h_up, h_f)
    if T_up > T_air:
        h_hi = min(h_up, h_f)
        h_eq = _mono_enthalpy_at_T(fluid, T_air, liquid=True)
        h_lo = min(h_eq, h_hi) - abs(coef) * 5.0 - 1e3
    else:
        h_lo = min(h_up, h_f)
        h_eq = _mono_enthalpy_at_T(fluid, T_air, liquid=True)
        h_hi = max(h_eq, h_lo) + abs(coef) * 5.0 + 1e3
        h_hi = min(h_hi, h_f) if h_hi < h_f or h_lo < h_f else h_hi

    for _ in range(25):
        h_l = _brent_on(h_lo, h_hi)
        if h_l is not None and h_l <= h_f + 1e-3:
            return _finish(h_l, liquid=True)
        if T_up > T_air:
            h_lo -= abs(coef) * 20.0 + 5e3
        else:
            h_hi += abs(coef) * 20.0 + 5e3
            h_hi = min(h_hi, h_f)
    return _ntu_fallback(liquid=True)


def mix_T_F3_in(air: AirInput) -> float:
    """Tin F3 = mélange énergétique F1+F2 (F1 ne traverse pas l'échangeur)."""
    if air.V_F1_m3h <= 0.0 or air.C_F1 <= 0.0:
        return float(air.T_F2_in)
    return float(
        (air.C_F1 * air.T_F1_in + air.C_F2 * air.T_F2_in) / max(air.C_F3, 1e-30)
    )


def resolve_exchanger_ha(
    config: SimulationConfig,
) -> Tuple[float, float, AirSideHTResult, AirSideHTResult]:
    """ha [W/K] pour l'échangeur unique (F3). Retourne (ha, ha, d, d) pour compat.

    Si ``forced_h`` → h imposé, area géométrique face F3.
    """
    geom = config.resolved_geometry()
    air = config.air
    fin = config.fin_geometry
    ht = config.heat_transfer
    d1 = air_side_ht_from_geometry(
        fin, V_m3h=air.V_F3_m3h, n_cols_face=geom.n_cols, rho=air.rho_air
    )
    if ht.forced_h:
        ha = float(ht.h) * float(d1.area)
    else:
        ha = float(d1.h) * float(d1.area)
    ht.derived = d1
    ht.derived_e1 = d1
    if not ht.forced_h:
        ht.h = float(d1.h)
        ht.area = float(d1.area)
    return ha, ha, d1, d1


def _ha_for_cell(ex: int, ha_e2: float, ha_e1: float) -> float:
    return ha_e1


def _solve_air_given_T_ref(
    geom: Geometry,
    air: AirInput,
    ha_e2: float,
    ha_e1: float,
    cells: List[Cell],
    index: Dict[Cell, int],
    T_ref_vec: np.ndarray,
    ha_cell: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Résout le champ air F3↑ à T_ref fixé. Tin bas = mélange F1+F2."""
    n = len(cells)
    A = lil_matrix((n, n), dtype=float)
    b = np.zeros(n, dtype=float)
    Ca3 = air.C_F3 / geom.n_cols if geom.n_cols else 0.0
    bottom = geom.n_rows - 1
    T_mix = mix_T_F3_in(air)

    for cell in cells:
        _, col, row = cell
        ia = index[cell]
        tr = float(T_ref_vec[ia])
        if ha_cell is not None:
            ha = float(ha_cell[ia])
        else:
            ha = ha_e1
        A[ia, ia] = Ca3 + ha
        b[ia] = ha * tr
        if row == bottom:
            b[ia] += Ca3 * T_mix
        else:
            A[ia, index[(E1, col, row + 1)]] -= Ca3

    T_air = spsolve(A.tocsr(), b)
    if not np.all(np.isfinite(T_air)):
        raise RuntimeError("Résolution air non finie")
    return np.asarray(T_air, dtype=float)


def solve(config: SimulationConfig | None = None) -> SimulationResult:
    config = config or SimulationConfig()
    geom = config.resolved_geometry()
    air = config.air
    ref = config.refrigerant
    fluid = make_fluid_state(ref.fluid, ref.pressure_Pa, ref.T_in)
    C_ref = ref.mass_flow * fluid.cp

    path = build_refrigerant_serpentine(geom)
    cells = _active_cells(geom)
    index = {cell: k for k, cell in enumerate(cells)}
    n = len(cells)
    A = lil_matrix((2 * n, 2 * n), dtype=float)
    b = np.zeros(2 * n, dtype=float)

    ha_e2, ha_e1, _d2, _d1 = resolve_exchanger_ha(config)
    fin = config.fin_geometry
    tau_ref = vapor_reference_residence(fluid, ref.mass_flow, fin)
    Ca3 = air.C_F3 / geom.n_cols if geom.n_cols else 0.0
    bottom = geom.n_rows - 1
    T_mix = mix_T_F3_in(air)

    def ka(cell: Cell) -> int:
        return index[cell]

    def kr(cell: Cell) -> int:
        return n + index[cell]

    ref_up = {cell: (path[i - 1] if i else None) for i, cell in enumerate(path)}
    if set(path) != set(cells):
        raise RuntimeError("Serpentin incohérent avec la géométrie")

    # Amorçage : système linéaire cp-only (air + frigorigène), ha air seul
    for cell in cells:
        _, col, row = cell
        ia, ir = ka(cell), kr(cell)
        ha = ha_e1
        A[ia, ia] = Ca3 + ha
        A[ia, ir] = -ha
        if row == bottom:
            b[ia] = Ca3 * T_mix
        else:
            A[ia, ka((E1, col, row + 1))] -= Ca3

        A[ir, ir] = C_ref + ha
        A[ir, ia] = -ha
        up = ref_up[cell]
        if up is None:
            b[ir] = C_ref * ref.T_in
        else:
            A[ir, kr(up)] -= C_ref

    x = spsolve(A.tocsr(), b)
    if not np.all(np.isfinite(x)):
        raise RuntimeError("Résolution non finie")

    T_air_vec = np.asarray(x[:n], dtype=float)
    T_ref_vec = np.asarray(x[n:], dtype=float)

    # --- Boucle cellules : ρ(P,h) → u → τ → h_i → ha_eff ; bilan h / Tsat ---
    h_in = float(fluid.enthalpy(ref.T_in))
    h_cell = np.full(n, h_in, dtype=float)
    ha_eff_vec = np.zeros(n, dtype=float)
    rho_vec = np.zeros(n, dtype=float)
    u_vec = np.zeros(n, dtype=float)
    tau_vec = np.zeros(n, dtype=float)
    h_i_vec = np.zeros(n, dtype=float)
    max_iter = 40
    tol = 1e-4
    for _ in range(max_iter):
        T_ref_prev = T_ref_vec.copy()
        h_prev = h_in
        for cell in path:
            k = index[cell]
            ha_air = ha_e1
            side = refrigerant_side_cell(
                fluid,
                h_prev,
                ref.mass_flow,
                ha_air=ha_air,
                fin=fin,
                tau_ref=tau_ref,
            )
            h_out, T_out = _solve_cell_outlet_state(
                fluid,
                h_prev,
                float(T_air_vec[k]),
                side.ha_eff,
                ref.mass_flow,
            )
            h_cell[k] = h_out
            T_ref_vec[k] = T_out
            ha_eff_vec[k] = side.ha_eff
            h_prev = h_out
            rho_vec[k] = side.rho
            u_vec[k] = side.u
            tau_vec[k] = side.tau
            h_i_vec[k] = side.h_i

        T_air_vec = _solve_air_given_T_ref(
            geom, air, ha_e2, ha_e1, cells, index, T_ref_vec, ha_cell=ha_eff_vec
        )
        err = float(np.max(np.abs(T_ref_vec - T_ref_prev)))
        if err < tol:
            break

    T_air_plot = np.full((geom.n_rows, geom.total_plot_cols), np.nan)
    T_ref_plot = np.full_like(T_air_plot, np.nan)
    T_air_e1 = np.zeros((geom.n_rows, geom.n_cols))
    T_ref_e1 = np.zeros_like(T_air_e1)
    T_air_e2 = np.zeros((geom.n_rows, 0))
    T_ref_e2 = np.zeros_like(T_air_e2)
    h_ref_e1 = np.zeros_like(T_air_e1)
    h_ref_e2 = np.zeros_like(T_air_e2)
    rho_ref_e1 = np.zeros_like(T_air_e1)
    rho_ref_e2 = np.zeros_like(T_air_e2)
    u_ref_e1 = np.zeros_like(T_air_e1)
    u_ref_e2 = np.zeros_like(T_air_e2)
    tau_ref_e1 = np.zeros_like(T_air_e1)
    tau_ref_e2 = np.zeros_like(T_air_e2)
    h_i_e1 = np.zeros_like(T_air_e1)
    h_i_e2 = np.zeros_like(T_air_e2)
    ha_eff_e1 = np.zeros_like(T_air_e1)
    ha_eff_e2 = np.zeros_like(T_air_e2)

    for cell, ta, tr in zip(cells, T_air_vec, T_ref_vec):
        gcol, grow = geom.to_global(cell)
        T_air_plot[grow, gcol] = ta
        T_ref_plot[grow, gcol] = tr
        _, col, row = cell
        k = index[cell]
        T_air_e1[row, col] = ta
        T_ref_e1[row, col] = tr
        h_ref_e1[row, col] = float(h_cell[k])
        rho_ref_e1[row, col] = rho_vec[k]
        u_ref_e1[row, col] = u_vec[k]
        tau_ref_e1[row, col] = tau_vec[k]
        h_i_e1[row, col] = h_i_vec[k]
        ha_eff_e1[row, col] = ha_eff_vec[k]

    # F1 ne traverse plus l'échangeur : T_F1_out = T_F1_in ; mélange amont → F3
    T_F1_out = float(air.T_F1_in)
    T_F3_in = float(T_mix)
    T_F3_out = float(np.mean(T_air_e1[0, :]))
    T_ref_out = float(T_ref_vec[index[path[-1]]])

    Q_cp_W = ref.mass_flow * fluid.cp * (ref.T_in - T_ref_out)
    Q_cells = 0.0
    for cell in path:
        k = index[cell]
        Q_cells += float(ha_eff_vec[k]) * (
            float(T_ref_vec[k]) - float(T_air_vec[k])
        )
    Q_ref_W = float(Q_cells)
    Q_method = "energy_balance_h_quality_velocity"
    Q_air_W = air.C_F3 * (T_F3_out - T_F3_in)

    return SimulationResult(
        T_air=T_air_plot,
        T_ref=T_ref_plot,
        geom=geom,
        path=path,
        config=config,
        fluid=fluid,
        mix=MixResult(air.C_F1, air.C_F2, air.C_F3, T_F1_out, air.T_F2_in, T_F3_in),
        outputs=SimulationOutputs(
            T_F3_out=T_F3_out,
            T_F1_out=T_F1_out,
            T_ref_out=T_ref_out,
            T_F3_in=T_F3_in,
            Q_ref_W=float(Q_ref_W),
            Q_air_W=float(Q_air_W),
            Q_cp_W=float(Q_cp_W),
            Q_method=Q_method,
        ),
        T_air_e1=T_air_e1,
        T_ref_e1=T_ref_e1,
        T_air_e2=T_air_e2,
        T_ref_e2=T_ref_e2,
        h_ref_e1=h_ref_e1,
        h_ref_e2=h_ref_e2,
        rho_ref_e1=rho_ref_e1,
        rho_ref_e2=rho_ref_e2,
        u_ref_e1=u_ref_e1,
        u_ref_e2=u_ref_e2,
        tau_ref_e1=tau_ref_e1,
        tau_ref_e2=tau_ref_e2,
        h_i_e1=h_i_e1,
        h_i_e2=h_i_e2,
        ha_eff_e1=ha_eff_e1,
        ha_eff_e2=ha_eff_e2,
    )


solve_exchanger_chain = solve


def temperatures_along_path(result: SimulationResult) -> Tuple[np.ndarray, np.ndarray]:
    """Températures air / frigorigène, une valeur par cellule (= Tout) le long du serpentin."""
    n = len(result.path)
    T_air = np.empty(n, dtype=float)
    T_ref = np.empty(n, dtype=float)
    for i, cell in enumerate(result.path):
        _, col, row = cell
        T_air[i] = result.T_air_e1[row, col]
        T_ref[i] = result.T_ref_e1[row, col]
    return T_air, T_ref


def fin_wall_temperature(
    T_air: float,
    T_ref: float,
    ha_air: float,
    ha_eff: float,
) -> float:
    """Température surface ailette / paroi [°C] via bilan série.

    Flux unique Q = ha_eff·(T_ref − T_air) = ha_air·(T_fin − T_air)
    = ha_tube·(T_ref − T_fin), avec ha_tube = h_i·A_i·f(τ) et
    1/ha_eff = 1/ha_air + 1/ha_tube.

    Donc ::

        T_fin = T_air + (ha_eff / ha_air) · (T_ref − T_air)
              = (ha_air·T_air + ha_tube·T_ref) / (ha_air + ha_tube)

    Retourne NaN si ha_air ou ha_eff ≤ 0 (cellule adiabatique).
    """
    ha_air = float(ha_air)
    ha_eff = float(ha_eff)
    if ha_air <= 0.0 or ha_eff <= 0.0:
        return float("nan")
    return float(T_air) + (ha_eff / ha_air) * (float(T_ref) - float(T_air))


def fin_wall_temperatures_along_path(result: SimulationResult) -> np.ndarray:
    """T_fin [°C] par cellule le long du serpentin (même index que path / Tin–Tout).

    Utilise les T_air / T_ref lumped (= Tout cellule), ha_air face unique,
    et ha_eff persisté (série air + tube×contact).
    """
    _, ha_e1, _, _ = resolve_exchanger_ha(result.config)
    T_air, T_ref = temperatures_along_path(result)
    n = len(result.path)
    T_fin = np.empty(n, dtype=float)
    for i, cell in enumerate(result.path):
        _, col, row = cell
        ha_eff = float(result.ha_eff_e1[row, col])
        T_fin[i] = fin_wall_temperature(T_air[i], T_ref[i], ha_e1, ha_eff)
    return T_fin


def cell_endpoint_temperatures(
    result: SimulationResult,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tin et Tout air / frigorigène pour chaque cellule du serpentin.

    Convention solveur lumped : ``T_air`` / ``T_ref`` cellule = **Tout**.
    Tin air : amont flux air F3↑ (mélange F1+F2 en bas).
    Tin ref : sortie cellule amont serpentin (ou Tin circuit).
    """
    path = result.path
    n = len(path)
    bottom = result.geom.n_rows - 1
    T_air_in = np.empty(n, dtype=float)
    T_air_out = np.empty(n, dtype=float)
    T_ref_in = np.empty(n, dtype=float)
    T_ref_out = np.empty(n, dtype=float)

    def _T_air(col: int, row: int) -> float:
        return float(result.T_air_e1[row, col])

    def _T_ref(col: int, row: int) -> float:
        return float(result.T_ref_e1[row, col])

    T_ref_up = float(result.config.refrigerant.T_in)
    for i, cell in enumerate(path):
        _, col, row = cell
        T_air_out[i] = _T_air(col, row)
        T_ref_out[i] = _T_ref(col, row)
        T_ref_in[i] = T_ref_up
        T_ref_up = T_ref_out[i]
        if row == bottom:
            T_air_in[i] = float(result.outputs.T_F3_in)
        else:
            T_air_in[i] = _T_air(col, row + 1)

    return T_air_in, T_air_out, T_ref_in, T_ref_out


def temperatures_within_cells_along_path(
    result: SimulationResult,
    n_sub: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Profils Tin→Tout par cellule (~``n_sub`` segments) le long du serpentin.

    Pour chaque cellule i : ``n_sub + 1`` points de ``i`` à ``i+1`` (linéaire
    Tin→Tout), air et frigorigène. Affiche explicitement Tin et Tout (pas
    seulement ΔT). Coin partagé avec la cellule suivante.
    """
    n_sub = max(int(n_sub), 1)
    T_air_in, T_air_out, T_ref_in, T_ref_out = cell_endpoint_temperatures(result)
    n = len(result.path)
    # Points : n cellules × n_sub + 1 (dernier Tout)
    n_pts = n * n_sub + 1
    x = np.empty(n_pts, dtype=float)
    T_air = np.empty(n_pts, dtype=float)
    T_ref = np.empty(n_pts, dtype=float)
    frac = np.linspace(0.0, 1.0, n_sub + 1)
    for i in range(n):
        sl = slice(i * n_sub, i * n_sub + n_sub + 1)
        x[sl] = i + frac
        T_air[sl] = T_air_in[i] + (T_air_out[i] - T_air_in[i]) * frac
        T_ref[sl] = T_ref_in[i] + (T_ref_out[i] - T_ref_in[i]) * frac
    return x, T_air, T_ref


def enthalpies_along_path(result: SimulationResult) -> np.ndarray:
    """Enthalpies frigorigène [J/kg] le long du serpentin (état solveur)."""
    n = len(result.path)
    h = np.empty(n, dtype=float)
    for i, cell in enumerate(result.path):
        _, col, row = cell
        h[i] = result.h_ref_e1[row, col]
    return h


def air_row_mean_path(result: SimulationResult) -> Tuple[np.ndarray, List[str]]:
    """Évolution air : moyennes de ligne (legacy). Préférer ``air_block_endpoint_path``."""
    geom = result.geom
    labels: List[str] = []
    temps: List[float] = []
    for row in range(geom.n_rows - 1, -1, -1):
        temps.append(float(np.mean(result.T_air_e1[row, :])))
        labels.append(f"E1-L{row + 1}")
    return np.asarray(temps, dtype=float), labels


def air_block_endpoint_path(result: SimulationResult) -> Tuple[np.ndarray, List[str]]:
    """Températures air aux extrémités de blocs (n_rows+1).

    F3↑ : Tin F3 (bas) → sorties L4…L1 (haut).
    """
    geom = result.geom
    n = geom.n_rows
    labels: List[str] = []
    temps: List[float] = []

    temps.append(float(result.outputs.T_F3_in))
    labels.append("E1-in")
    for row in range(n - 1, -1, -1):
        temps.append(float(np.mean(result.T_air_e1[row, :])))
        labels.append(f"E1-L{row + 1}out")

    return np.asarray(temps, dtype=float), labels


def air_boundary_field(result: SimulationResult) -> Tuple[np.ndarray, List[str]]:
    """Champ air aux frontières horizontales (n_rows+1 lignes), pas aux centres.

    Indexation haut → bas :
    - ligne 0 = sortie haut (L1)
    - ligne n-1 = sortie L4
    - ligne n = Tin F3 (bas, mélange F1+F2)
    """
    geom = result.geom
    n = geom.n_rows
    z = np.full((n + 1, geom.total_plot_cols), np.nan, dtype=float)
    z[0:n, :] = result.T_air_e1
    z[n, :] = float(result.outputs.T_F3_in)

    labels = ["Tout/haut"]
    for k in range(1, n):
        labels.append(f"L{k}|L{k + 1}")
    labels.append("Tin/bas")
    return z, labels


def _refrigerant_boundary_field_for_exchanger(
    result: SimulationResult,
    target_ex: int,
    n_cols: int,
) -> np.ndarray:
    """T frigorigène aux frontières verticales : (n_rows × n_cols+1)."""
    n_rows = result.geom.n_rows
    z = np.full((n_rows, n_cols + 1), np.nan, dtype=float)

    def _T_cell(col: int, row: int) -> float:
        return float(result.T_ref_e1[row, col])

    path = result.path
    T_up = float(result.config.refrigerant.T_in)
    for cell in path:
        ex, col, row = cell
        if ex != target_ex:
            continue
        cols_on_row = [c for (e, c, r) in path if e == target_ex and r == row]
        try:
            idx = cols_on_row.index(col)
        except ValueError:
            idx = -1
        if idx >= 0 and idx + 1 < len(cols_on_row):
            left_to_right = cols_on_row[idx + 1] > col
        elif idx > 0:
            left_to_right = col > cols_on_row[idx - 1]
        else:
            left_to_right = bool(cols_on_row) and cols_on_row[-1] >= cols_on_row[0]

        T_out = _T_cell(col, row)
        if left_to_right:
            z[row, col] = T_up
            z[row, col + 1] = T_out
        else:
            z[row, col + 1] = T_up
            z[row, col] = T_out
        T_up = T_out
    return z


def e2_refrigerant_boundary_field(result: SimulationResult) -> np.ndarray:
    """Compat : pas d'E2 — tableau vide (n_rows × 1)."""
    return np.full((result.geom.n_rows, 1), np.nan, dtype=float)


def e1_refrigerant_boundary_field(result: SimulationResult) -> np.ndarray:
    """T frigorigène aux frontières verticales : (n_rows × n_cols+1)."""
    return _refrigerant_boundary_field_for_exchanger(result, E1, result.geom.n_cols)


def refrigerant_row_endpoints(
    result: SimulationResult,
) -> Dict[str, List[Tuple[int, float, float]]]:
    """T frigorigène entrée/sortie de chaque ligne. Retourne ``{"E1": [...], "E2": []}``."""
    geom = result.geom
    path = result.path

    def _T(col: int, row: int) -> float:
        return float(result.T_ref_e1[row, col])

    T_upstream: Dict[Cell, float] = {}
    T_prev = float(result.config.refrigerant.T_in)
    for cell in path:
        T_upstream[cell] = T_prev
        _, col, row = cell
        T_prev = _T(col, row)

    out: Dict[str, List[Tuple[int, float, float]]] = {"E1": [], "E2": []}
    for row in range(geom.n_rows):
        cols_in_order = [c for (e, c, r) in path if e == E1 and r == row]
        if not cols_in_order:
            continue
        c_in, c_out = cols_in_order[0], cols_in_order[-1]
        t_in = float(T_upstream[(E1, c_in, row)])
        t_out = _T(c_out, row)
        out["E1"].append((row, t_in, t_out))
    return out


def refrigerant_th_along_path(result: SimulationResult) -> Tuple[np.ndarray, np.ndarray]:
    """Points (h [kJ/kg], T [°C]) frigorigène le long du serpentin.

    Utilise les enthalpies persistées par le solveur (même état que ``T_ref``),
    avec T = ``temperature_from_enthalpy(h)`` (palier Tsat si h_f ≤ h ≤ h_g).
    Évite de ré-intégrer ha·(T_ref−T_air) en post-traitement, source d'écarts
    T-plot vs T–h lorsque T_ref était incohérent.
    """
    _, T_ref = temperatures_along_path(result)
    h = enthalpies_along_path(result)
    fluid = result.fluid
    T_th = np.empty(len(h), dtype=float)
    for i, hi in enumerate(h):
        T_th[i] = float(fluid.temperature_from_enthalpy(float(hi)))
    # Garde-fou : si h manquant (ancien résultat), retomber sur T_ref solveur
    if not np.all(np.isfinite(h)) or np.allclose(h, 0.0):
        return h / 1000.0, T_ref
    return h / 1000.0, T_th


# ---------------------------------------------------------------------------
# Auto-réglage pression : liquide saturé en L4C4
# ---------------------------------------------------------------------------

# Grille visible 1-based L4 / C4 → indices 0-based (row=3, col=3).
L4C4_ROW_0 = 3
L4C4_COL_0 = 3


def l4c4_target_cell(geom: Geometry) -> Cell:
    """Cellule cible « L4C4 » (ligne 4, colonne 4 de la grille visible).

    Échangeur unique 4×N : locale ``(col=3, row=3)`` sur E1.
    """
    if geom.n_rows <= L4C4_ROW_0:
        raise ValueError(
            f"L4C4 requiert n_rows > {L4C4_ROW_0} (got {geom.n_rows})"
        )
    if geom.n_cols <= L4C4_COL_0:
        raise ValueError(
            f"L4C4 requiert n_cols > {L4C4_COL_0} (got {geom.n_cols})"
        )
    return (E1, L4C4_COL_0, L4C4_ROW_0)


def previous_serpentine_cell(geom: Geometry, cell: Cell) -> Cell:
    """Cellule immédiatement amont sur le serpentin frigorigène."""
    path = build_refrigerant_serpentine(geom)
    try:
        idx = path.index(cell)
    except ValueError as exc:
        raise ValueError(f"cellule {cell} absente du serpentin") from exc
    if idx == 0:
        raise ValueError(f"cellule {cell} est la première du serpentin")
    return path[idx - 1]


def cell_enthalpy(result: SimulationResult, cell: Cell) -> float:
    """Enthalpie frigorigène [J/kg] d'une cellule ``(ex, col, row)``."""
    ex, col, row = cell
    if ex == E1:
        return float(result.h_ref_e1[row, col])
    raise ValueError(f"échangeur inconnu ou absent (unique E1) : {ex}")


def saturated_liquid_residual(result: SimulationResult, cell: Cell) -> float:
    """Résidu f = h_cell − h_f(P) [J/kg]. Nul = liquide saturé ; <0 = sous-refroidi."""
    sat = result.fluid.saturation_enthalpies()
    if sat is None:
        raise RuntimeError(
            "saturation_enthalpies indisponible (backend CoolProp requis pour l'auto-P)"
        )
    h_f, _h_g = sat
    return cell_enthalpy(result, cell) - float(h_f)


def liquid_front_ok(
    result: SimulationResult,
    cell: Cell,
    prev_cell: Cell,
) -> bool:
    """True si ``cell`` est liquide (h≤h_f) et ``prev_cell`` ne l'est pas (h>h_f)."""
    return (
        saturated_liquid_residual(result, cell) <= 0.0
        and saturated_liquid_residual(result, prev_cell) > 0.0
    )


@dataclass
class PressureTuneResult:
    """Résultat de l'inversion P pour front liquide juste en L4C4."""

    pressure_Pa: float
    result: SimulationResult
    cell: Cell
    residual_Jkg: float
    quality: float
    prev_cell: Cell
    prev_residual_Jkg: float
    prev_quality: float
    n_evals: int
    bracket_Pa: Tuple[float, float]
    converged: bool
    message: str

    @property
    def pressure_bar(self) -> float:
        return self.pressure_Pa / 1e5

    @property
    def front_ok(self) -> bool:
        return self.residual_Jkg <= 0.0 and self.prev_residual_Jkg > 0.0


def _config_with_pressure(config: SimulationConfig, pressure_Pa: float) -> SimulationConfig:
    return replace(
        config,
        refrigerant=replace(config.refrigerant, pressure_Pa=float(pressure_Pa)),
    )


def tune_pressure_for_saturated_liquid(
    config: SimulationConfig | None = None,
    *,
    cell: Optional[Cell] = None,
    p_lo_Pa: Optional[float] = None,
    p_hi_Pa: Optional[float] = None,
    xtol_Pa: float = 500.0,
    max_bracket_expands: int = 12,
    factor: float = 1.35,
) -> PressureTuneResult:
    """Trouve P tel que le front liquide arrive juste en ``cell`` (défaut L4C4).

    Cible physique :
    - ``cell`` 100 % liquide : ``h ≤ h_f`` (x≈0)
    - cellule amont serpentin encore diphasique/vapeur : ``h > h_f``

    Résidu d'inversion ``f(P) = h_cell(P) − h_f(P)`` (monotone décroissant en P) :
    le zéro est l'apparition du liquide en ``cell``. On accepte uniquement un P
    dans la bande où le front est entre l'amont et ``cell`` ; si le zéro numérique
    déborde (amont déjà liquide), on prend le meilleur P du cache dans la bande.
    """
    base = config if config is not None else SimulationConfig()
    geom = base.resolved_geometry()
    target = cell if cell is not None else l4c4_target_cell(geom)
    prev = previous_serpentine_cell(geom, target)

    p0 = float(base.refrigerant.pressure_Pa)
    if p0 <= 0:
        raise ValueError("pressure_Pa initiale doit être > 0")

    lo = float(p_lo_Pa) if p_lo_Pa is not None else p0 / factor
    hi = float(p_hi_Pa) if p_hi_Pa is not None else p0 * factor
    if lo <= 0:
        lo = max(p0 * 0.2, 1e4)
    if hi <= lo:
        hi = lo * factor * factor

    cache: Dict[float, SimulationResult] = {}
    n_evals = 0

    def evaluate(p: float) -> Tuple[float, SimulationResult]:
        nonlocal n_evals
        key = float(p)
        for pk, rr in cache.items():
            if abs(pk - key) <= 0.5:
                return saturated_liquid_residual(rr, target), rr
        n_evals += 1
        rr = solve(_config_with_pressure(base, key))
        cache[key] = rr
        return saturated_liquid_residual(rr, target), rr

    def _pack(
        p: float,
        rr: SimulationResult,
        *,
        converged: bool,
        message: str,
        bracket: Tuple[float, float],
    ) -> PressureTuneResult:
        f_cell = saturated_liquid_residual(rr, target)
        f_prev = saturated_liquid_residual(rr, prev)
        x_cell = float(rr.fluid.quality_from_enthalpy(cell_enthalpy(rr, target)))
        x_prev = float(rr.fluid.quality_from_enthalpy(cell_enthalpy(rr, prev)))
        return PressureTuneResult(
            pressure_Pa=float(p),
            result=rr,
            cell=target,
            residual_Jkg=float(f_cell),
            quality=x_cell,
            prev_cell=prev,
            prev_residual_Jkg=float(f_prev),
            prev_quality=x_prev,
            n_evals=n_evals,
            bracket_Pa=bracket,
            converged=converged,
            message=message,
        )

    def _best_front_candidate(
        bracket: Tuple[float, float],
        *,
        converged: bool,
        prefix: str,
    ) -> PressureTuneResult:
        """Parmi le cache : préfère front OK, sinon |h_cell−h_f| mini."""
        scored: List[Tuple[float, float, float, SimulationResult, float, float]] = []
        for p_cached, rr in cache.items():
            try:
                f_c = saturated_liquid_residual(rr, target)
                f_p = saturated_liquid_residual(rr, prev)
            except Exception:
                continue
            pen = 0.0 if (f_c <= 0.0 and f_p > 0.0) else 1.0
            scored.append((pen, abs(f_c), float(p_cached), rr, float(f_c), float(f_p)))
        if not scored:
            _f0, r0 = evaluate(bracket[0])
            return _pack(
                bracket[0],
                r0,
                converged=False,
                message=prefix + " aucune évaluation exploitable.",
                bracket=bracket,
            )
        scored.sort(key=lambda t: (t[0], t[1]))
        _pen, _af, p_best, r_best, f_c, f_p = scored[0]
        ok = f_c <= 0.0 and f_p > 0.0
        msg = (
            f"{prefix}P={p_best/1e5:.3f} bar, "
            f"L4C4 h−h_f={f_c:.1f} J/kg, amont h−h_f={f_p:.1f} J/kg "
            f"(front entre amont {prev} et {target})"
            if ok
            else (
                f"{prefix}pas de P avec L4C4 liquide et amont non-liquide "
                f"(meilleur |h−h_f| : P={p_best/1e5:.3f} bar, "
                f"L4C4 h−h_f={f_c:.1f}, amont h−h_f={f_p:.1f}). "
                "Vérifier Tin / ṁ / air."
            )
        )
        return _pack(
            float(p_best),
            r_best,
            converged=bool(converged and ok),
            message=msg,
            bracket=bracket,
        )

    f_lo, r_lo = evaluate(lo)
    f_hi, r_hi = evaluate(hi)

    for _ in range(max_bracket_expands):
        if f_lo > 0.0 and f_hi < 0.0:
            break
        if f_lo > 0.0 and f_hi > 0.0:
            hi = hi * factor
            f_hi, r_hi = evaluate(hi)
            continue
        if f_lo < 0.0 and f_hi < 0.0:
            lo = max(lo / factor, 1e4)
            if lo >= hi:
                lo = hi / (factor * factor)
            f_lo, r_lo = evaluate(lo)
            continue
        lo = max(lo / factor, 1e4)
        hi = hi * factor
        f_lo, r_lo = evaluate(lo)
        f_hi, r_hi = evaluate(hi)
    else:
        return _best_front_candidate(
            (float(lo), float(hi)),
            converged=False,
            prefix="Pas d'encadrement f(lo)>0>f(hi) : ",
        )

    def f_only(p: float) -> float:
        fv, _ = evaluate(p)
        return float(fv)

    p_star = float(
        brentq(f_only, lo, hi, xtol=float(xtol_Pa), rtol=1e-6, maxiter=80)
    )
    f_star, r_star = evaluate(p_star)

    if f_star > 0.0 or saturated_liquid_residual(r_star, prev) <= 0.0:
        p_try = p_star
        for _ in range(8):
            p_try = min(p_try + max(float(xtol_Pa), 0.002 * p_try), hi * 1.05)
            f_try, r_try = evaluate(p_try)
            if liquid_front_ok(r_try, target, prev):
                p_star, f_star, r_star = p_try, f_try, r_try
                break
        else:
            cand = _best_front_candidate(
                (float(lo), float(hi)),
                converged=False,
                prefix="Front liquide hors bande après Brent : ",
            )
            if cand.front_ok:
                return cand
            return cand

    if not liquid_front_ok(r_star, target, prev):
        return _best_front_candidate(
            (float(lo), float(hi)),
            converged=False,
            prefix="Contrainte front (L4C4 liquide, amont non) non satisfaite : ",
        )

    f_prev = saturated_liquid_residual(r_star, prev)
    x_star = float(r_star.fluid.quality_from_enthalpy(cell_enthalpy(r_star, target)))
    x_prev = float(r_star.fluid.quality_from_enthalpy(cell_enthalpy(r_star, prev)))
    return PressureTuneResult(
        pressure_Pa=p_star,
        result=r_star,
        cell=target,
        residual_Jkg=float(f_star),
        quality=x_star,
        prev_cell=prev,
        prev_residual_Jkg=float(f_prev),
        prev_quality=x_prev,
        n_evals=n_evals,
        bracket_Pa=(float(lo), float(hi)),
        converged=True,
        message=(
            f"Brent OK : P={p_star/1e5:.3f} bar — "
            f"L4C4 liquide (h−h_f={f_star:.1f} J/kg, x={x_star:.4f}), "
            f"amont {prev} encore diphasique/vapeur "
            f"(h−h_f={f_prev:.1f} J/kg, x={x_prev:.4f})"
        ),
    )


def format_map(data: np.ndarray, label: str) -> str:
    n_rows, n_cols = data.shape
    lines = [f"{label} [{n_rows}×{n_cols}] :"]
    for j in range(n_rows):
        parts = [
            "   ·   " if np.isnan(data[j, i]) else f"{data[j, i]:7.2f}"
            for i in range(n_cols)
        ]
        lines.append(f"  L{j + 1}: " + " ".join(parts))
    return "\n".join(lines)


def describe_outputs(result: SimulationResult) -> str:
    o, f, r = result.outputs, result.fluid, result.config.refrigerant
    air = result.config.air
    ht = result.config.heat_transfer
    lines = [
        f"Fluide : {f.label} ({f.coolprop_name}), backend={f.backend}, "
        f"P={r.pressure_Pa/1e5:.2f} bar, cp≈{f.cp:.0f} J/(kg·K)",
        f"ṁ_ref={r.mass_flow} kg/s, T_in_ref={r.T_in:.2f} °C",
        f"Air V̇_F1={air.V_F1_m3h:.1f} m³/h → C_F1={air.C_F1:.2f} W/K ; "
        f"V̇_F3={air.V_F3_m3h:.1f} m³/h → C_F3={air.C_F3:.2f} W/K ; "
        f"V̇_F2=F3−F1={air.V_F2_m3h:.1f} m³/h → C_F2={air.C_F2:.2f} W/K "
        f"(ρ={air.rho_air:.2f} kg/m³, cp={air.cp_air:.0f} J/(kg·K))",
        f"Profondeur échangeur : {result.config.fin_geometry.depth_m*100:.0f} cm",
        f"HT air (E1 unique) : h={ht.h:.1f} W/(m²·K), area={ht.area:.4f} m²/cellule"
        + (" [h forcé]" if ht.forced_h else ""),
    ]
    if ht.derived is not None:
        d = ht.derived
        lines.append(
            f"  Face F3 dérivée : A_fins={d.A_fins:.4f} m², A_tube={d.A_tube:.4f} m², "
            f"n_fins≈{d.n_fins:.1f}, Re≈{d.Re:.0f}, Nu≈{d.Nu:.2f}, U≈{d.U_max:.2f} m/s"
        )
        lines.append(f"  {d.assumptions}")
    lines.extend(
        [
            f"Tin_F1 (mélange)  : {o.T_F1_out:.2f} °C (= Tin F1, pas de traversée)",
            f"T_mix → F3 (bas)  : {o.T_F3_in:.2f} °C (C_F3={result.mix.C_F3:.2f} W/K)",
            f"Tout_F3 (haut)    : {o.T_F3_out:.2f} °C",
            f"Tout_ref          : {o.T_ref_out:.2f} °C",
            f"P frigorigène (bilan cellulaire) : {o.Q_ref_W:.1f} W  [{o.Q_method}] "
            f"(>0 = frigorigène se refroidit)",
            f"Q_air (C·ΔT)               : {o.Q_air_W:.1f} W  "
            f"(>0 = air se réchauffe)",
            f"Q_cp (ṁ·cp·ΔT, solveur)    : {o.Q_cp_W:.1f} W  "
            f"(équivalent modèle linéaire)",
        ]
    )
    return "\n".join(lines)
