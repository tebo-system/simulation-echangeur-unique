# Simulation Échangeur Unique (4×20)

Simulation **2D** d'un **échangeur unique** à tubes ailettés (régime permanent), dérivée de
[`simulation-echangeur`](https://github.com/tebo-system/simulation-echangeur) :
même physique (serpentin frigorigène + mélange air F1/F2 → F3), sans second bloc E2.

Dépôt prévu : `tebo-system/simulation-echangeur-unique` (si push org OK).

## Disposition

```
        colonnes →
lignes  [ E1 unique 4×20 ]
  ↓
```

- **E1** : 4 lignes × **20** colonnes (= ex-E1 16 + ex-largeur E2 4)
- **Pas d'E2**, pas de gap

### Frigorigène (serpentin type E1)

1. Entrée **haut à gauche** (ligne 1) ; parcours L→R.  
2. Demi-tour à droite → ligne 2 ; R→L.  
3. Lignes 3 puis 4 (aller-retour) ; **sortie bas-gauche**.

### Air

- **F1** et **F2** : deux Tin (débits) qui se **mélangent** en amont.  
- **F3** = F1 + F2 (débit) ; Tin F3 = mélange énergétique `(C_F1·T_F1 + C_F2·T_F2) / C_F3`.  
- **F3** traverse seul l'échangeur **bas → haut**.  
- F1 **ne traverse plus** de second bloc (pas d'échange F1/E2).  
- **F2 = F3 − F1** (dérivé) ; F1=0 → mélange = F2 seul.

Conversion interne `C [W/K] = ρ · (V̇_m3h / 3600) · cp_air` (ρ≈1,2 kg/m³, cp≈1005 J/(kg·K)).

## Dashboard Streamlit (port **8503**)

Le projet original utilise typiquement le port **8502** ; celui-ci est fixé sur **8503**
pour pouvoir faire tourner les deux dashboards en parallèle.

```bash
chmod +x run_dashboard.sh
./run_dashboard.sh
# → http://localhost:8503
```

```bash
make dashboard
# ou
streamlit run app.py --server.port 8503
```

Smoke-test :

```bash
make smoke
```

## Auto-réglage pression (liquide en L4C4)

Inversion de `P` pour placer le **front liquide** juste en **L4C4**
(ligne 4 / colonne 4 → E1 locale `(col=3, row=3)`) :

- L4C4 **100 % liquide** : `h ≤ h_f` (`x ≈ 0`)
- cellule **amont** serpentin encore diphasique/vapeur : `h > h_f`

Résidu `f(P) = h_L4C4(P) − h_f(P)` → bracket + **Brent**, puis validation de bande.

```python
from simulation import SimulationConfig, tune_pressure_for_saturated_liquid

tune = tune_pressure_for_saturated_liquid(SimulationConfig())
print(tune.pressure_bar, tune.quality, tune.prev_quality, tune.front_ok, tune.message)
```

Streamlit (sidebar, port **8503**) : bouton **Auto-régler P (liquide L4C4)**.

## Installation

```bash
cd ~/Documents/Software/thermique/simulation-echangeur-unique
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## API rapide

```python
from simulation import SimulationConfig, RefrigerantInput, AirInput, solve

cfg = SimulationConfig(
    refrigerant=RefrigerantInput(fluid="R290", T_in=80.0, mass_flow=0.003, pressure_Pa=16e5),
    air=AirInput(T_F1_in=-10.0, T_F2_in=18.0, V_F1_m3h=30.0, V_F3_m3h=200.0),
)
result = solve(cfg)
print(result.outputs)  # T_F3_in = mélange F1+F2 ; T_F3_out en haut
```
