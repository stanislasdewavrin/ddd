"""Application Streamlit pour la plateforme de test.

Lancement :
    streamlit run trame/ui/app.py

L'interface est organisée en :

* **Sidebar** : choix de la topologie, taille de grille, scénario,
  modèle, paramètres numériques, contrôles Run / Step / Reset.
* **Zone principale** : un onglet par échelle (micro / méso / macro)
  + un onglet 3D + un onglet diagnostics.

Toute la logique de simulation passe par les abstractions définies
dans ``trame.core`` — l'UI ne contient aucune règle physique.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Permet de lancer ``streamlit run trame/ui/app.py`` sans installer
# le package : on ajoute la racine du repo au PYTHONPATH.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from ddd.core import Parameters, Simulator, make_grid  # noqa: E402
from ddd.models import MODELS  # noqa: E402
from ddd.scenarios import SCENARIOS  # noqa: E402
from ddd.visualizers import VISUALIZERS  # noqa: E402


# ----------------------------------------------------------------------
# Configuration de la page
# ----------------------------------------------------------------------


st.set_page_config(
    page_title="DDD — Discret Drainage Dynamic",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Théorie de la trame discrète — plateforme de test")
st.caption(
    "Implémentation procédurale fidèle au document de Stanislas Dewavrin "
    "(avril 2026). Architecture modulaire : grille / scénario / modèle / "
    "visualizer."
)


# ----------------------------------------------------------------------
# Sidebar : configuration
# ----------------------------------------------------------------------


with st.sidebar:
    st.header("Grille")
    topology = st.selectbox(
        "Topologie", options=["cubic", "tetrahedral"], index=0,
        help="cubic = z=6 (3D) ou z=4 (2D). tetrahedral = z=4 (§12.3).",
    )
    if topology == "cubic":
        dimension = st.radio("Dimension", options=[2, 3], index=1, horizontal=True)
        size = st.slider("Taille N (par axe)", 5, 81, 21, step=2)
    else:
        dimension = 3
        size = st.slider("Taille N (par axe)", 4, 24, 10, step=1)

    st.header("Scénario")
    scenario_name = st.selectbox("Type", options=list(SCENARIOS.keys()))
    scenario_cls = SCENARIOS[scenario_name]
    scenario_kwargs = {}
    # Construction d'inputs auto pour les paramètres simples
    sample = scenario_cls()
    for key, value in sample.parameters().items():
        if isinstance(value, bool):
            scenario_kwargs[key] = st.checkbox(key, value=value)
        elif isinstance(value, int):
            scenario_kwargs[key] = st.number_input(key, value=value, step=1)
        elif isinstance(value, float):
            scenario_kwargs[key] = st.number_input(
                key, value=value, format="%.4f"
            )
        else:
            scenario_kwargs[key] = value

    st.header("Modèle")
    model_name = st.selectbox("Modèle dynamique", options=list(MODELS.keys()))
    model_cls = MODELS[model_name]

    st.header("Paramètres numériques")
    R0 = st.number_input("R₀", value=1.0, format="%.3f")
    R_min = st.number_input("R_min", value=0.005, format="%.4f")
    kappa = st.number_input("κ (drainage)", value=0.015, format="%.4f")
    alpha = st.number_input("α (redistribution)", value=0.15, format="%.3f")
    F_max = st.number_input("F_max (plafond flux)", value=0.02, format="%.4f")
    tau_ret = st.number_input("τ_ret (inertie)", value=10.0, format="%.2f")

    st.header("Contrôles")
    n_ticks_run = st.number_input(
        "Nb de ticks par 'Run'", value=50, min_value=1, max_value=10000, step=10
    )
    col_a, col_b, col_c = st.columns(3)
    do_step = col_a.button("Step")
    do_run = col_b.button("Run")
    do_reset = col_c.button("Reset")


# ----------------------------------------------------------------------
# État Streamlit : on persiste le simulateur entre les reruns
# ----------------------------------------------------------------------


def build_simulator() -> Simulator:
    """Reconstruit un simulateur frais à partir de la config courante."""
    grid = make_grid(topology, size=size, dimension=dimension)
    scenario = scenario_cls(**scenario_kwargs)
    model = model_cls()
    params = Parameters(
        R0=R0, R_min=R_min, kappa=kappa, alpha=alpha,
        F_max=F_max, tau_ret=tau_ret,
    )
    return Simulator(grid=grid, scenario=scenario, model=model, params=params)


# Clé qui change dès qu'un paramètre structurant est modifié → reset auto.
config_key = (
    topology, dimension, size, scenario_name, model_name,
    tuple(sorted(scenario_kwargs.items())),
    R0, R_min, kappa, alpha, F_max, tau_ret,
)
if (
    "sim" not in st.session_state
    or st.session_state.get("config_key") != config_key
    or do_reset
):
    st.session_state.sim = build_simulator()
    st.session_state.config_key = config_key

sim: Simulator = st.session_state.sim

# Actions
if do_step:
    sim.step()
if do_run:
    progress = st.progress(0.0)
    for i in range(int(n_ticks_run)):
        sim.step()
        progress.progress((i + 1) / n_ticks_run)
    progress.empty()


# ----------------------------------------------------------------------
# Zone principale : onglets de visualisation
# ----------------------------------------------------------------------


col_info1, col_info2, col_info3 = st.columns(3)
col_info1.metric("tick", sim.state.tick)
col_info2.metric("R total", f"{sim.state.total_reserve():.4f}")
col_info3.metric(
    "R centre",
    f"{float(sim.state.R[sim.grid.center_indices()]):.4f}",
)

tab_micro, tab_meso, tab_2d, tab_3d, tab_macro = st.tabs(
    ["Microscopique", "Mésoscopique", "Vue 2D", "Vue 3D", "Macroscopique"]
)

with tab_micro:
    st.markdown(
        "Zoom local autour du centre : χ en heatmap, "
        "flèches blanches = flux F sortants par arête (§10.3)."
    )
    viz = VISUALIZERS["microscopic"]()
    st.plotly_chart(viz.render(sim.state, sim.grid, sim.scenario), use_container_width=True)

with tab_meso:
    st.markdown(
        "Évolution temporelle au centre (cf. tableau 6a §5.1 du document)."
    )
    viz = VISUALIZERS["mesoscopic"]()
    viz._diagnostics = sim.diagnostics.as_dict()
    st.plotly_chart(viz.render(sim.state, sim.grid, sim.scenario), use_container_width=True)

with tab_2d:
    field_choice = st.selectbox(
        "Champ", options=["chi", "delta", "R"], index=0, key="2d_field"
    )
    viz = VISUALIZERS["slice_2d"](field_name=field_choice)
    st.plotly_chart(viz.render(sim.state, sim.grid, sim.scenario), use_container_width=True)

with tab_3d:
    field_choice_3d = st.selectbox(
        "Champ", options=["delta", "chi", "R"], index=0, key="3d_field"
    )
    n_iso = st.slider("Iso-surfaces", 2, 12, 5)
    opa = st.slider("Opacité", 0.1, 1.0, 0.6)
    viz = VISUALIZERS["volume_3d"](
        field_name=field_choice_3d, n_surfaces=n_iso, opacity=opa
    )
    st.plotly_chart(viz.render(sim.state, sim.grid, sim.scenario), use_container_width=True)

with tab_macro:
    st.markdown(
        "Profil radial moyen + fit log-log. Pour la trame discrète en 3D, "
        "la pente attendue est −1 (§12)."
    )
    field_macro = st.selectbox(
        "Champ", options=["delta", "chi"], index=0, key="macro_field"
    )
    n_bins = st.slider("Bins radiaux", 10, 80, 40)
    viz = VISUALIZERS["macroscopic"](field_name=field_macro, n_bins=n_bins)
    st.plotly_chart(viz.render(sim.state, sim.grid, sim.scenario), use_container_width=True)


st.divider()
st.caption(
    "Pour ajouter un visualizer / scénario / modèle, voir le README. "
    "Les nouveaux composants enregistrés dans les dictionnaires "
    "VISUALIZERS / SCENARIOS / MODELS apparaissent automatiquement ici."
)
