# Discrete Dynamic Drainage — Physics Simulations

Interactive simulations exploring **DDD (Discrete Dynamic Drainage)** — a discrete lattice theory in which classical mechanics, gravity, electromagnetism, quantum behaviour, inertia and proper time are meant to emerge from a single set of local rules.

The repository ships two complementary simulators:

- **`SimuReact/`** — a collection of self-contained React (`.jsx`) scenes, each focused on one physical effect, runnable in any modern browser.
- **`PythonSimulator/`** — a full Python engine (`ddd/` package) with a PyQt6 + PyVista real-time explorer, a Streamlit web UI, and a pytest suite validating the theoretical invariants.

## Repository layout

```
DDD/
├── SimuReact/                  Browser-side React simulations (.jsx)
│   ├── core/                   Shared lattice primitive
│   ├── drainage/               Scalar drainage in the 2D lattice
│   ├── gravity/                GR comparisons (Schwarzschild, etc.)
│   ├── electromagnetism/       XY-field vortices, Coulomb law, Zn lattice
│   ├── gravity-em-coupling/    Coupling of R (drainage) and α (XY field)
│   ├── quantum/                Wave packets, double slit, photon↔particle
│   ├── inertia-memory/         Directional memory and emergent inertia
│   ├── spin-statistics/        Boson/fermion discriminant tests
│   └── proper-time/            Emergent proper time from asynchronous ticks
└── PythonSimulator/DDD/        Python engine + Qt/Streamlit UI + tests
    ├── ddd/core/               Grid, fields, local rules, simulation loop
    ├── ddd/scenarios/          Source / moving mass / custom initial conditions
    ├── ddd/models/             DDD lattice model + Newton baseline
    ├── ddd/visualizers/        2D / 3D / micro-meso-macro views
    ├── ddd/ui/                 PyQt6 + PyVista desktop, Streamlit web UI
    └── tests/                  Conservation, budget law, radial profile
```

Each React simulation lives in its own subfolder and shares its folder name. Older versions (when kept) live inside a `versions/` subfolder.

## Simulations by theme

### core

- **directional-grid** — minimal directional-lattice sandbox used as the shared primitive behind the other scenes.

### drainage

- **single-source** — canonical drainage from a single source; recovers the 2D Newtonian profile δ(r) ∼ A·ln(R/r) with R² > 0.999.
- **two-masses-equal** — two equal sources; verifies linear superposition of the drainage fields.
- **two-masses-unequal** — two unequal sources; the fitted amplitude ratio A₁/A₂ is free and converges to the mass ratio.
- **singularity-regularization** — saturable drainage law keeping δ(r) finite at r = 0 (no point singularity).

### gravity

- **schwarzschild-metric** — compares the DDD time-dilation law √((1−A)(1−B)) with the Schwarzschild form √(1−A−B) across GPS, ISS, Mercury, pulsars and neutron stars.

### electromagnetism

- **isolated-vortex** — a single ±1 winding in α is a stable localized excitation with conserved topological charge.
- **two-vortices** — two vortices interact as 2D Coulomb charges: E(d) = A·ln(d) + B with A = ±2π·J·q₁q₂.
- **vortex-scenarios** — guided scenarios (attraction, repulsion, topology, annihilation, quantization).
- **zn-lattice** — Zₙ discretization of α and its effect on the emergent field theory.

### gravity-em-coupling

- **emergent-magnetism** — rot(J) ≠ 0 only under mono-transfer (one neighbour per tick) — the discrete "one-choice" constraint produces magnetism.
- **xy-drainage** — coupled R ↔ α dynamics; `versions/xy-drainage-compact.jsx` keeps an older minimal version.

### quantum

- **double-slit** — wave packet through two slits on the drainage lattice; interference at weak amplitude, self-trapping at strong amplitude.
- **photon-to-particle** — emergent particle from a photon packet as the R-drainage saturates. `versions/` holds two earlier iterations (v1, v2).

### inertia-memory

- **directional-memory** — front/back drainage asymmetry behind a moving source: emergent directional memory (ch. 10). `versions/directional-memory-basic.jsx` is the minimal educational variant.
- **functional-inertia** — inertia reinterpreted as the relaxation time of the drainage wake.
- **multi-object-memory** — several interacting objects, each carrying its own memory trail.
- **phi-dynamics** — dynamics of the internal angle φ = arcsin(v₀/√χ) that governs capture and motion.

### spin-statistics

- **boson-vs-fermion** — same local rules, two different topological boundary conditions → bosonic vs fermionic statistics.
- **discriminant-test** — bench designed to tell the two regimes apart. `versions/discriminant-test-bench-v2.jsx` keeps the previous revision.

### proper-time

- **proper-time** — asynchronous lattice updates; proper time dτ/dt ≈ √χ_local emerges from purely local rules, with GPS/ISS/Mercury/pulsar presets.

## Running a React simulation

Each file is a standalone default-exporting React component using only `react` + hooks (`useState`, `useEffect`, `useRef`, `useCallback`). It expects a modern JSX build setup. The fastest way to try one:

```bash
npm create vite@latest my-ddd-app -- --template react
cd my-ddd-app
# Drop a simulation file into src/, import it in App.jsx, then:
npm install
npm run dev
```

Each `.jsx` file can also be pasted into any React sandbox (CodeSandbox, StackBlitz, a local Next.js page, etc.).

## Running the Python simulator

The Python engine lives in `PythonSimulator/DDD/` and ships two UIs:

- **Desktop explorer** (`PyQt6` + `PyVista`) — real-time simulation with interactive 3D iso-surfaces, 2D slice, live log-log radial fit, time series and micro view. Parameters are editable on the fly with no reset needed.
- **Web UI** (`Streamlit`) — lightweight alternative for sharing a link or running batch scenarios.

```bash
cd PythonSimulator/DDD
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m ddd.ui.desktop                # real-time desktop (PyQt6 + PyVista)
# or
streamlit run ddd/ui/app.py             # browser UI

pytest tests/ -v                        # validate the theoretical invariants
```

Launcher scripts are provided for convenience: `launch.bat` / `launch.sh` (desktop) and `launch-web.bat` / `launch-web.sh` (Streamlit). The architecture is deliberately orthogonal — grid / scenario / model / visualizer compose freely, and a new scenario or visualizer is added by subclassing the relevant base class in `ddd/scenarios/` or `ddd/visualizers/`. See `PythonSimulator/DDD/README.md` for the extension guide.

## Notes

- The simulations were originally written in French and translated to English for this public release.
- Physics constants (α, κ, F_MAX, …) are chosen CFL-safely (α < 0.25 for 4-neighbour diffusion) and kept consistent across simulations.
- No numerical constant is tuned to match an observed value: the aim is always to let the quantitative law emerge from the local rules alone.

— Stanislas Dewavrin, April 2026

## Acknowledgements

Big up to my fellow AI agents that did the heavy lifting, and to my friends and family that supported my crazy side quest ;)
