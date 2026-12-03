# Closed-Form Singular Perturbation Solver for Biological Homeostasis

An $O(1)$ vectorized analytical solver and interactive visualization tool modeling boundary-layer transitions and homeostatic setpoint crossings across Quantitative Systems Pharmacology (QSP), cellular senescence, and metabolic reserve dynamics.

![Interactive Solver Preview](solver_preview.png)

## Engineering Highlights
* **Zero Root-Finding Overhead:** Eliminates iterative numerical solvers (e.g., `scipy.optimize.brentq`) by deriving exact closed-form expressions for tolerance-band entry ($x_{\text{upper}}$) and homeostatic setpoint crossing ($x_{\text{cross}}$).
* **Strict Numerical Safeguards:** Enforces `float64` precision, domain validation ($D > 1, p > 0$), lower-bound clamping ($10^{-15}$) against logarithmic singularities, vertical asymptote masking ($x_{\text{asymp}} = D^{-k/p}$), and exponent clipping (`MAX_EXP_ARG = 700.0`) to prevent IEEE-754 overflow during parameter sweeps.
* **Geometric Boundary-Layer Diagnostics:** Quantifies transversal flattening near the setpoint ($y_1 = 1.0$) via the right-triangle base width ($\Delta x$) and entry angle ($\theta = \arctan(\varepsilon / \Delta x)$).

## Repository Contents
* `solver.py` — Standalone, vectorized analytical math engine.
* `app.py` — Interactive Matplotlib dashboard with live parameter sliders and biological scenario presets.
* `test_solver.py` — Verification & Validation (V&V) suite checking closed-form results against `scipy.optimize.brentq` to machine precision ($10^{-12}$).
* `requirements.txt` — Python package dependencies (`numpy`, `matplotlib`).

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Launch the interactive simulation:
   ```bash
   python app.py
   ```