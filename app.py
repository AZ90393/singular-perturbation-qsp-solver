"""
Interactive Matplotlib Dashboard for the Closed-Form Singular Perturbation Solver.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons
from matplotlib.patches import Polygon

from solver import y1_curve, compute_closed_form_geometry

# ==============================================================================
# 1. BIOLOGICAL SCENARIO PRESETS
# ==============================================================================
PRESETS = {
    "Drug Resistance (QSP)": {
        "k": 0.5,
        "c": 1.0,
        "p_init": 2.0,
        "D_init": 180.0,
        "D_min": 5.0,
        "D_max": 1000.0,
        "x_max": 100.0,
        "T_horizon": 25.0,
        "eps": 0.02,
        "xlabel": "Days on Therapy (t)",
        "ylabel": "Normalized Drug Containment Index",
        "d_label": "Synergy Horizon D (Days)",
        "p_label": "Mutational Hits (p)",
    },
    "Cellular Senescence": {
        "k": 0.8,
        "c": 1.0,
        "p_init": 4.0,
        "D_init": 55.0,
        "D_min": 5.0,
        "D_max": 200.0,
        "x_max": 10.0,
        "T_horizon": 2.0,
        "eps": 0.02,
        "xlabel": "Population Doublings (Divisions)",
        "ylabel": "Normalized Telomere / Repair Reserve",
        "d_label": "Telomere Reserve D (Divs)",
        "p_label": "Damage Cooperativity (p)",
    },
    "Metabolic Reserve": {
        "k": 1.2,
        "c": 1.5,  # c > k ensures stretching D pushes the crossing rightward
        "p_init": 3.0,
        "D_init": 25.0,
        "D_min": 5.0,
        "D_max": 80.0,
        "x_max": 10.0,
        "T_horizon": 2.0,
        "eps": 0.02,
        "xlabel": "Years of Metabolic Stress",
        "ylabel": "Normalized Beta-Cell Reserve",
        "d_label": "Beta-Cell Reserve D (Yrs)",
        "p_label": "Allostatic Order (p)",
    },
}

current_preset = PRESETS["Drug Resistance (QSP)"]

# ==============================================================================
# 2. INTERACTIVE MATPLOTLIB UI SETUP
# ==============================================================================
fig, ax = plt.subplots(figsize=(11, 6.5))
plt.subplots_adjust(left=0.28, bottom=0.28, top=0.88)

x_vals = np.linspace(1e-3, current_preset["x_max"], 1500)
y1_vals = y1_curve(
    x_vals,
    current_preset["D_init"],
    current_preset["k"],
    current_preset["c"],
    current_preset["p_init"],
)

(transversal_line1,) = ax.plot(
    x_vals, y1_vals, color="#5b1fb4", lw=2.5, label="Closed-Form Trajectory y1_D(x)"
)
target_line = ax.axhline(
    1.0, color="black", linestyle="-", lw=1.2, label="Homeostatic Setpoint (1.0)"
)
upper_track = ax.axhline(
    1.0 + current_preset["eps"],
    color="#d62728",
    linestyle="--",
    lw=1.0,
    label="Upper Tolerance (1 + ε)",
)
lower_track = ax.axhline(
    1.0 - current_preset["eps"],
    color="#2ca02c",
    linestyle="--",
    lw=1.0,
    label="Lower Tolerance (1 - ε)",
)
horizon_line = ax.axvline(
    current_preset["T_horizon"],
    color="purple",
    linestyle=":",
    lw=1.5,
    label="Clinical Horizon (T)",
)

ax.axvline(0, color="black", linewidth=1.2)
ax.axhline(0, color="black", linewidth=1.2)

(node1_dot,) = ax.plot(
    [], [], "ko", markersize=7, zorder=5, label="Setpoint Crossing (y1 = 1.0)"
)
triangle1_patch = Polygon(
    [[0, 1], [0, 1], [0, 1]],
    closed=True,
    color="#0e16ff",
    alpha=0.35,
    label="Flattening Right Triangle",
)
ax.add_patch(triangle1_patch)

status_text = ax.text(
    0.02,
    0.95,
    "",
    transform=ax.transAxes,
    fontsize=9.5,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.90),
)

ax.legend(loc="lower right", fontsize=8)
ax.grid(True, alpha=0.35)

# Sliders for D and p
ax_D = plt.axes([0.28, 0.14, 0.62, 0.035])
ax_p = plt.axes([0.28, 0.08, 0.62, 0.035])
slider_D = Slider(
    ax_D,
    current_preset["d_label"],
    current_preset["D_min"],
    current_preset["D_max"],
    valinit=current_preset["D_init"],
)
slider_p = Slider(
    ax_p,
    current_preset["p_label"],
    1.0,
    8.0,
    valinit=current_preset["p_init"],
    valstep=0.1,
)

# Radio Buttons for Biological Presets
ax_radio = plt.axes([0.02, 0.45, 0.21, 0.25], facecolor="#f7f7f7")
radio = RadioButtons(ax_radio, list(PRESETS.keys()))


def update(val=None):
    D = slider_D.val
    p = slider_p.val
    k = current_preset["k"]
    c = current_preset["c"]
    eps = current_preset["eps"]
    x_max = current_preset["x_max"]
    T = current_preset["T_horizon"]

    x = np.linspace(1e-3, x_max, 1500)
    transversal_line1.set_data(x, y1_curve(x, D, k, c, p))

    x_upper, x_cross, base_dx, angle_deg = compute_closed_form_geometry(D, k, c, p, eps)

    if x_cross <= x_max:
        node1_dot.set_data([x_cross], [1.0])
    else:
        node1_dot.set_data([], [])

    # Descending triangle: enters (1 + eps) at x_upper, exits 1.0 at x_cross
    verts = [[x_cross, 1.0], [x_upper, 1.0], [x_upper, 1.0 + eps]]
    triangle1_patch.set_xy(verts)

    outcome = f"SETTLED before T={T:.1f}" if x_cross <= T else f"ELEVATED past T={T:.1f}"
    status_text.set_text(
        f"Closed-Form Crossing (y1=1): {x_cross:.3f}\n"
        f"Triangle Base (Δx): {base_dx:.4f} | Angle θ: {angle_deg:.4f}°\n"
        f"Status: {outcome}"
    )

    ax.set_xlim(0, x_max)
    ax.set_ylim(-0.2, 2.5)
    ax.set_xlabel(current_preset["xlabel"])
    ax.set_ylabel(current_preset["ylabel"])
    ax.set_title(
        f"Closed-Form Transversal & Flattening Triangle — {radio.value_selected}",
        fontsize=11,
        fontweight="bold",
    )
    fig.canvas.draw_idle()


def select_preset(label):
    global current_preset
    current_preset = PRESETS[label]
    eps = current_preset["eps"]
    upper_track.set_ydata([1.0 + eps, 1.0 + eps])
    lower_track.set_ydata([1.0 - eps, 1.0 - eps])
    horizon_line.set_xdata([current_preset["T_horizon"], current_preset["T_horizon"]])

    slider_D.label.set_text(current_preset["d_label"])
    slider_D.valmin = current_preset["D_min"]
    slider_D.valmax = current_preset["D_max"]
    slider_D.ax.set_xlim(current_preset["D_min"], current_preset["D_max"])
    slider_D.set_val(current_preset["D_init"])

    slider_p.label.set_text(current_preset["p_label"])
    slider_p.set_val(current_preset["p_init"])
    update()


slider_D.on_changed(update)
slider_p.on_changed(update)
radio.on_clicked(select_preset)

if __name__ == "__main__":
    update()
    plt.show()