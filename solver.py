"""
Closed-Form Analytical Solver for Singular Perturbation Biological Models.

Provides O(1) vectorized trajectory evaluation and boundary-layer geometry
diagnostics without iterative root-finding overhead.
"""

import numpy as np

# Safe float64 ceiling before np.exp overflows (ln(1.8e308) ≈ 709.78)
MAX_EXP_ARG = 700.0


def y1_curve(x, D, k, c, p):
    """
    Evaluate the closed-form normalized trajectory y1(x).

    Parameters
    ----------
    x : array_like or float
        Independent variable (e.g., time, population doublings, or stress years).
    D : float
        Horizon or reserve scale parameter (must be > 1.0).
    k : float
        Baseline decay/rate constant.
    c : float
        System capacity/scaling constant.
    p : float
        Order or cooperativity exponent (must be > 0.0).

    Returns
    -------
    ndarray
        Evaluated trajectory values in float64, with points at or below the
        vertical asymptote masked as NaN.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if np.any(D <= 1.0) or np.any(p <= 0.0):
        raise ValueError("Domain error: D must be > 1.0 and p must be > 0.0.")

    # Clamp lower domain bound > 0 to prevent log(0) -> -inf or log(x < 0) -> NaN
    x_safe = np.maximum(x_arr, 1e-15)
    denom = k + (p * np.log(x_safe)) / np.log(D)
    x_asymp = D ** (-k / p)

    return np.where(x_safe <= x_asymp * 1.001, np.nan, c / denom)


def compute_closed_form_geometry(D, k, c, p, eps):
    """
    Compute exact tolerance-band entry, setpoint crossing, and flattening geometry.

    Parameters
    ----------
    D : array_like or float
        Horizon or reserve scale parameter (must be > 1.0).
    k : float
        Baseline decay/rate constant.
    c : float
        System capacity/scaling constant.
    p : array_like or float
        Order or cooperativity exponent (must be > 0.0).
    eps : float
        Half-width of the homeostatic tolerance band (must be > 0.0).

    Returns
    -------
    x_upper : ndarray or float
        Exact coordinate where trajectory enters upper tolerance (y1 = 1 + eps).
    x_cross : ndarray or float
        Exact coordinate where trajectory crosses homeostatic setpoint (y1 = 1.0).
    base_dx : ndarray or float
        Horizontal base width (x_cross - x_upper) of the boundary-layer triangle.
    angle_deg : ndarray or float
        Flattening entry angle in degrees: arctan2(eps, base_dx).
    """
    D_arr = np.asarray(D, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)

    if np.any(D_arr <= 1.0) or np.any(p_arr <= 0.0) or eps <= 0.0:
        raise ValueError("Domain error: require D > 1.0, p > 0.0, and eps > 0.0.")

    ln_D = np.log(D_arr)
    exp_upper = np.clip((ln_D * ((c / (1.0 + eps)) - k)) / p_arr, -MAX_EXP_ARG, MAX_EXP_ARG)
    exp_cross = np.clip((ln_D * (c - k)) / p_arr, -MAX_EXP_ARG, MAX_EXP_ARG)

    x_upper = np.exp(exp_upper)
    x_cross = np.exp(exp_cross)
    base_dx = np.maximum(x_cross - x_upper, 1e-15)
    angle_deg = np.degrees(np.arctan2(eps, base_dx))

    return x_upper, x_cross, base_dx, angle_deg