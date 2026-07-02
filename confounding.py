"""Confounding and control variables.

Ice-cream sales and air-conditioner sales are strongly correlated — but
only because temperature drives both. Controlling for the confounder
(regress both variables on temperature, correlate the residuals) makes the
spurious association vanish. This is why correlation does not imply
causation.
"""

import numpy as np


def partial_corr(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> float:
    """Correlation between x and y after removing the control variable."""
    Z = np.column_stack([np.ones_like(control), control])
    rx = x - Z @ np.linalg.lstsq(Z, x, rcond=None)[0]
    ry = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    return float(np.corrcoef(rx, ry)[0, 1])


def run(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    n = 500
    temperature = rng.uniform(10, 40, n)                     # the confounder
    ice_cream = 3.0 * temperature + rng.normal(0, 8, n)      # driven by temp
    ac_sales = 2.0 * temperature + rng.normal(0, 8, n)       # driven by temp

    raw = float(np.corrcoef(ice_cream, ac_sales)[0, 1])
    controlled = partial_corr(ice_cream, ac_sales, temperature)

    print("[confounding] ice-cream sales vs. AC sales")
    print(f"  raw correlation:                      {raw:+.3f}  (looks causal!)")
    print(f"  partial correlation (temp controlled): {controlled:+.3f}  (it wasn't)")
    print("  -> temperature is a confounder; once controlled, it becomes a")
    print("     control variable and the spurious link disappears.")


if __name__ == "__main__":
    run()
