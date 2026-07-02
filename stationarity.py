"""Stationary vs. non-stationary variables.

A random-walk price series is non-stationary: its mean and variance change
over time, which violates the identically-distributed assumption most
statistical learners make. Expressing the same information as relative
changes (returns) restores stationarity — which is why features are built
on returns, not raw prices.
"""

import numpy as np


def half_stats(x: np.ndarray) -> tuple[tuple[float, float], tuple[float, float]]:
    h = len(x) // 2
    first, second = x[:h], x[h:]
    return ((float(first.mean()), float(first.std())),
            (float(second.mean()), float(second.std())))


def run(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    n = 2000
    returns = rng.normal(0.0005, 0.01, n)          # stationary by construction
    price = 100 * np.exp(np.cumsum(returns))       # non-stationary random walk

    (pm1, ps1), (pm2, ps2) = half_stats(price)
    (rm1, rs1), (rm2, rs2) = half_stats(returns)

    print("[stationarity] raw price vs. relative changes (returns)")
    print(f"  price   -- 1st half: mean={pm1:8.2f} std={ps1:6.2f} | "
          f"2nd half: mean={pm2:8.2f} std={ps2:6.2f}   <- drifts")
    print(f"  returns -- 1st half: mean={rm1:8.5f} std={rs1:6.4f} | "
          f"2nd half: mean={rm2:8.5f} std={rs2:6.4f}   <- stable")
    print("  -> use relative changes (or differences) of a non-stationary")
    print("     variable as features, not its raw values.")


if __name__ == "__main__":
    run()
