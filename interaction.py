"""Interaction variables.

When the effect of one feature depends on the level of another, adding
their product as an explicit interaction term lets a linear model capture
it. The R^2 jump quantifies how much signal lived in the interaction.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split


def run(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    n = 600
    x1 = rng.normal(0, 1, n)   # e.g. population density (standardized)
    x2 = rng.normal(0, 1, n)   # e.g. income level (standardized)
    y = 2 * x1 + 3 * x2 + 5 * (x1 * x2) + rng.normal(0, 1, n)

    X_plain = np.column_stack([x1, x2])
    X_inter = np.column_stack([x1, x2, x1 * x2])

    print("[interaction] y depends on x1, x2, AND x1*x2")
    for label, X in [("main effects only ", X_plain),
                     ("with x1*x2 term   ", X_inter)]:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3,
                                                  random_state=seed)
        model = LinearRegression().fit(X_tr, y_tr)
        r2 = r2_score(y_te, model.predict(X_te))
        print(f"  linear model, {label}: test R^2 = {r2:.3f}")
    print("  -> the product feature exposes the interaction effect a plain")
    print("     linear model cannot represent.")


if __name__ == "__main__":
    run()
