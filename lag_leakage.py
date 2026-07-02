"""Lagged variables vs. leaky variables.

A lagged feature (yesterday's value) is legitimate: it exists at prediction
time. A forward-shifted feature (tomorrow's value) is leaky: it produces a
spectacular validation score and is impossible to compute in production.
The absurdly high R^2 is the tell.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


def make_series(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.8 * y[t - 1] + rng.normal(0, 1)
    return y


def evaluate(X: np.ndarray, y: np.ndarray, split: float = 0.7) -> float:
    """Chronological split — never shuffle time series."""
    cut = int(len(y) * split)
    model = LinearRegression().fit(X[:cut], y[:cut])
    return r2_score(y[cut:], model.predict(X[cut:]))


def run(seed: int = 0) -> None:
    y = make_series(1200, seed)
    # Align a target window that has both a past and a future neighbor.
    target = y[1:-1]
    lag_feature = y[:-2][:, None]     # y_{t-1}: available at prediction time
    leaky_feature = y[2:][:, None]    # y_{t+1}: does not exist yet!

    r2_lag = evaluate(lag_feature, target)
    r2_leak = evaluate(leaky_feature, target)

    print("[lag vs. leakage] predicting y_t")
    print(f"  lagged feature  y_(t-1): test R^2 = {r2_lag:.3f}   (honest)")
    print(f"  forward feature y_(t+1): test R^2 = {r2_leak:.3f}   (leaky!)")
    print("  -> both look like 'just another column' in a dataframe, but the")
    print("     forward-shifted one uses information from the future. It")
    print("     inflates offline metrics and fails the moment the model is")
    print("     deployed, because tomorrow's value cannot be observed today.")


if __name__ == "__main__":
    run()
