# Variable roles in machine learning

Datasets contain far more variable *roles* than just "features" and
"target". This lab makes the trickier roles tangible with four small,
seeded synthetic experiments — each one prints a number that tells the
story on its own.

| Experiment | Variable types demonstrated | The punchline number |
|------------|-----------------------------|----------------------|
| `confounding.py` | confounding + control variables | correlation of ~0.9 collapses to ~0 once the confounder is controlled |
| `interaction.py` | interaction variables | test R² jumps sharply when the $`x_1x_2`$ product term is added |
| `stationarity.py` | stationary vs. non-stationary variables | price mean/std drift between halves; returns stay stable |
| `lag_leakage.py` | lagged vs. leaky variables | lag-1 feature gives an honest R²; the forward-shifted feature scores near-perfectly — the classic leakage red flag |

Also covered implicitly: independent/dependent variables (every experiment
has features and a target) and why "correlation does not imply causation"
(the confounding demo).

## Code map

| File | Responsibility |
|------|----------------|
| `confounding.py` | Temperature drives both ice-cream and AC sales; computes raw vs. partial correlation (residualization) |
| `interaction.py` | Linear regression with and without an explicit product feature; compares held-out R² |
| `stationarity.py` | Random-walk price vs. its returns; compares first-half/second-half mean and std |
| `lag_leakage.py` | AR(1) series; chronological-split evaluation with a legitimate lag feature vs. a future-shifted (leaky) feature |
| `main.py` | Runs all four experiments in sequence |

## Data flow

![Variable roles in machine learning workflow from Seeded numpy RNG to main.py](docs/architecture.svg)

## Run it

```bash
pip install -r requirements.txt
python main.py            # all four experiments
python lag_leakage.py     # or any single one
```

Everything is seeded, offline, and finishes in a couple of seconds on CPU.

## Why it matters

- **Confounders** manufacture correlations that vanish under control —
  the difference between an insight and an embarrassment in an A/B readout.
- **Interaction terms** are the cheapest nonlinearity you can hand a
  linear model, and studying them often surfaces real domain structure.
- **Non-stationary features** (raw prices, cumulative counters) violate
  the i.i.d. assumptions most learners make; relative changes usually don't.
- **Leaky variables** are the most expensive of all: they look like free
  accuracy offline and cost you the model in production. Suspiciously
  perfect validation scores are a bug report, not a win.
