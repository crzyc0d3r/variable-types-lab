"""Run all four variable-type experiments.

Usage:  python main.py
"""

import confounding
import interaction
import lag_leakage
import stationarity


def main() -> None:
    print("=" * 72)
    confounding.run()
    print("=" * 72)
    interaction.run()
    print("=" * 72)
    stationarity.run()
    print("=" * 72)
    lag_leakage.run()
    print("=" * 72)


if __name__ == "__main__":
    main()
