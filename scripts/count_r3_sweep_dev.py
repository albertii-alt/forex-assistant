"""Print development-only R3-SWEEP plan counts and stop-distance summaries."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.data.loader import load_candles_10y
from src.data.splits import HOLDOUT_START, development_set
from src.strategies.round3_sweep import (
    count_r3_sweep,
    find_r3_sweep_plans,
    r3_sweep_funnel,
)


def format_count_report(
    funnel: dict[str, int],
    counts: dict[str, Any],
    stop_pips: np.ndarray,
) -> str:
    """Format structure-only R3-SWEEP counts and stop distances."""
    lines = ["R3-SWEEP development count (development set only)"]
    for key, value in funnel.items():
        lines.append(f"{key}: {value}")
    lines.append(f"plans: {counts['plans']}")
    lines.append(f"long: {counts['long']}")
    lines.append(f"short: {counts['short']}")
    lines.append("per_year:")
    for year, count in sorted(counts["per_year"].items()):
        lines.append(f"{year}: {count}")
    if len(stop_pips):
        median = float(np.percentile(stop_pips, 50))
        p10 = float(np.percentile(stop_pips, 10))
        p90 = float(np.percentile(stop_pips, 90))
    else:
        median = p10 = p90 = 0.0
    lines.append(f"stop distance pips median: {median:.6f}")
    lines.append(f"stop distance pips p10: {p10:.6f}")
    lines.append(f"stop distance pips p90: {p90:.6f}")
    gate = "MET" if counts["plans"] >= 130 else "NOT MET"
    lines.append(f"COUNT GATE (>= 130 development plans): {gate}")
    return "\n".join(lines)


def main() -> None:
    candles = load_candles_10y()
    dev = development_set(candles)
    if len(dev) and dev.index[-1] >= HOLDOUT_START:
        raise ValueError("development set reaches the holdout boundary")

    funnel = r3_sweep_funnel(dev)
    counts = count_r3_sweep(dev)
    plans = find_r3_sweep_plans(dev)
    distances: list[float] = []
    for plan in plans.to_dict(orient="records"):
        entry_price = plan["entry_price"]
        if pd.isna(entry_price):
            entry_price = dev.loc[plan["start_time"], "open"]
        distances.append(abs(float(entry_price) - plan["stop_price"]) / 0.0001)

    print(f"first timestamp: {dev.index.min()}")
    print(f"last timestamp: {dev.index.max()}")
    print(f"candle count: {len(dev)}")
    print(format_count_report(funnel, counts, np.asarray(distances, dtype="float64")))


if __name__ == "__main__":
    main()
