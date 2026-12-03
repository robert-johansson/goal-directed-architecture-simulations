#!/usr/bin/env python3
"""Gating selection by a threshold on goal discrepancy: a two-goal illustration.

Second illustrative simulation for the manuscript. It exercises three claims
of the framework in the smallest setting that has them: goal discrepancy as
the trigger of selection, selection across goals by weighted discrepancy, and
the question of whether gating selection is good policy when selection is
costly.

Setting
    Two goals, each a target of zero on one feature. The discrepancy with
    goal i is the feature's value x_i >= 0, and its weight is v_i.
    At every step each discrepancy grows by a random amount (the environment
    is non-stationary). The agent can then serve one goal, which returns its
    discrepancy to zero, or do nothing.
    A discrepancy is costly for as long as it lasts: the cost of a step is the
    weighted discrepancy that remains after the action, sum_i v_i x_i.

Selection
    When selection runs, it takes the option expected to leave the least
    weighted discrepancy, which here is to serve the goal with the largest
    v_i x_i. A run of selection has a computational cost c.

Policies
    always on     selection runs at every step
    gated         a cheap check runs at every step, and selection runs only if
                  some goal's weighted discrepancy exceeds a threshold theta.
                  A threshold of zero is a gate that opens for any discrepancy.

The check is taken to be free. The question is which threshold gives the
least total cost per step, weighted discrepancy plus the cost of selection,
and how that threshold depends on c.

Usage
    python3 gating_sim.py                  # default setting; writes results/gating*.csv
    python3 gating_sim.py --variants       # other weights and growth rates
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Setting:
    weights: tuple[float, float] = (1.0, 0.5)  # importance of the two goals
    growth: tuple[float, float] = (0.01, 0.01)  # mean growth of each discrepancy per step
    steps: int = 200_000
    seeds: int = 5


THRESHOLDS = np.round(np.arange(0.0, 0.3001, 0.005), 3)
SELECTION_COSTS = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2)


def simulate(setting: Setting, seed: int) -> dict:
    """Run every threshold on the same sequence of growth (common random numbers)."""
    rng = np.random.default_rng(seed)
    v = np.array(setting.weights)
    n = len(THRESHOLDS)
    x = np.zeros((n, 2))  # one row per threshold
    rows = np.arange(n)
    total_discrepancy = np.zeros(n)
    selections = np.zeros(n)
    served = np.zeros((n, 2))  # how often each goal was served
    raw_at_service = np.zeros((n, 2))  # summed raw discrepancy of a goal when it was served
    for _ in range(setting.steps):
        x += rng.exponential(setting.growth, size=2)  # the same growth for every threshold
        weighted = x * v
        gate_open = weighted.max(axis=1) > THRESHOLDS  # the cheap check
        choice = weighted.argmax(axis=1)  # what selection would take
        hit = rows[gate_open]
        goal = choice[gate_open]
        raw_at_service[hit, goal] += x[hit, goal]
        served[hit, goal] += 1
        x[hit, goal] = 0.0
        selections += gate_open
        total_discrepancy += (x * v).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_raw = raw_at_service / served
    return {
        "discrepancy": total_discrepancy / setting.steps,
        "selection_share": selections / setting.steps,
        "raw_at_service": mean_raw,
    }


def run(setting: Setting, first_seed: int = 0) -> dict:
    runs = [simulate(setting, first_seed + i) for i in range(setting.seeds)]
    return {key: np.nanmean([r[key] for r in runs], axis=0) for key in runs[0]}


def best_thresholds(result: dict) -> list[dict]:
    """For each cost of selection: the threshold with the least total cost per step."""
    rows = []
    always_on = 0  # index of the threshold of zero
    for c in SELECTION_COSTS:
        total = result["discrepancy"] + c * result["selection_share"]
        k = int(np.argmin(total))
        rows.append(
            {
                "selection_cost": c,
                "best_threshold": float(THRESHOLDS[k]),
                "selection_share": float(result["selection_share"][k]),
                "weighted_discrepancy": float(result["discrepancy"][k]),
                "total_cost": float(total[k]),
                "total_cost_always_on": float(total[always_on]),
                "approximation": float("nan"),  # filled in by the caller, which knows the rate
                "raw_at_service_goal1": float(result["raw_at_service"][k, 0]),
                "raw_at_service_goal2": float(result["raw_at_service"][k, 1]),
            }
        )
    return rows


def add_approximation(setting: Setting, rows: list[dict]) -> None:
    """A rough guide to the best threshold. If the weighted discrepancy carried is about
    theta, and selection runs about rate / theta times per step, where rate is the
    weighted discrepancy that accrues per step, the total cost theta + c * rate / theta
    is least at the square root of c * rate."""
    rate = sum(v * g for v, g in zip(setting.weights, setting.growth))
    for r in rows:
        r["approximation"] = float(np.sqrt(r["selection_cost"] * rate))


def report(setting: Setting, result: dict, rows: list[dict]) -> bool:
    add_approximation(setting, rows)
    print(f"\nWeights {setting.weights}, mean growth per step {setting.growth}, "
          f"{setting.steps} steps, {setting.seeds} seeds.")
    print(f"With a threshold of zero, selection ran at {result['selection_share'][0]:.1%} of steps "
          f"and the weighted discrepancy per step was {result['discrepancy'][0]:.3f}.\n")
    header = (f"{'cost of selection':>18}{'best threshold':>16}{'sqrt(c*rate)':>14}{'selection':>11}{'weighted':>13}"
              f"{'total cost':>12}{'always on':>11}{'saving':>9}")
    print(header)
    print(f"{'':>18}{'':>16}{'':>14}{'share':>11}{'discrepancy':>13}{'':>12}{'':>11}{'':>9}")
    print("-" * len(header))
    for r in rows:
        saving = 1.0 - r["total_cost"] / r["total_cost_always_on"] if r["total_cost_always_on"] else 0.0
        print(f"{r['selection_cost']:>18.2f}{r['best_threshold']:>16.3f}{r['approximation']:>14.3f}"
              f"{r['selection_share']:>11.1%}{r['weighted_discrepancy']:>13.4f}{r['total_cost']:>12.4f}"
              f"{r['total_cost_always_on']:>11.4f}{saving:>9.0%}")
    mid = rows[3]
    print(f"\nAt the best threshold for a cost of {mid['selection_cost']}, goal 1 (weight {setting.weights[0]}) "
          f"was served at a mean raw discrepancy of {mid['raw_at_service_goal1']:.2f} and goal 2 "
          f"(weight {setting.weights[1]}) at {mid['raw_at_service_goal2']:.2f}.")
    best = [r["best_threshold"] for r in rows]
    ok = (
        best[0] == 0.0  # with free selection, nothing is gained by gating
        and all(b2 >= b1 for b1, b2 in zip(best, best[1:]))  # the best threshold rises with the cost
        and best[-1] > 0.0
        and result["selection_share"][0] > 0.999  # a gate at zero is always open
    )
    print("\nCheck (best threshold is zero when selection is free, rises with its cost, "
          f"and a gate at zero is always open): {'ok' if ok else 'DIFFERS'}\n")
    return ok


def write(result: dict, rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "gating_curve.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["threshold", "weighted_discrepancy", "selection_share"])
        for theta, d, s in zip(THRESHOLDS, result["discrepancy"], result["selection_share"]):
            writer.writerow([f"{theta:.3f}", f"{d:.5f}", f"{s:.5f}"])
    with (out / "gating_best.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


VARIANTS = (
    Setting(weights=(1.0, 1.0)),
    Setting(weights=(1.0, 0.2)),
    Setting(growth=(0.02, 0.02)),
    Setting(growth=(0.05, 0.05)),
    Setting(growth=(0.02, 0.005)),
    Setting(growth=(0.005, 0.02)),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--steps", type=int, default=Setting.steps, help="steps per run")
    parser.add_argument("--seeds", type=int, default=Setting.seeds, help="number of runs")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results", help="output folder")
    parser.add_argument("--variants", action="store_true", help="run other weights and growth rates instead")
    args = parser.parse_args()

    if args.variants:
        all_ok = True
        for variant in VARIANTS:
            setting = Setting(variant.weights, variant.growth, args.steps, args.seeds)
            result = run(setting)
            all_ok = report(setting, result, best_thresholds(result)) and all_ok
        return 0 if all_ok else 1

    setting = Setting(steps=args.steps, seeds=args.seeds)
    result = run(setting)
    rows = best_thresholds(result)
    ok = report(setting, result, rows)
    write(result, rows, args.out)
    print(f"Written to {args.out / 'gating_curve.csv'} and {args.out / 'gating_best.csv'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
