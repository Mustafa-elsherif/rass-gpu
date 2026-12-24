"""Run seed 1 of FGD and best fit on the default mix and compare with docs/results.json.

The recorded figures are means over ten seeds, so one seed must land inside a loose band.
"""

import json
import sys
from pathlib import Path

from rass import cli

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    recorded = json.loads((ROOT / "docs" / "results.json").read_text())["mixes"]["default"][
        "policies"
    ]
    nodes, pool, types = cli.load(ROOT / "data" / "trace", "default")
    worst = 0.0
    for policy, name in (("fgd", "FGD"), ("bestfit", "Best fit")):
        got = cli.one(nodes, pool, types, policy, 1, 1.2)[cli.POINTS.index(1.0)]
        want = recorded[name]["unallocated_at_100"][0]
        print(f"{name}: {got:.4f} against a ten-seed mean of {want:.4f}")
        worst = max(worst, abs(got - want))
    sys.exit(0 if worst < 0.01 else 1)
