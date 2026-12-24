"""Where the idle GPUs are: for best fit and FGD at full load, the idle share of each GPU model.

Ten seeds on the default mix; writes docs/by_model.json.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

from rass import sim, trace

ROOT = Path(__file__).resolve().parent.parent


def idle_by_model(nodes, seq, run, cap) -> dict[str, float]:
    free = [[trace.FULL] * n.gpus for n in nodes]
    arrived = 0
    for t, (node, mask) in zip(seq, run.placements, strict=True):
        if arrived + t.gpu_milli > cap:
            break
        arrived += t.gpu_milli
        if node >= 0:
            for g in range(nodes[node].gpus):
                if mask >> g & 1:
                    free[node][g] -= t.milli if t.gpus == 1 else trace.FULL
    total, idle = defaultdict(int), defaultdict(int)
    for n, f in zip(nodes, free, strict=True):
        if n.gpus:
            total[n.model] += n.gpus * trace.FULL
            idle[n.model] += sum(f)
    return {m: idle[m] / total[m] for m in total}


if __name__ == "__main__":
    files = trace.fetch(ROOT / "data" / "trace")
    nodes = trace.read_nodes(files["openb_node_list_all_node.csv"])
    pool = trace.read_tasks(files["openb_pod_list_default.csv"])
    types = trace.distribution(pool)
    idx = {t: i for i, (t, _) in enumerate(types)}
    cap = sim.capacity(nodes)
    out: dict = {}
    for policy in ("bestfit", "fgd"):
        runs = []
        for seed in range(1, 11):
            seq = sim.arrivals(pool, cap, 1.3, seed)
            runs.append(
                idle_by_model(
                    nodes, seq, sim.run(nodes, types, [idx[t] for t in seq], policy, seed), cap
                )
            )
        out[sim.NAMES[policy]] = {
            m: round(statistics.fmean(r[m] for r in runs), 4) for m in runs[0]
        }
    counts = defaultdict(int)
    for n in nodes:
        counts[n.model] += n.gpus
    out["gpus"] = {m: c for m, c in counts.items() if c}
    (ROOT / "docs" / "by_model.json").write_text(json.dumps(out, indent=1) + "\n")
    for m in sorted(out["gpus"], key=lambda m: -out["gpus"][m]):
        print(
            f"{m:8s} {out['gpus'][m]:5d} GPUs  best fit {out['Best fit'][m]:6.1%}  FGD {out['FGD'][m]:6.1%}"
        )
