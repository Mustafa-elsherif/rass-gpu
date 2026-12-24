"""All the results: five policies on five workload mixes, ten seeds each, and how much FGD needs to
know about the mix it will face. Writes docs/results.json and docs/site/replay.json.
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter
from pathlib import Path

from rass import sim, trace

ROOT = Path(__file__).resolve().parent.parent
MIXES = {
    "default": "openb_pod_list_default.csv",
    "more sharing": "openb_pod_list_gpushare100.csv",
    "more multi-GPU": "openb_pod_list_multigpu50.csv",
    "more CPU-only": "openb_pod_list_cpu250.csv",
    "GPU model constraints": "openb_pod_list_gpuspec33.csv",
}
SEEDS = range(1, 11)
UNTIL = 1.3
WINDOWS = (25, 50, 100, 250, 500, 1000, 2000)
POINTS = [round(0.025 * i, 3) for i in range(int(UNTIL / 0.025) + 1)]


def ci(values: list[float]) -> list[float]:
    """Mean and a normal 95% interval over seeds."""
    m = statistics.fmean(values)
    h = 1.96 * statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else 0.0
    return [round(m, 5), round(m - h, 5), round(m + h, 5)]


def index_of(types: list[tuple[trace.Task, float]]) -> dict[trace.Task, int]:
    return {t: i for i, (t, _) in enumerate(types)}


def main() -> None:
    started = time.perf_counter()
    files = trace.fetch(ROOT / "data" / "trace")
    nodes = trace.read_nodes(files["openb_node_list_all_node.csv"])
    cap = sim.capacity(nodes)
    default = trace.read_tasks(files[MIXES["default"]])
    results: dict = {"nodes": len(nodes), "gpus": cap // trace.FULL, "seeds": len(SEEDS),
                     "points": POINTS, "mixes": {}}  # fmt: skip
    for mix, name in MIXES.items():
        pool = trace.read_tasks(files[name])
        own = trace.distribution(pool)
        # Every shape that can arrive must be known to the simulator; weights decide what FGD expects.
        shapes = [t for t, _ in own] + [
            t for t, _ in trace.distribution(default) if t not in set(x for x, _ in own)
        ]
        weights = {
            "own": dict(own),
            "default": dict(trace.distribution(default)),
        }
        curves: dict[str, list[list[float]]] = {}
        failed_first: dict[str, list[float]] = {}
        for seed in SEEDS:
            seq = sim.arrivals(pool, cap, UNTIL, seed)
            early = Counter(seq[:500])
            variants = {p: ("own", p) for p in sim.POLICIES}
            if mix != "default":
                variants["FGD, expects the default mix"] = ("default", "fgd")
            variants["FGD, learns the mix from the first 500 tasks"] = ("early", "fgd")
            for label, (source, policy) in variants.items():
                w = {t: n / 500 for t, n in early.items()} if source == "early" else weights[source]
                types = [(t, w.get(t, 0.0)) for t in shapes]
                idx = index_of(types)
                r = sim.run(nodes, types, [idx[t] for t in seq], policy, seed)
                key = sim.NAMES.get(label, label)
                curves.setdefault(key, []).append(sim.curve(seq, r, cap, POINTS))
                first = next((i for i, p in enumerate(r.placements) if p[0] < 0), len(seq))
                failed_first.setdefault(key, []).append(sum(t.gpu_milli for t in seq[:first]) / cap)
        block = {"tasks": len(pool), "shapes": len(own),
                 "gpu_share_of_tasks": round(sum(t.gpus > 0 for t in pool) / len(pool), 4),
                 "policies": {}}  # fmt: skip
        at = {p: POINTS.index(p) for p in (1.0, 1.2)}
        for key, runs in curves.items():
            block["policies"][key] = {
                "curve": [
                    round(statistics.fmean(r[i] for r in runs), 5) for i in range(len(POINTS))
                ],
                "unallocated_at_100": ci([r[at[1.0]] for r in runs]),
                "unallocated_at_120": ci([r[at[1.2]] for r in runs]),
                "first_refusal_at": ci(failed_first[key]),
            }
            print(
                f"{mix:22s} {key:46s} at 100%: {block['policies'][key]['unallocated_at_100']}",
                flush=True,
            )
        results["mixes"][mix] = block
    # How many arrivals does FGD need to learn the mix? Only where it matters: model constraints.
    pool = trace.read_tasks(files[MIXES["GPU model constraints"]])
    shapes = [t for t, _ in trace.distribution(pool)]
    window: dict[int, list[float]] = {}
    for seed in SEEDS:
        seq = sim.arrivals(pool, cap, UNTIL, seed)
        for n in WINDOWS:
            early = Counter(seq[:n])
            types = [(t, early.get(t, 0) / n) for t in shapes]
            idx = index_of(types)
            r = sim.run(nodes, types, [idx[t] for t in seq], "fgd", seed)
            window.setdefault(n, []).append(sim.curve(seq, r, cap, [1.0])[0])
    results["learning_window"] = {str(n): ci(v) for n, v in window.items()}
    print("learning window", results["learning_window"], flush=True)
    results["seconds"] = round(time.perf_counter() - started)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "results.json").write_text(json.dumps(results, indent=1) + "\n")

    # One run of each policy on the default mix, for the page to replay.
    types = trace.distribution(default)
    idx = index_of(types)
    seq = sim.arrivals(default, cap, UNTIL, 1)
    ids = sorted({n.model for n in nodes})
    replay = {"nodes": [[n.gpus, ids.index(n.model), n.cpu, n.mem] for n in nodes], "models": ids,
              "shapes": [[t.cpu, t.mem, t.gpus, t.milli] for t, _ in types],
              "arrivals": [idx[t] for t in seq], "capacity": cap, "runs": {}}  # fmt: skip
    for policy in ("random", "bestfit", "fgd"):
        r = sim.run(nodes, types, replay["arrivals"], policy, 1)
        replay["runs"][sim.NAMES[policy]] = [[node, mask] for node, mask in r.placements]
    site = ROOT / "docs" / "site"
    site.mkdir(parents=True, exist_ok=True)
    (site / "replay.json").write_text(json.dumps(replay, separators=(",", ":")) + "\n")
    print(f"done in {results['seconds']} s")


if __name__ == "__main__":
    main()
