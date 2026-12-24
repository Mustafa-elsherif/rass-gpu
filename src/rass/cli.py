"""rass fetch | run | compare

rass fetch                                  # the trace, at a pinned commit, checked
rass run --policy fgd --mix default         # one run, with its curve
rass compare --mix "more multi-GPU" --seeds 3
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from . import sim, trace

MIXES = {
    "default": "openb_pod_list_default.csv",
    "more sharing": "openb_pod_list_gpushare100.csv",
    "more multi-GPU": "openb_pod_list_multigpu50.csv",
    "more CPU-only": "openb_pod_list_cpu250.csv",
    "GPU model constraints": "openb_pod_list_gpuspec33.csv",
}
POINTS = [0.5, 0.8, 0.9, 1.0, 1.1, 1.2]


def load(folder: Path, mix: str):
    files = trace.fetch(folder)
    nodes = trace.read_nodes(files["openb_node_list_all_node.csv"])
    pool = trace.read_tasks(files[MIXES[mix]])
    return nodes, pool, trace.distribution(pool)


def one(nodes, pool, types, policy: str, seed: int, until: float) -> list[float]:
    cap = sim.capacity(nodes)
    seq = sim.arrivals(pool, cap, until, seed)
    idx = {t: i for i, (t, _) in enumerate(types)}
    return sim.curve(seq, sim.run(nodes, types, [idx[t] for t in seq], policy, seed), cap, POINTS)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rass", description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/trace"))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("fetch", help="download and check the trace")
    for name in ("run", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--mix", choices=list(MIXES), default="default")
        p.add_argument("--seed" if name == "run" else "--seeds", type=int, default=1)
        p.add_argument(
            "--until", type=float, default=1.2, help="arrivals as a share of GPU capacity"
        )
        if name == "run":
            p.add_argument("--policy", choices=sim.POLICIES, default="fgd")
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            for name, path in trace.fetch(args.data).items():
                print(f"{name}: checked, {path.stat().st_size:,} bytes")
            return 0
        if not 0 < args.until <= 3:
            raise ValueError("--until must be between 0 and 3")
        nodes, pool, types = load(args.data, args.mix)
        if args.command == "run":
            curve = one(nodes, pool, types, args.policy, args.seed, args.until)
            print(json.dumps({"policy": args.policy, "mix": args.mix, "seed": args.seed,
                              "unallocated": dict(zip(map(str, POINTS), map(lambda x: round(x, 4), curve), strict=True))}))  # fmt: skip
            return 0
        if not 1 <= args.seeds <= 50:
            raise ValueError("--seeds must be between 1 and 50")
        print(f"GPU capacity left unallocated, {args.mix} mix, {args.seeds} seed(s)")
        print(f"{'arrivals':>12}" + "".join(f"{p:>8.0%}" for p in POINTS))
        for policy in sim.POLICIES:
            runs = [
                one(nodes, pool, types, policy, s, args.until) for s in range(1, args.seeds + 1)
            ]
            mean = [statistics.fmean(r[i] for r in runs) for i in range(len(POINTS))]
            print(f"{sim.NAMES[policy]:>12}" + "".join(f"{m:>8.1%}" for m in mean))
    except (ValueError, OSError, trace.ChecksumError) as exc:
        print(f"rass: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
