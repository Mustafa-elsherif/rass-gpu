"""Run the C simulator on a cluster and an arrival sequence, and read back every placement."""

from __future__ import annotations

import os
import random
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .trace import FULL, Node, Task

POLICIES = ("random", "bestfit", "dotprod", "packing", "clustering", "fgd")
NAMES = {"random": "Random", "bestfit": "Best fit", "dotprod": "Dot product",
         "packing": "GPU packing", "clustering": "Clustering", "fgd": "FGD"}  # fmt: skip


def binary() -> str:
    """The simulator: RASS_SIM, then one beside the package, then one on the PATH."""
    for path in (os.environ.get("RASS_SIM"), Path(__file__).resolve().parents[2] / "rass-sim",
                 shutil.which("rass-sim")):  # fmt: skip
        if path and Path(path).is_file() and os.access(path, os.X_OK):
            return str(path)
    raise FileNotFoundError("rass-sim not found: build it with `make` or set RASS_SIM")


@dataclass(frozen=True)
class Run:
    placements: list[tuple[int, int]]  # (node, GPU bit mask) per arrival; node -1 if it did not fit
    allocated: int  # GPU milli placed in the end


def models(nodes: list[Node]) -> list[str]:
    return sorted({n.model for n in nodes})


def arrivals(pool: list[Task], capacity_milli: int, share: float, seed: int) -> list[Task]:
    """Tasks drawn from the pool with replacement until their GPU demand reaches `share` of capacity."""
    rng = random.Random(seed)  # noqa: S311 (a reproducible experiment, not a secret)
    out, demand = [], 0
    while demand < share * capacity_milli:
        t = rng.choice(pool)
        out.append(t)
        demand += t.gpu_milli
    return out


def encode(nodes: list[Node], types: list[tuple[Task, float]], sequence: list[int]) -> str:
    ids = {m: i for i, m in enumerate(models(nodes))}
    lines = [f"{len(nodes)} {len(types)} {len(sequence)}"]
    lines += [f"{n.cpu} {n.mem} {n.gpus} {ids[n.model]}" for n in nodes]
    for t, w in types:
        mask = 0
        for s in t.spec:
            mask |= 1 << ids[s] if s in ids else 0
        if t.spec and not mask:
            mask = 1 << 31  # a model no node has: never fits
        lines.append(f"{t.cpu} {t.mem} {t.gpus} {t.milli if t.gpus else 0} {mask} {w!r}")
    lines += [str(k) for k in sequence]
    return "\n".join(lines) + "\n"


def run(nodes: list[Node], types: list[tuple[Task, float]], sequence: list[int], policy: str,
        seed: int = 0) -> Run:  # fmt: skip
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    out = subprocess.run([binary(), policy, str(seed)], input=encode(nodes, types, sequence),  # noqa: S603
                         capture_output=True, text=True, check=True, timeout=3600)  # fmt: skip
    lines = out.stdout.split("\n")
    placements = [
        tuple(map(int, line.split())) for line in lines if line and not line.startswith("end")
    ]
    end = next(line for line in lines if line.startswith("end"))
    return Run(placements, int(end.split()[1]))


def curve(tasks: list[Task], run_: Run, capacity_milli: int, points: list[float]) -> list[float]:
    """Share of GPU capacity left unallocated when arrivals reach each point of capacity."""
    out, arrived, placed, i = [], 0, 0, 0
    for p in points:
        while i < len(tasks) and arrived + tasks[i].gpu_milli <= p * capacity_milli:
            arrived += tasks[i].gpu_milli
            if run_.placements[i][0] >= 0:
                placed += tasks[i].gpu_milli
            i += 1
        out.append(1 - placed / capacity_milli)
    return out


def capacity(nodes: list[Node]) -> int:
    return sum(n.gpus for n in nodes) * FULL
