"""Alibaba's 2023 GPU cluster trace: 1,523 nodes and 8,152 tasks, read from a pinned commit.

The trace accompanies Weng et al., "Beware of Fragmentation: Scheduling GPU-Sharing Workloads
with Fragmentation Gradient Descent", USENIX ATC 2023. Alibaba asks that it be used for
research or study. Each file is checked against a pinned SHA-256 before it is read.
"""

from __future__ import annotations

import csv
import hashlib
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

COMMIT = "3858992ca41bf92082e6d6522ddf0bebd14e838b"
URL = f"https://raw.githubusercontent.com/alibaba/clusterdata/{COMMIT}/cluster-trace-gpu-v2023/csv/{{name}}"
SHA256 = {
    "openb_node_list_all_node.csv": "5a85c2af79c66a1efff8bbcbda430400aae56d8431370d738480967e1a9c6b15",
    "openb_pod_list_default.csv": "1ee7ed79c27a3b0861cda8ddba86a004c6aba904caafa329a76ae93ca63834a8",
    "openb_pod_list_gpushare100.csv": "12dbc07d6a49bf8641e2275a2ff5bf7be74b5df7d148d531e135b140b95f9a3d",
    "openb_pod_list_multigpu50.csv": "206f2f5959db30ecb7c44e7f13197c8ec50b7a35558ad3777cc3662ef0fe5373",
    "openb_pod_list_cpu250.csv": "134c21ff96d57533df8a37b67632972884fec9396e77cd0898ddc370cc8e607d",
    "openb_pod_list_gpuspec33.csv": "eca4f746db1e5b25864ad021b55ece3943e101a3ebd4574d09dcb95c46117652",
}
FULL = 1000


class ChecksumError(RuntimeError):
    """A trace file is not the one that was pinned."""


@dataclass(frozen=True, slots=True)
class Node:
    name: str
    cpu: int  # milli-CPU
    mem: int  # MiB
    gpus: int
    model: str  # "" for a node without GPUs


@dataclass(frozen=True, slots=True)
class Task:
    cpu: int
    mem: int
    gpus: int  # 0 to 8
    milli: int  # thousandths of one GPU when gpus == 1, else 1000
    spec: tuple[str, ...]  # GPU models it may run on; empty means any

    @property
    def gpu_milli(self) -> int:
        return self.gpus * (self.milli if self.gpus == 1 else FULL)


def fetch(folder: Path, names: list[str] | None = None) -> dict[str, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in names or list(SHA256):
        path = folder / name
        if not path.exists():
            url = URL.format(name=name)
            if not url.startswith("https://"):
                raise ValueError("only https sources are read")
            partial = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=120) as r, partial.open("wb") as f:  # noqa: S310
                f.write(r.read())
            partial.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
            raise ChecksumError(f"{name} does not match its pinned SHA-256")
        out[name] = path
    return out


def read_nodes(path: Path) -> list[Node]:
    with path.open(newline="") as f:
        return [Node(r["sn"], int(r["cpu_milli"]), int(r["memory_mib"]), int(r["gpu"]), r["model"])
                for r in csv.DictReader(f)]  # fmt: skip


def read_tasks(path: Path) -> list[Task]:
    tasks = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            gpus = int(r["num_gpu"])
            milli = int(r["gpu_milli"]) if gpus == 1 else (FULL if gpus else 0)
            spec = tuple(
                s for s in (r.get("gpu_spec") or "").split("|") if s
            )  # absent in some files
            tasks.append(Task(int(r["cpu_milli"]), int(r["memory_mib"]), gpus, milli, spec))
    return tasks


def distribution(tasks: list[Task]) -> list[tuple[Task, float]]:
    """Each distinct task shape with its share of the trace, most common first."""
    counts = Counter(tasks)
    return [(t, n / len(tasks)) for t, n in counts.most_common()]
