"""The same placement rules in plain Python, slow and obvious, to check the C simulator against.

Only for small clusters: it recomputes everything for every task.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .trace import FULL, Node, Task


@dataclass
class State:
    node: Node
    model_id: int
    cpu_free: int = 0
    mem_free: int = 0
    free: list[int] = field(default_factory=list)

    @classmethod
    def of(cls, node: Node, model_id: int) -> State:
        return cls(node, model_id, node.cpu, node.mem, [FULL] * node.gpus)


def fits(s: State, t: Task, allowed: set[int] | None) -> bool:
    if s.cpu_free < t.cpu or s.mem_free < t.mem:
        return False
    if t.gpus == 0:
        return True
    if allowed is not None and s.model_id not in allowed:
        return False
    if t.milli < FULL:
        return any(f >= t.milli for f in s.free)
    return sum(f == FULL for f in s.free) >= t.gpus


def fragment(s: State, t: Task, allowed: set[int] | None) -> int:
    if not fits(s, t, allowed):
        return sum(s.free)
    if t.gpus == 0:
        return 0
    limit = t.milli if t.milli < FULL else FULL
    return sum(f for f in s.free if f < limit)


def expected(s: State, types: list[tuple[Task, float, set[int] | None]]) -> float:
    if not s.node.gpus:
        return 0.0
    return sum(w * fragment(s, t, a) for t, w, a in types)


def candidates(s: State, t: Task) -> list[list[int]]:
    if t.gpus == 0:
        return [[]]
    if t.milli < FULL:
        seen, out = set(), []
        for g, f in enumerate(s.free):
            if f >= t.milli and f not in seen:
                seen.add(f)
                out.append([g])
        return out
    return [[g for g, f in enumerate(s.free) if f == FULL][: t.gpus]]


def place(s: State, t: Task, gpus: list[int], sign: int = 1) -> None:
    s.cpu_free -= sign * t.cpu
    s.mem_free -= sign * t.mem
    for g in gpus:
        s.free[g] -= sign * (t.milli if t.milli < FULL else FULL)


def leftover(s: State, t: Task) -> float:
    v = (s.cpu_free - t.cpu) / s.node.cpu + (s.mem_free - t.mem) / s.node.mem
    if s.node.gpus:
        v += (sum(s.free) - t.gpu_milli) / (FULL * s.node.gpus)
    return v


def best_fit_gpu(s: State, t: Task, cands: list[list[int]]) -> list[int]:
    if t.gpus == 0 or t.milli >= FULL:
        return cands[0]
    return min(cands, key=lambda c: s.free[c[0]])


def simulate(nodes: list[Node], types: list[tuple[Task, float]], sequence: list[int],
             policy: str) -> list[tuple[int, int]]:  # fmt: skip
    """Placements, as (node, GPU mask), for every policy but random."""
    names = sorted({n.model for n in nodes})
    ids = {m: i for i, m in enumerate(names)}
    states = [State.of(n, ids[n.model]) for n in nodes]
    total = sum(w for _, w in types)
    typed = [
        (t, w / total, {ids[x] for x in t.spec if x in ids} if t.spec else None) for t, w in types
    ]
    out, hosted = [], {}
    for k in sequence:
        t, _, allowed = typed[k]
        best, bs, tie, pick = -1, float("inf"), float("inf"), []
        for i, s in enumerate(states):
            if not fits(s, t, allowed):
                continue
            cands = candidates(s, t)
            second = 0.0
            if policy == "fgd":
                before, score, gpus = expected(s, typed), float("inf"), cands[0]
                for c in cands:
                    place(s, t, c)
                    d = expected(s, typed) - before
                    place(s, t, c, -1)
                    if d < score - 1e-9:
                        score, gpus = d, c
                second = leftover(s, t)
            else:
                gpus = best_fit_gpu(s, t, cands)
                if policy == "bestfit":
                    score = leftover(s, t)
                elif policy == "dotprod":
                    g = (t.gpu_milli / (FULL * s.node.gpus) * sum(s.free) / (FULL * s.node.gpus)
                         if s.node.gpus else 0.0)  # fmt: skip
                    score = -(t.cpu / s.node.cpu * s.cpu_free / s.node.cpu
                              + t.mem / s.node.mem * s.mem_free / s.node.mem + g)  # fmt: skip
                elif policy == "clustering":
                    score = -hosted.get((k, i), 0)
                    second = leftover(s, t)
                elif policy == "packing":
                    shared = bool(t.gpus and t.milli < FULL and s.free[gpus[0]] < FULL)
                    score = -(2 * shared + (s.cpu_free < s.node.cpu))
                    second = leftover(s, t)
                else:
                    raise ValueError(policy)
            if score < bs - 1e-9 or (score < bs + 1e-9 and second < tie - 1e-9):
                best, bs, tie, pick = i, score, second, gpus
        if best < 0:
            out.append((-1, 0))
            continue
        place(states[best], t, pick)
        hosted[k, best] = hosted.get((k, best), 0) + 1
        out.append((best, sum(1 << g for g in pick)))
    return out
