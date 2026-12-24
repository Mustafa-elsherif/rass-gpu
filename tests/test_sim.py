import random

import pytest

from rass import reference, sim
from rass.trace import Node, Task

NODES = [Node("a", 32000, 131072, 2, "T4"), Node("b", 64000, 262144, 8, "V100M16"),
         Node("c", 16000, 65536, 0, ""), Node("d", 96000, 393216, 4, "T4"),
         Node("e", 8000, 32768, 1, "P100")]  # fmt: skip
TYPES = [(Task(4000, 16384, 1, 1000, ()), 0.4), (Task(2000, 8192, 1, 500, ()), 0.25),
         (Task(1000, 4096, 1, 250, ()), 0.15), (Task(8000, 32768, 0, 0, ()), 0.1),
         (Task(16000, 65536, 4, 1000, ()), 0.05), (Task(2000, 8192, 1, 700, ("T4",)), 0.05)]  # fmt: skip


def sequence(seed: int, n: int = 60) -> list[int]:
    rng = random.Random(seed)
    return rng.choices(range(len(TYPES)), weights=[w for _, w in TYPES], k=n)


@pytest.mark.parametrize("policy", ["bestfit", "dotprod", "packing", "clustering", "fgd"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_c_simulator_places_exactly_as_the_python_reference(policy, seed):
    seq = sequence(seed)
    assert sim.run(NODES, TYPES, seq, policy).placements == reference.simulate(
        NODES, TYPES, seq, policy
    )


def test_no_node_is_ever_given_more_than_it_has():
    seq = sequence(4, 200)
    for policy in sim.POLICIES:
        r = sim.run(NODES, TYPES, seq, policy, seed=9)
        used = {i: [0, 0, [0] * n.gpus] for i, n in enumerate(NODES)}
        for k, (node, mask) in zip(seq, r.placements, strict=True):
            if node < 0:
                continue
            t, u = TYPES[k][0], used[node]
            u[0] += t.cpu
            u[1] += t.mem
            for g in range(NODES[node].gpus):
                if mask >> g & 1:
                    u[2][g] += t.milli if t.milli < 1000 else 1000
            assert bin(mask).count("1") == t.gpus
            if t.spec:
                assert NODES[node].model in t.spec
        for i, (cpu, mem, gpus) in used.items():
            assert cpu <= NODES[i].cpu and mem <= NODES[i].mem and all(g <= 1000 for g in gpus)


def test_random_is_reproducible_with_its_seed():
    seq = sequence(5)
    assert sim.run(NODES, TYPES, seq, "random", 3) == sim.run(NODES, TYPES, seq, "random", 3)
    assert sim.run(NODES, TYPES, seq, "random", 3) != sim.run(NODES, TYPES, seq, "random", 4)


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        sim.run(NODES, TYPES, [0], "first-come")
    bad = [(Task(1, 1, 9, 1000, ()), 1.0)]
    with pytest.raises(Exception):  # noqa: B017 (the simulator exits with an error)
        sim.run(NODES, bad, [0], "bestfit")


def test_curve_counts_only_placed_gpus():
    tasks = [TYPES[0][0]] * 3
    run = sim.Run([(0, 1), (-1, 0), (1, 1)], 2000)
    assert sim.curve(tasks, run, 10_000, [0.1, 0.2, 0.3]) == pytest.approx([0.9, 0.9, 0.8])
