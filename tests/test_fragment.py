"""Fragmentation as the FGD paper defines it, on hand-made nodes."""

import pytest

from rass import reference
from rass.trace import Node, Task

NODE = Node("n", 32000, 131072, 4, "T4")


def state(free, cpu_free=32000):
    s = reference.State.of(NODE, 0)
    s.free, s.cpu_free = list(free), cpu_free
    return s


@pytest.mark.parametrize(("free", "task", "expected"), [
    ([1000, 1000, 1000, 1000], Task(1000, 1024, 1, 500, ()), 0),      # an empty node wastes nothing
    ([300, 1000, 600, 0], Task(1000, 1024, 1, 500, ()), 300),         # only the 300 card is too small
    ([300, 1000, 600, 0], Task(1000, 1024, 1, 1000, ()), 900),        # whole-card tasks cannot use shared cards
    ([300, 1000, 600, 0], Task(1000, 1024, 2, 1000, ()), 1900),       # two whole cards needed, one free: no fit
    ([300, 1000, 600, 0], Task(1000, 1024, 0, 0, ()), 0),             # a CPU-only task needs no GPU
    ([300, 400, 600, 0], Task(1000, 1024, 1, 700, ()), 1300),         # it fits nowhere: everything is a fragment
])  # fmt: skip
def test_fragment_of_one_task_shape(free, task, expected):
    assert reference.fragment(state(free), task, None) == expected


def test_a_node_out_of_cpu_is_all_fragment():
    s = state([1000, 1000, 1000, 1000], cpu_free=500)
    assert reference.fragment(s, Task(1000, 1024, 1, 100, ()), None) == 4000


def test_a_task_bound_to_another_gpu_model_sees_only_fragments():
    s = state([1000, 1000, 500, 0])
    assert reference.fragment(s, Task(1000, 1024, 1, 300, ("V100M16",)), {5}) == 2500


def test_expected_fragmentation_weighs_the_shapes():
    s = state([300, 1000, 600, 0])
    shapes = [(Task(1000, 1024, 1, 500, ()), 0.5, None), (Task(1000, 1024, 1, 1000, ()), 0.5, None)]
    assert reference.expected(s, shapes) == pytest.approx(0.5 * 300 + 0.5 * 900)
