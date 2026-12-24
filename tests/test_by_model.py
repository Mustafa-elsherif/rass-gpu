import importlib.util
from pathlib import Path

from rass import sim
from rass.trace import Node, Task

spec = importlib.util.spec_from_file_location(
    "by_model", Path(__file__).resolve().parents[1] / "scripts" / "by_model.py"
)
by_model = importlib.util.module_from_spec(spec)
spec.loader.exec_module(by_model)


def test_idle_share_is_counted_per_model_up_to_full_load():
    nodes = [Node("a", 8000, 8192, 2, "T4"), Node("b", 8000, 8192, 2, "P100")]
    half, whole = Task(1000, 1024, 1, 500, ()), Task(1000, 1024, 1, 1000, ())
    seq = [whole, half, whole, whole]
    run = sim.Run([(0, 1), (0, 2), (1, 1), (1, 2)], 3500)
    idle = by_model.idle_by_model(nodes, seq, run, 3000)  # the last task arrives past full load
    assert idle == {"T4": 0.25, "P100": 0.5}
