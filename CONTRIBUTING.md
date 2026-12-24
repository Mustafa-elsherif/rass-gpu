# Contributing

```bash
make && pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest -q
```

A change to a policy in `csrc/sim.c` must be made in `src/rass/reference.py` too; `tests/test_sim.py` fails until both place every task the same. Add a policy to both, then to `POLICIES` in `sim.py`.

Report new results with all ten seeds and their intervals, as `scripts/experiment.py` does.
