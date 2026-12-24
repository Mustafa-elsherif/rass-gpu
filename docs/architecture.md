# Architecture

```
trace (pinned, checked) ──► trace.py ──► sim.py ──stdin──► rass-sim (C) ──stdout──► placements
                                            │                                        │
                                            └──── curves, ten seeds ◄────────────────┘
                                                        │
                                         results.json, replay.json ──► the page
```

**Why C.** FGD scores each feasible node by how much its expected fragmentation would grow, over 151 to 457 task shapes, for every candidate card. A run is about ten thousand arrivals on 1,523 nodes. In C with a cache it takes under a second.

**The cache.** The growth for a given task shape on a given node depends only on that node. The simulator keeps it per shape and node, with the node's version; placing a task bumps one node's version, so almost every entry survives to the next arrival.

**Checked against plain Python.** `reference.py` writes the same rules as directly as possible and recomputes everything every time. Tests compare every placement of four policies on small clusters, and check that no node ever holds more than it has.

**Input is validated.** The simulator refuses headers, nodes, shapes or tasks out of range, and is built with warnings as errors. CI runs it under AddressSanitizer and UndefinedBehaviorSanitizer.

**The page** replays one recorded run of three policies in the browser, GPU by GPU, from `replay.json`; nothing is simulated there.
