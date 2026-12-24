# Evaluation

Raw numbers: [`results.json`](results.json). Run `python scripts/experiment.py` to repeat them.

## Method

**Cluster.** All 1,523 nodes of `openb_node_list_all_node.csv`: 1,213 with GPUs (6,212 in total, seven models) and 310 without.

**Arrivals.** Tasks are drawn with replacement from one task list until their GPU demand reaches 130% of the cluster's GPUs. Tasks never leave; a task that fits nowhere is refused and the next one arrives. This is the protocol of the FGD paper. Ten seeds per mix.

**Mixes.** The default list (8,152 tasks) and four lists Alibaba derived from it: more GPU sharing, more multi-GPU tasks, more CPU-only tasks, and a third of GPU tasks constrained to particular GPU models.

**Measure.** The share of the cluster's GPU capacity left unallocated when the work sent in equals the capacity (and at 120%). Also reported: how much work had arrived when the first task was refused.

## Schedulers

| | Node | GPU within the node |
|---|---|---|
| Random | uniform among nodes that fit | uniform |
| Best fit | least CPU, memory and GPU left, as shares of the node | the fullest card that fits |
| Dot product | largest dot product of demand and free resources (Tetris) | the fullest card that fits |
| GPU packing | a card already shared, then a node already used, then best fit | the fullest card that fits |
| Clustering | most tasks of the same shape already there, then best fit | the fullest card that fits |
| FGD | least growth in expected fragmentation | the card that grows it least |

Fragmentation follows the paper. For a task shape that cannot run on a node, all of the node's free GPU is a fragment. For one that can, the fragment is the free GPU it could not use: for a fractional task, the cards with less free than it needs; for whole-card tasks, every partly used card. A node's fragmentation is the expectation over the mix of task shapes.

## Results

Share of GPUs idle at 100%, mean of ten seeds with 95% interval:

| Scheduler | Default | More sharing | More multi-GPU | More CPU-only | GPU model constraints |
|---|---|---|---|---|---|
| Random | 12.2% (12.0–12.4) | 19.8% (19.6–20.0) | 18.4% (17.7–19.2) | 17.1% (16.8–17.4) | 15.4% (15.0–15.8) |
| Best fit | 7.6% (7.5–7.7) | 15.7% (15.6–15.8) | 4.5% (4.4–4.7) | 9.6% (9.3–9.9) | 19.0% (18.6–19.4) |
| Dot product | 8.2% (8.1–8.3) | 15.6% (15.5–15.7) | 20.3% (19.5–21.1) | 8.9% (8.8–9.1) | 19.9% (19.5–20.3) |
| GPU packing | 7.7% (7.6–7.8) | 15.8% (15.7–16.0) | 4.5% (4.4–4.6) | 10.0% (9.8–10.2) | 18.4% (18.0–18.8) |
| Clustering | 7.5% (7.3–7.6) | 15.5% (15.4–15.7) | 4.5% (4.4–4.6) | 9.4% (9.2–9.7) | 19.0% (18.6–19.4) |
| FGD | 5.3% (5.2–5.4) | 13.7% (13.6–13.8) | 2.6% (2.6–2.7) | 5.3% (5.2–5.4) | 12.7% (12.3–13.1) |

On the default mix FGD cuts the idle share by 30% against best fit. Dot product collapses on multi-GPU tasks: it spreads small tasks over the big 8-GPU servers that the multi-GPU tasks need, and the first refusal comes at 49% of capacity instead of 95%. Random beats best fit when tasks name GPU models, because best fit fills the scarce models with tasks that could have run anywhere.

## What FGD needs to know

| Mix | FGD, true mix | FGD, expects the default mix | FGD, learns from the first 500 arrivals |
|---|---|---|---|
| More sharing | 13.7% | 13.7% | 13.7% |
| More multi-GPU | 2.6% | 2.7% | 2.6% |
| More CPU-only | 5.3% | 5.2% | 5.8% (4.9–6.6) |
| GPU model constraints | 12.7% | 18.7% | 12.5% |

On ordinary shifts in the mix, FGD is robust to a wrong expectation. With GPU model constraints, the default mix contains no constrained tasks, so FGD cannot see that a T4 card left free is worth more than a V100 one, and it does no better than best fit. Estimating the mix from the first 500 arrivals recovers all of it. With more CPU-only tasks, 500 arrivals give a noisier estimate and a wider interval.

## Where the idle GPUs are

Idle share of each GPU model at full load, default mix, ten seeds ([by_model.json](by_model.json)):

| Model | GPUs | CPU cores per GPU | Best fit | FGD |
|---|---|---|---|---|
| G2 | 4,392 | 12 | 6.6% | 4.8% |
| T4 | 842 | 52 | 4.5% | 3.5% |
| G3 | 312 | 16 | 4.1% | 3.8% |
| P100 | 265 | 8 or 32 | 20.0% | 7.8% |
| V100M32 | 204 | 12 | 7.5% | 5.4% |
| V100M16 | 195 | 8 | 31.6% | 23.9% |

The waste gathers on the older servers that have few CPU cores per GPU: their CPUs run out while cards are still free, and a GPU next to no CPU is as idle as a sliver. FGD counts that case as fragmentation (the task does not fit, so every free card is lost) and steers CPU-heavy tasks away; it cuts P100 waste by more than half. V100M16 stays high under both. Matching CPU to GPU when buying servers would recover more there than any scheduler.

## How many arrivals does it need?

FGD on the constraints mix, with the mix estimated from the first n arrivals (ten seeds):

| n | 25 | 50 | 100 | 250 | 500 | 1,000 | 2,000 |
|---|---|---|---|---|---|---|---|
| Idle at 100% | 12.8% (10.9–14.7) | 13.1% (11.1–15.0) | 12.4% (10.8–14.1) | 12.3% (11.6–13.1) | 12.5% (11.9–13.1) | 12.7% (12.2–13.1) | 12.6% (12.2–13.0) |

The mean hardly moves; the spread narrows. A handful of arrivals tells FGD that constrained shapes exist, and that is what it was missing.

## Limits

- Tasks never finish. Real clusters free resources all the time; fragmentation then accumulates differently.
- The arrival order is random draws from a list, not the trace's real timeline.
- Under GPU model constraints, the first refusal comes at about 10% because tasks that need the two A10 servers run out of room at once; the idle share at 100% includes capacity no remaining task was allowed to use.
- One cluster, from one company, in one year.
