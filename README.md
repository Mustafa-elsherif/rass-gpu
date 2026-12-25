# Rass · رَصّ

Packs GPU-sharing tasks onto Alibaba's production GPU cluster and measures what fragmentation wastes.

[![ci](https://github.com/Mustafa-elsherif/rass-gpu/actions/workflows/ci.yml/badge.svg)](https://github.com/Mustafa-elsherif/rass-gpu/actions/workflows/ci.yml)
[![security](https://github.com/Mustafa-elsherif/rass-gpu/actions/workflows/security.yml/badge.svg)](https://github.com/Mustafa-elsherif/rass-gpu/actions/workflows/security.yml)
[![licence](https://img.shields.io/badge/licence-MIT-e0912f)](LICENSE)

When tasks share GPUs, the leftovers are slivers: a third of a card here, a fifth there, too small for the next task. A cluster can be "full" with a tenth of its GPUs idle. Rass replays Alibaba's 2023 production trace (6,212 GPUs on 1,523 servers, 8,152 tasks) through six schedulers, including Fragmentation Gradient Descent (FGD) from USENIX ATC 2023, and asks what FGD needs to know to work.

[**Watch the cluster fill**](https://mustafa-elsherif.github.io/rass-gpu/) · [Evaluation](docs/evaluation.md) · [Architecture](docs/architecture.md)

![The Great Pyramid's stepped blocks beside the headline numbers](docs/images/hero.webp)

*Rass* (رَصّ) is Arabic for laying stones tight against one another, as in the walls of the pyramids. The page sets the cluster against an 1890s photograph of the Great Pyramid, and draws every GPU as a block.

## Results

Ten seeds per mix; tasks drawn from the trace until their GPU demand reaches 130% of the cluster. The figure is the share of GPUs left idle when the work sent in equals the cluster's capacity, so a perfect packer scores 0%.

![GPUs left idle when the cluster is full. Default mix, ten seeds. Shorter is better.](docs/diagrams/results.webp)

| Scheduler | Default mix | More sharing | More multi-GPU | More CPU-only | GPU model constraints |
|---|---|---|---|---|---|
| Random | 12.2% | 19.8% | 18.4% | 17.1% | 15.4% |
| Best fit | 7.6% | 15.7% | 4.5% | 9.6% | 19.0% |
| Dot product | 8.2% | 15.6% | 20.3% | 8.9% | 19.9% |
| GPU packing | 7.7% | 15.8% | 4.5% | 10.0% | 18.4% |
| Clustering | 7.5% | 15.5% | 4.5% | 9.4% | 19.0% |
| **FGD** | **5.3%** | **13.7%** | **2.6%** | **5.3%** | **12.7%** |

FGD leaves the fewest GPUs idle on every mix, which reproduces the paper's main result on its own trace. 95% intervals are within ±0.4 points; all are in [results.json](docs/results.json).

![Three schedulers fill the same cluster with the same tasks; FGD leaves the fewest amber slivers](docs/images/walls.webp)

### What FGD needs to know

FGD scores each placement against the mix of tasks it expects next. Rass tests what happens when that expectation is wrong:

| GPU model constraints mix | Idle at 100% |
|---|---|
| FGD told the true mix | 12.7% |
| FGD told to expect the default mix | 18.7%, no better than best fit |
| FGD that learns the mix from the first 500 arrivals | 12.5% |

On the other four mixes a wrong expectation costs at most 0.1 points. Even 25 arrivals nearly suffice (12.8%, with a wider spread between seeds): what FGD needs is to know that constrained tasks exist, more than how many there are. With GPU model constraints it erases FGD's whole gain, and 500 arrivals, about 6% of a full cluster's work, are enough to win it back. The paper assumes the mix is known; this says it can be learned quickly, and must be once tasks ask for particular GPUs.

![The constraints mix: FGD against the baselines, and FGD with the wrong and the learned mix](docs/images/constraints.webp)

### Where the waste is

At full load, best fit leaves 31.6% of the V100M16 cards and 20.0% of the P100 cards idle, against 4.5% of the T4s. Those older servers have 8 CPU cores per GPU, so their CPUs run out while their cards are still free. FGD counts that as fragmentation and cuts the P100 waste to 7.8%; the [evaluation](docs/evaluation.md#where-the-idle-gpus-are) has every model.

<p align="center"><img src="docs/images/phone.webp" width="300" alt="The replay on a phone"></p>

## Run it

```bash
git clone https://github.com/Mustafa-elsherif/rass-gpu && cd rass-gpu
make                    # the simulator, plain C
pip install .
rass fetch              # the trace at a pinned commit, every file checked
rass compare --mix "GPU model constraints" --seeds 3
python scripts/experiment.py    # everything above, in about two minutes on two cores
```

## How it works

![How it works. Alibaba’s trace: 6,212 GPUs, 1,523 servers, 8,152 tasks. Arrivals: Tasks are drawn until demand passes the cluster. Six policies: The same tasks, placed six ways. C and Python: Both must place every task in the same spot. Slivers: What is left idle when the cluster is full.](docs/diagrams/how-it-works.webp)

| Part | File |
|---|---|
| Placement of every task, six policies, a fragmentation cache | [`csrc/sim.c`](csrc/sim.c) |
| The same rules in plain Python, to check the C | [`reference.py`](src/rass/reference.py) |
| The pinned trace | [`trace.py`](src/rass/trace.py) |
| Arrivals, curves and the runner | [`sim.py`](src/rass/sim.py) |

The C simulator is tested to place every task exactly as the Python reference does, and runs in CI under AddressSanitizer and UndefinedBehaviorSanitizer.

## بالعربية

رَصّ يحاكي مجموعة خوادم GPU حقيقية من علي بابا (٦٬٢١٢ بطاقة على ١٬٥٢٣ خادمًا) حين تتشارك المهام البطاقات، ويقيس كم يضيع منها في فتات لا يكفي مهمة جديدة. خوارزمية FGD تترك ٥٫٣٪ من البطاقات معطّلة عند امتلاء المجموعة مقابل ٧٫٦٪ لأفضل ملاءمة. والجديد هنا: حين تشترط المهام نوع البطاقة تفقد FGD ميزتها كلها إن أخطأت توقّع خليط المهام، وتستعيدها بعد ٥٠٠ مهمة فقط إن تعلّمته.

## Credits

Data: Alibaba's [cluster-trace-gpu-v2023](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2023), used for study as Alibaba asks. Method: Weng et al., *Beware of Fragmentation: Scheduling GPU-Sharing Workloads with Fragmentation Gradient Descent*, USENIX ATC 2023, implemented again here. Photograph: the ascent of the Great Pyramid, William Vaughn Tupper's scrapbooks, Boston Public Library, public domain. Typefaces: Archivo, JetBrains Mono and Reem Kufi, SIL Open Font License. See [CREDITS.md](CREDITS.md).

Code: MIT, Mustafa ElSherif.
