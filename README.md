# Spacecraft Anomaly Detection

One LSTM per telemetry channel predicts the next value of real NASA SMAP / MSL (Curiosity rover) telemetry; moments where reality stops matching the prediction are flagged as anomalies with nonparametric dynamic thresholding.

Built following Project 3 of *Space ML Project Guides* (the guide's suggested first project: any laptop, small data), which is based on Hundman et al. 2018, *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding* (arXiv:1802.04431).

**GitHub description:** LSTM anomaly detection on real NASA SMAP and Curiosity rover (MSL) telemetry with nonparametric dynamic thresholding
**Suggested topics:** `machine-learning` `lstm` `anomaly-detection` `nasa` `time-series` `pytorch` `spacecraft` `telemetry`

## Results — full run (measured here, 2026-12-15)

**Scope, stated plainly:** all **82 label rows** in the release (55 SMAP + 27 MSL; 81 unique labelled channels because `P-2` appears twice with slightly different labellings, scored as released), containing **105 expert-labelled anomalies** (62 point, 43 contextual). Total run time **3,131 seconds (52 minutes)** on a CPU-only machine, seed 42.

Event-level scoring: a true anomaly counts as found if any flagged sequence overlaps it; a flagged sequence overlapping no true anomaly is a false positive.

| Method | Precision | Recall | F0.5 | TP | FP | FN |
|---|---|---|---|---|---|---|
| z-score baseline (>3σ from training mean, raw signal) | 0.049 | 0.552 | 0.060 | 58 | 1,132 | 47 |
| **LSTM + dynamic threshold + pruning** | **0.764** | **0.524** | **0.700** | **55** | **17** | **50** |
| LSTM + dynamic threshold, *before* pruning (for reference) | 0.678 | 0.562 | 0.651 | 59 | 28 | 46 |

Read that honestly: the baseline's recall is slightly *higher* (0.552 vs 0.524) — it finds 3 more anomalies — but it raises **1,132 false alarms** to do it, versus **17** for the LSTM. Precision is 0.764 vs 0.049, and F0.5 (which weights precision above recall, as the paper does) is 0.700 vs 0.060. Pruning helped on the full set: it removed 11 false positives and 4 true detections, raising precision from 0.678 to 0.764.

By spacecraft (LSTM, pruned):

| Spacecraft | Precision | Recall | TP / true | FP |
|---|---|---|---|---|
| MSL (Curiosity) | 0.708 | 0.472 | 17 / 36 | 7 |
| SMAP | 0.792 | 0.551 | 38 / 69 | 10 |

Baseline by spacecraft: MSL precision 0.141, recall 0.611 (22/36, 134 FP); SMAP precision 0.035, recall 0.522 (36/69, 998 FP). The baseline's precision collapses on noisy channels — A-5 alone produced 467 fragmented false-alarm bursts, F-1 another 159.

Recall by anomaly class (precision by class is not defined — predicted sequences carry no class):

| Class | Baseline recall | LSTM recall |
|---|---|---|
| Point | 0.774 (48/62) | 0.645 (40/62) |
| Contextual | 0.233 (10/43) | 0.349 (15/43) |

So the LSTM's edge is exactly where the method is supposed to help: contextual anomalies, where the value looks normal but is wrong for that moment (0.349 vs 0.233), and in not crying wolf. The simple baseline is better at raw point spikes, at the cost of a flood of false alarms.

Honest notes on these numbers:

- For context only, the original paper reports 87.5% precision / 80.0% recall on the same 82 channels / 105 anomalies with much longer GPU training. Those are the paper's numbers, not this project's. This run used stride-2 training windows and at most 15 epochs per channel on CPU.
- Every test stream here contains at least one labelled anomaly, so precision is optimistic compared with a real deployment on mostly-normal streams (the paper makes the same caveat).
- Per-channel results — thresholds, epochs, timings, true/predicted sequences — are in [`results/metrics.csv`](results/metrics.csv); aggregates and config in [`results/summary.json`](results/summary.json); full log in [`results/run.log`](results/run.log).

![P-4 detection example](results/example_detection.svg)

*P-4 (SMAP): three labelled point anomalies (red). The smoothed error crosses the dynamic threshold (0.3025) inside the first two (orange, detected); the third, near step 4,800, stays below threshold and is missed. This plot is the automatic pick of `src/run.py` (a detected channel with no false positives, most true positives), not a hand-picked perfect case. PNG version: [`results/example_detection.png`](results/example_detection.png). Retraining P-4 alone with `src/plot_one.py` reproduced its threshold (0.302544) and TP/FP exactly.*

### Earlier 12-channel subset run

Before the full run, a representative 12-channel subset (rule fixed from label metadata before any results: every 7th channel per spacecraft; 15 anomalies) gave LSTM precision 0.818 / recall 0.600 vs baseline 0.035 / 0.400. Those numbers are preserved in [`results/subset12/`](results/subset12/) and are **not** the headline result — the full-run table above is.

## Slides

A 12-slide presentation (simple English, dark space theme) is in [`slides/`](slides/): `spacecraft-anomaly-detection.pptx` (editable) and `spacecraft-anomaly-detection.pdf`. Regenerate it from the measured results with:

```bash
.venv/bin/python slides/make_slides.py
```

Slide numbers are read from `results/summary.json`, so they always match this README.

## Data

Real NASA telemetry from the telemanom release: 82 channels (55 SMAP, 27 MSL), 105 expert-labelled anomaly sequences (62 point, 43 contextual). Each channel is a `.npy` array `(timesteps, inputs)`; column 0 is the telemetry value, the rest are one-hot commands (24 for SMAP, 54 for MSL). `data/` is gitignored and not committed.

Source actually used, downloaded 2026-12-15 by `src/download_data.py`:

1. The Kaggle copy named in the guide (`patrickfleith/nasa-anomaly-detection-dataset-smap-msl`) needs Kaggle authentication, which was not used.
2. The original public zip linked from the `khundman/telemanom` README, `https://s3-us-west-2.amazonaws.com/telemanom/data.zip`, returned HTTP 403 from this machine on 2026-12-15.
3. So the script fell back to a Hugging Face mirror of the same release, `https://huggingface.co/datasets/lxr11111/telemanom`, downloading only `labeled_anomalies.csv` (sha256 `057ce2d6c8875982bf4e5404aefea14efdcbce413d80826d2b737c95b59b7539`) and `data/data/train/*.npy` + `data/data/test/*.npy` (82 files each). The mirror also contains the original authors' pretrained models, predictions and smoothed errors — those were **not** downloaded or used; every model here is trained from scratch.

Two quirks of the release, handled in code: `labeled_anomalies.csv` has 82 rows but `P-2` appears twice with slightly different labellings (so 81 unique labelled channels, 105 sequences), and a `T-10` channel file exists with no label row. Also, the `class` column is unquoted (`[point, contextual]`), so it is parsed by splitting, not `ast.literal_eval`.

## Method

Per channel, following the guide:

1. **Baseline first:** flag raw test values more than 3σ from the training mean; score event-level, same as the model.
2. **Windows:** last 250 steps (telemetry + commands) predict the next telemetry value. Training windows use stride 2 (the window itself is always 250) to fit CPU time; test prediction is stride 1. Flagged positions are shifted by the +250 window offset before comparing with labels.
3. **Scaling:** telemetry standardised with training mean/std only (std floored at 0.05 — several channels are near-constant in training — and scaled values clipped to [-10, 10]; commands left as 0/1). The baseline uses the exact raw training std.
4. **LSTM:** 2 layers, 80 hidden units, dropout 0.3, Adam lr 0.001, batch 32, MSE loss, gradient clipping 1.0. Max 15 epochs, early stopping (patience 4) on the last 10% of the training stream, best weights restored. One model per channel, trained on normal training data only.
5. **Errors:** `|y − ŷ|`, smoothed with EWMA span 30.
6. **Dynamic threshold:** candidates mean + z·std for z = 2.5…10.0, scored by relative mean/std reduction of below-threshold errors penalised by (#points above + #sequences²). Chosen from the errors alone — labelled test anomalies are never used to pick it.
7. **Pruning:** sort flagged sequences by max smoothed error descending; at the first adjacent drop under 13%, the smaller sequences after that point are treated as normal (the guide's simplified description of the paper's pruning).
8. **Scoring:** event-level overlap, as above; precision/recall overall, by spacecraft, and recall by point/contextual class.

Environment: Python 3.12.3, PyTorch 2.15.0+cpu, NumPy 1.26.4, pandas 2.1.4, matplotlib 3.6.3, CPU only. PyTorch threads are capped at 2 in code because 4 threads oversubscribed this VM's CPU quota and ran ~2× slower (measured).

## How to run

```bash
cd spacecraft-anomaly-detection
python3 -m venv --system-site-packages .venv   # or a plain venv + pip install -r requirements.txt
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python src/download_data.py          # real SMAP/MSL data into data/ (gitignored)
.venv/bin/python src/run.py --all              # all 82 label rows — 52 min measured here
.venv/bin/python src/run.py                    # default 12-channel subset, ~6 min here
.venv/bin/python src/run.py --channels P-1 M-6 # specific channels
.venv/bin/python src/plot_one.py --channel P-4 --example   # regenerate one plot (PNG + SVG)
.venv/bin/python slides/make_slides.py         # rebuild the slides from results/summary.json
```

Useful flags: `--epochs`, `--stride`, `--batch-size`, `--patience`, `--lr`, `--seed`, `--subset-step`, `--plot-channel`. A checkpoint (`results/metrics_partial.csv`) is written after every channel during a run, so a long run is never lost.

Outputs: `results/metrics.csv` (per channel), `results/summary.json` (aggregates + config), `results/example_detection.png` / `.svg`, `results/run.log`.

## Layout

```
data/            downloaded telemetry + labels (gitignored)
notebooks/       exploration.ipynb — look at the data
slides/          presentation (.pptx + .pdf) and make_slides.py
src/
  download_data.py   fetch real data (S3 original, HF mirror fallback)
  data.py            loading, scaling, windowing
  model.py           LSTM + training / prediction
  threshold.py       baseline, dynamic threshold, pruning, scoring
  evaluate.py        aggregate + class metrics
  plot.py            telemetry / prediction / error / threshold plot (PNG + SVG)
  plot_one.py        retrain + plot a single channel
  run.py             end-to-end pipeline (subset / --channels / --all)
results/         metrics.csv, summary.json, plots, run.log, subset12/ (earlier run)
```

## Limitations

- **Short training:** stride-2 windows and ≤15 epochs on CPU, versus the paper's longer GPU training. Recall (0.524) is well below the paper's 0.80; longer training is the most likely improvement, and it is a compute budget question, not a method change.
- **One-step prediction adapts:** during a long contextual anomaly the recent history is itself anomalous, so errors can fall back below threshold (see the missed third P-4 anomaly in the plot).
- **Release pre-scaling:** telemetry in the public release was already scaled to (-1, 1) by the original authors using test-set min/max. That is a property of the dataset, noted here because it is a mild form of test information in the inputs. A few test streams still contain extreme values (M-6 reaches ≈258 while its training stream is constant), handled by the scaling floor/clip above.
- **Optimistic precision:** every evaluated stream contains a labelled anomaly; normal-only streams would add false positives not counted here.
- **Duplicate label row:** `P-2` is scored twice, as released, matching the paper's 82-row / 105-anomaly accounting.
- No live demo yet. A Gradio/Streamlit demo on Hugging Face Spaces (as the guide suggests) is a possible next step.

## Resume line (real numbers from the full run)

> Built an LSTM anomaly detector with dynamic thresholding on real NASA SMAP and Curiosity rover telemetry, reaching 0.76 precision and 0.52 recall on 105 expert-labelled anomalies across 82 channels (versus 0.55 recall at 0.05 precision — 1,132 false alarms — for a z-score baseline).

## Licence

MIT — see [`LICENSE`](LICENSE). The NASA telemetry data itself belongs to its original release (see Data above) and is not included in this repository.

## References

- Hundman, Constantinou, Laporte, Colwell & Soderstrom (2018), *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018, arXiv:1802.04431. Code/data: `khundman/telemanom`.
- *Space ML Project Guides*, Project 3: Spacecraft Anomaly Detection (build order, metrics and pitfalls followed here).
