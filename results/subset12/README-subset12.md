# Spacecraft Anomaly Detection

One LSTM per telemetry channel predicts the next value of real NASA SMAP / MSL (Curiosity rover) telemetry; moments where reality stops matching the prediction are flagged as anomalies with nonparametric dynamic thresholding.

Built following Project 3 of *Space ML Project Guides* (the guide's suggested first project: any laptop, small data), which is based on Hundman et al. 2018, *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding* (arXiv:1802.04431).

## Results (measured here, 2026-12-15)

**Scope, stated plainly:** this run covers a **12-channel subset** (8 SMAP + 4 MSL) containing **15 expert-labeled anomalies** — not all 82 channels / 105 anomalies. The subset rule was fixed from label metadata before any model results: sort channels by (spacecraft, chan_id), take every 7th channel within each spacecraft. Channels: `C-1, F-7, M-6, T-12` (MSL) and `A-1, A-8, D-2, D-9, E-3, F-1, G-6, P-7` (SMAP). The same code runs all 82 label rows with `--all` (see below).

Event-level scoring: a true anomaly counts as found if any flagged sequence overlaps it; a flagged sequence overlapping no true anomaly is a false positive.

| Method | Precision | Recall | F0.5 | TP | FP | FN |
|---|---|---|---|---|---|---|
| z-score baseline (>3σ from training mean, raw signal) | 0.035 | 0.400 | 0.043 | 6 | 165 | 9 |
| **LSTM + dynamic threshold + pruning** | **0.818** | **0.600** | **0.763** | **9** | **2** | **6** |
| LSTM + dynamic threshold, *before* pruning (for reference) | 0.833 | 0.667 | 0.794 | 10 | 2 | 5 |

By spacecraft (LSTM, pruned):

| Spacecraft | Precision | Recall | TP / true | FP |
|---|---|---|---|---|
| MSL (Curiosity) | 1.000 | 0.571 | 4 / 7 | 0 |
| SMAP | 0.714 | 0.625 | 5 / 8 | 2 |

Baseline by spacecraft: MSL precision 0.500, recall 0.143 (1/7); SMAP precision 0.030, recall 0.625 (5/8). The baseline's precision collapses mainly on F-1, where the raw signal crosses 3σ in 159 separate short bursts.

Recall by anomaly class (precision by class is not defined — predicted sequences carry no class):

| Class | Baseline recall | LSTM recall |
|---|---|---|
| Point | 0.625 (5/8) | 0.750 (6/8) |
| Contextual | 0.143 (1/7) | 0.429 (3/7) |

Honest notes on these numbers:

- Pruning *hurt* slightly on this subset: it removed 1 true detection and 0 false positives. It is kept because it is part of the guide/paper method (where, on all 82 channels, it raised precision a lot), but on these 12 channels the unpruned numbers above are better.
- For context only, the original paper reports 87.5% precision / 80.0% recall on **all 82 channels / 105 anomalies** with much longer training. Those are the paper's numbers, not this project's.
- Every test stream here contains at least one labeled anomaly, so precision is optimistic compared with a real deployment on mostly-normal streams (the paper makes the same caveat).

Per-channel results (full table with thresholds, epochs and timings in `results/metrics.csv`; aggregates in `results/summary.json`):

| Channel | Craft | True | Classes | Baseline TP/FP | LSTM TP/FP | Epochs run |
|---|---|---|---|---|---|---|
| C-1 | MSL | 2 | point, contextual | 0/1 | 1/0 | 15 |
| F-7 | MSL | 3 | contextual ×3 | 0/0 | 1/0 | 10 |
| M-6 | MSL | 1 | point | 1/0 | 1/0 | 5 |
| T-12 | MSL | 1 | contextual | 0/0 | 1/0 | 11 |
| A-1 | SMAP | 1 | point | 1/0 | 1/0 | 6 |
| A-8 | SMAP | 1 | contextual | 0/0 | 0/1 | 14 |
| D-2 | SMAP | 1 | point | 1/0 | 0/0 | 5 |
| D-9 | SMAP | 1 | point | 1/0 | 1/0 | 8 |
| E-3 | SMAP | 1 | point | 0/0 | 1/0 | 7 |
| F-1 | SMAP | 1 | point | 1/159 | 0/1 | 15 |
| G-6 | SMAP | 1 | point | 0/0 | 1/0 | 10 |
| P-7 | SMAP | 1 | contextual | 1/5 | 1/0 | 11 |

Total run time for the 12 channels: 355.6 s on this CPU-only VM (no GPU). Seed 42 throughout; retraining C-1 alone with `src/plot_one.py` reproduced its threshold (0.197343) and TP/FP exactly.

![C-1 detection example](results/example_detection.png)

*C-1 (MSL): the LSTM prediction tracks the telemetry closely; smoothed error crosses the dynamic threshold inside the first labeled anomaly (steps 550–750, detected sequence 592–601, orange). The second labeled anomaly (2100–2210) is missed — its error stays below threshold. This plot is the automatic pick of `src/run.py` (a detected channel with no false positives), not a hand-picked perfect case.*

## Data

Real NASA telemetry from the telemanom release: 82 channels (55 SMAP, 27 MSL), 105 expert-labeled anomaly sequences (62 point, 43 contextual). Each channel is a `.npy` array `(timesteps, inputs)`; column 0 is the telemetry value, the rest are one-hot commands (24 for SMAP, 54 for MSL). `data/` is gitignored and not committed.

Source actually used, downloaded 2026-12-15 by `src/download_data.py`:

1. The Kaggle copy named in the guide (`patrickfleith/nasa-anomaly-detection-dataset-smap-msl`) needs Kaggle authentication, which was not used.
2. The original public zip linked from the `khundman/telemanom` README, `https://s3-us-west-2.amazonaws.com/telemanom/data.zip`, returned HTTP 403 from this machine on 2026-12-15.
3. So the script fell back to a Hugging Face mirror of the same release, `https://huggingface.co/datasets/lxr11111/telemanom`, downloading only `labeled_anomalies.csv` (sha256 `057ce2d6c8875982bf4e5404aefea14efdcbce413d80826d2b737c95b59b7539`) and `data/data/train/*.npy` + `data/data/test/*.npy` (82 files each). The mirror also contains the original authors' pretrained models, predictions and smoothed errors — those were **not** downloaded or used; every model here is trained from scratch.

Two quirks of the release, handled in code: `labeled_anomalies.csv` has 82 rows but `P-2` appears twice with slightly different labelings (so 81 unique labeled channels, 105 sequences), and a `T-10` channel file exists with no label row. Also, the `class` column is unquoted (`[point, contextual]`), so it is parsed by splitting, not `ast.literal_eval`.

## Method

Per channel, following the guide:

1. **Baseline first:** flag raw test values more than 3σ from the training mean; score event-level, same as the model.
2. **Windows:** last 250 steps (telemetry + commands) predict the next telemetry value. Training windows use stride 2 (the window itself is always 250) to fit CPU time; test prediction is stride 1. Flagged positions are shifted by the +250 window offset before comparing with labels.
3. **Scaling:** telemetry standardised with training mean/std only (std floored at 0.05 — several channels are near-constant in training — and scaled values clipped to [-10, 10]; commands left as 0/1). The baseline uses the exact raw training std.
4. **LSTM:** 2 layers, 80 hidden units, dropout 0.3, Adam lr 0.001, batch 32, MSE loss, gradient clipping 1.0. Max 15 epochs, early stopping (patience 4) on the last 10% of the training stream, best weights restored. One model per channel, trained on normal training data only.
5. **Errors:** `|y − ŷ|`, smoothed with EWMA span 30.
6. **Dynamic threshold:** candidates mean + z·std for z = 2.5…10.0, scored by relative mean/std reduction of below-threshold errors penalised by (#points above + #sequences²). Chosen from the errors alone — labeled test anomalies are never used to pick it.
7. **Pruning:** sort flagged sequences by max smoothed error descending; at the first adjacent drop under 13%, the smaller sequences after that point are treated as normal (the guide's simplified description of the paper's pruning).
8. **Scoring:** event-level overlap, as above; precision/recall overall, by spacecraft, and recall by point/contextual class.

Environment: Python 3.12.3, PyTorch 2.15.0+cpu, NumPy 1.26.4, pandas 2.1.4, matplotlib 3.6.3, CPU only. PyTorch threads are capped at 2 in code because 4 threads oversubscribed this VM's CPU quota and ran ~2× slower (measured).

## How to run

```bash
cd spacecraft-anomaly-detection
python3 -m venv --system-site-packages .venv   # or a plain venv + pip install -r requirements.txt
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python src/download_data.py          # real SMAP/MSL data into data/ (gitignored)
.venv/bin/python src/run.py                    # default 12-channel subset, ~6 min here
.venv/bin/python src/run.py --channels P-1 M-6 # specific channels
.venv/bin/python src/run.py --all              # all 82 label rows (P-2 twice, as released)
.venv/bin/python src/plot_one.py --channel C-1 --example   # regenerate one plot
```

`--all` was not run for the results above; extrapolating the measured 355.6 s / 12 channels gives roughly 40 minutes on this VM (estimate, not a measurement). Useful flags: `--epochs`, `--stride`, `--batch-size`, `--patience`, `--lr`, `--seed`, `--subset-step`, `--plot-channel`.

Outputs: `results/metrics.csv` (per channel), `results/summary.json` (aggregates + config), `results/example_detection.png` / `results/plot_<chan>.png`, `results/run.log`.

## Layout

```
data/            downloaded telemetry + labels (gitignored)
notebooks/       exploration.ipynb — look at the data
src/
  download_data.py   fetch real data (S3 original, HF mirror fallback)
  data.py            loading, scaling, windowing
  model.py           LSTM + training / prediction
  threshold.py       baseline, dynamic threshold, pruning, scoring
  evaluate.py        aggregate + class metrics
  plot.py            telemetry / prediction / error / threshold plot
  plot_one.py        retrain + plot a single channel
  run.py             end-to-end pipeline (subset / --channels / --all)
results/         metrics.csv, summary.json, plots, run.log
```

## Limitations

- **Subset, not the full benchmark:** 12 of 82 channels, 15 of 105 anomalies. Numbers will move on the full set; run `--all` before quoting this as an 82-channel result.
- **Short training:** stride-2 windows and ≤15 epochs on CPU, versus the paper's longer GPU training. F-1's model barely learned (validation MSE ≈ 1.02 in scaled units) and both missed its anomaly and raised a false alarm; A-8 and D-2 were also missed.
- **One-step prediction adapts:** during a long contextual anomaly the recent history is itself anomalous, so errors can fall back below threshold (see the missed second C-1 anomaly in the plot).
- **Release pre-scaling:** telemetry in the public release was already scaled to (-1, 1) by the original authors using test-set min/max. That is a property of the dataset, noted here because it is a mild form of test information in the inputs. A few test streams still contain extreme values (M-6 reaches ≈258 while its training stream is constant), handled by the scaling floor/clip above.
- **Optimistic precision:** every evaluated stream contains a labeled anomaly; normal-only streams would add false positives not counted here.
- No live demo yet. A Gradio/Streamlit demo on Hugging Face Spaces (as the guide suggests) is a possible next step, after a full 82-channel run.

## Resume line (real numbers from this run)

> Built an LSTM anomaly detector with dynamic thresholding on real NASA SMAP and Curiosity rover telemetry, reaching 0.82 precision and 0.60 recall on 15 expert-labeled anomalies across a 12-channel subset (versus 0.40 recall and 0.04 precision for a z-score baseline).

## References

- Hundman, Constantinou, Laporte, Colwell & Soderstrom (2018), *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding*, KDD 2018, arXiv:1802.04431. Code/data: `khundman/telemanom`.
- *Space ML Project Guides*, Project 3: Spacecraft Anomaly Detection (build order, metrics and pitfalls followed here).
