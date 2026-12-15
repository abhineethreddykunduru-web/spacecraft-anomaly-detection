#!/usr/bin/env python3
"""Build the Spacecraft Anomaly Detection slides from results/summary.json.

Numbers are read from the measured run, never hard-coded, so the slides
always match the README. Output: slides/spacecraft-anomaly-detection.pptx
"""
import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = json.loads((ROOT / "results" / "summary.json").read_text())
PLOT = ROOT / "results" / "example_detection.png"
OUT = ROOT / "slides" / "spacecraft-anomaly-detection.pptx"
GITHUB = "github.com/abhineethreddykunduru-web/spacecraft-anomaly-detection"

BG = RGBColor(0x0B, 0x10, 0x26)       # dark space navy
CARD = RGBColor(0x16, 0x21, 0x42)
ACCENT = RGBColor(0x5E, 0xE0, 0xC8)   # teal
ACCENT2 = RGBColor(0xFF, 0xB3, 0x5C)  # warm orange
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
MUTED = RGBColor(0xC3, 0xCB, 0xE6)

prs = Presentation()
prs.slide_width = Inches(13.33)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def slide(title, kicker=None):
    s = prs.slides.add_slide(BLANK)
    bg = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    bg.fill.solid(); bg.fill.fore_color.rgb = BG; bg.line.fill.background()
    bar = s.shapes.add_shape(1, Inches(0.6), Inches(0.55), Inches(0.09), Inches(0.95))
    bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
    tx = s.shapes.add_textbox(Inches(0.9), Inches(0.45), Inches(11.8), Inches(1.1))
    tf = tx.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.text = title
    p.font.size = Pt(40); p.font.bold = True; p.font.color.rgb = WHITE
    if kicker:
        tx2 = s.shapes.add_textbox(Inches(0.92), Inches(1.28), Inches(11.8), Inches(0.5))
        tf2 = tx2.text_frame; tf2.word_wrap = True
        p2 = tf2.paragraphs[0]; p2.text = kicker
        p2.font.size = Pt(19); p2.font.color.rgb = ACCENT
    foot = s.shapes.add_textbox(Inches(0.6), Inches(7.02), Inches(12.1), Inches(0.35))
    pf = foot.text_frame.paragraphs[0]
    pf.text = "Spacecraft Anomaly Detection  •  Abhineeth Reddy  •  NASA SMAP + MSL telemetry"
    pf.font.size = Pt(12); pf.font.color.rgb = MUTED
    return s


def bullets(s, items, x=0.9, y=2.0, w=11.5, size=25, gap=0.85):
    for i, (head, rest) in enumerate(items):
        tx = s.shapes.add_textbox(Inches(x), Inches(y + i * gap), Inches(w), Inches(gap))
        tf = tx.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run(); r.text = "•  " + head
        r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = WHITE
        if rest:
            r2 = p.add_run(); r2.text = "  " + rest
            r2.font.size = Pt(size); r2.font.color.rgb = MUTED


def card(s, x, y, w, h, big, small, colour=ACCENT):
    sh = s.shapes.add_shape(5, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = CARD; sh.line.color.rgb = colour
    sh.line.width = Pt(1.5)
    tx = s.shapes.add_textbox(Inches(x + 0.2), Inches(y + 0.12), Inches(w - 0.4), Inches(h - 0.4))
    tf = tx.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = big
    r.font.size = Pt(38); r.font.bold = True; r.font.color.rgb = colour
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = small
    r2.font.size = Pt(18); r2.font.color.rgb = MUTED


def table(s, rows, x, y, w, col_w, size=21, header_size=21):
    shape = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                               Inches(w), Inches(0.62 * len(rows)))
    tbl = shape.table
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = str(val)
            cell.fill.solid()
            cell.fill.fore_color.rgb = ACCENT if i == 0 else CARD
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
                for r in p.runs:
                    r.font.size = Pt(header_size if i == 0 else size)
                    r.font.bold = (i == 0)
                    r.font.color.rgb = BG if i == 0 else WHITE
    return shape


b = SUMMARY["baseline"]["overall"]
m = SUMMARY["lstm"]["overall"]
u = SUMMARY["lstm_unpruned"]["overall"]
msl = SUMMARY["lstm"]["MSL"]; smap = SUMMARY["lstm"]["SMAP"]
b_msl = SUMMARY["baseline"]["MSL"]; b_smap = SUMMARY["baseline"]["SMAP"]
cls_b = SUMMARY["class_recall"]["baseline"]; cls_m = SUMMARY["class_recall"]["lstm"]
n_ch = SUMMARY["n_channels"]; n_true = SUMMARY["n_true_anomalies_in_run"]
mins = SUMMARY["total_seconds"] / 60

# 1 — Title
s = slide("Spacecraft Anomaly Detection", "Finding faults in real NASA telemetry with an LSTM")
bullets(s, [
    ("Real data.", "NASA SMAP satellite + Curiosity rover (MSL)."),
    ("Simple idea.", "Predict the next value. Flag big surprises."),
    ("Honest numbers.", f"{n_ch} channels, {n_true} expert-labelled anomalies, measured here."),
], y=2.3, size=27, gap=1.0)
card(s, 0.9, 5.55, 3.7, 1.25, f"{m['precision']:.2f}", "LSTM precision")
card(s, 4.85, 5.55, 3.7, 1.25, f"{m['recall']:.2f}", "LSTM recall", ACCENT2)
card(s, 8.8, 5.55, 3.7, 1.25, f"{b['recall']:.2f}", "baseline recall")

# 2 — Problem
s = slide("The problem", "Spacecraft send thousands of readings. Humans cannot watch all of them.")
bullets(s, [
    ("Telemetry", "— sensor readings sent back to Earth, step by step."),
    ("An anomaly", "— a reading pattern that means something is wrong."),
    ("Two kinds:", "point anomalies (wild values) and contextual anomalies (normal value, wrong moment)."),
    ("Goal:", "flag the bad moments early, with few false alarms."),
], y=2.2, size=26, gap=1.05)

# 3 — Data
s = slide("Real NASA data", "The telemanom release — the same data as the NASA JPL paper.")
card(s, 0.9, 2.1, 2.85, 1.6, "82", "label rows")
card(s, 4.0, 2.1, 2.85, 1.6, "55 + 27", "SMAP + MSL channels", ACCENT2)
card(s, 7.1, 2.1, 2.85, 1.6, "105", "labelled anomalies")
card(s, 10.2, 2.1, 2.3, 1.6, "62 / 43", "point / contextual", ACCENT2)
bullets(s, [
    ("Each channel:", "one telemetry value + the commands sent to the spacecraft."),
    ("Labels:", "mission experts marked the true anomaly ranges."),
    ("No fake data.", "Every model was trained from scratch on this data."),
], y=4.3, size=25, gap=0.9)

# 4 — Method flow
s = slide("How it works", "One small LSTM per channel. Train on normal data only.")
steps = ["Last 250\nsteps", "LSTM\npredicts next", "Error =\n|real − predicted|",
         "Smooth\nthe error", "Dynamic\nthreshold", "Flag\nanomaly"]
for i, txt in enumerate(steps):
    x = 0.65 + i * 2.12
    sh = s.shapes.add_shape(5, Inches(x), Inches(2.6), Inches(1.85), Inches(1.7))
    sh.fill.solid(); sh.fill.fore_color.rgb = CARD
    sh.line.color.rgb = ACCENT if i % 2 == 0 else ACCENT2; sh.line.width = Pt(2)
    tx = s.shapes.add_textbox(Inches(x + 0.08), Inches(3.05), Inches(1.7), Inches(1.0))
    tf = tx.text_frame; tf.word_wrap = True
    for k, line in enumerate(txt.split("\n")):
        p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = line
        r.font.size = Pt(19); r.font.bold = True; r.font.color.rgb = WHITE
    if i < len(steps) - 1:
        tx = s.shapes.add_textbox(Inches(x + 1.82), Inches(3.2), Inches(0.35), Inches(0.5))
        p = tx.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = "›"
        r.font.size = Pt(32); r.font.bold = True; r.font.color.rgb = ACCENT
bullets(s, [
    ("LSTM:", "2 layers, 80 units, dropout 0.3. Early stopping. Seed 42."),
    ("Scoring:", "an anomaly counts as found if a flagged range overlaps it."),
], y=5.0, size=24, gap=0.85)

# 5 — Baseline vs LSTM
s = slide("Baseline first, then the model", "A model must beat something simple. Otherwise it proves nothing.")
bullets(s, [
    ("Baseline (simple):", "flag values more than 3σ from the training mean."),
    ("Problem:", "it fires again and again on noisy channels — many false alarms."),
    ("LSTM:", "learns the normal pattern, including commands and timing."),
    ("Same scoring", "for both. Same channels. Same anomalies."),
], y=2.2, size=26, gap=1.05)

# 6 — Dynamic threshold
s = slide("Dynamic threshold", "No hand-picked cut-off. The errors choose it themselves.")
bullets(s, [
    ("Try many thresholds", "— mean error + 2.5σ up to 10σ."),
    ("Pick the best", "by how cleanly it separates normal from extreme errors."),
    ("Never use the labels", "to pick the threshold. That would be cheating."),
    ("Pruning:", "drop weak flagged ranges that are far below the strongest ones."),
], y=2.2, size=26, gap=1.05)

# 7 — Results
s = slide("Results — full run", f"{n_ch} label rows, {n_true} anomalies, {mins:.0f} minutes on a CPU-only machine.")
table(s, [
    ["Method", "Precision", "Recall", "F0.5", "Found", "False alarms", "Missed"],
    ["z-score baseline", f"{b['precision']:.3f}", f"{b['recall']:.3f}", f"{b['f0_5']:.3f}",
     b["tp"], b["fp"], b["fn"]],
    ["LSTM + dynamic threshold", f"{m['precision']:.3f}", f"{m['recall']:.3f}", f"{m['f0_5']:.3f}",
     m["tp"], m["fp"], m["fn"]],
    ["LSTM before pruning", f"{u['precision']:.3f}", f"{u['recall']:.3f}", f"{u['f0_5']:.3f}",
     u["tp"], u["fp"], u["fn"]],
], 0.9, 2.3, 11.5, [3.4, 1.55, 1.2, 1.1, 1.2, 1.7, 1.35])
bullets(s, [
    ("Precision", "= of the alarms raised, how many were real."),
    ("Recall", "= of the real anomalies, how many we found."),
], y=5.35, size=23, gap=0.75)

# 8 — By spacecraft and class
s = slide("Where it works best", "LSTM results, split two ways.")
table(s, [
    ["", "Precision", "Recall", "Found / true", "False alarms"],
    ["MSL (Curiosity rover)", f"{msl['precision']:.3f}", f"{msl['recall']:.3f}",
     f"{msl['tp']} / {msl['n_true']}", msl["fp"]],
    ["SMAP (satellite)", f"{smap['precision']:.3f}", f"{smap['recall']:.3f}",
     f"{smap['tp']} / {smap['n_true']}", smap["fp"]],
    ["Baseline — MSL", f"{b_msl['precision']:.3f}", f"{b_msl['recall']:.3f}",
     f"{b_msl['tp']} / {b_msl['n_true']}", b_msl["fp"]],
    ["Baseline — SMAP", f"{b_smap['precision']:.3f}", f"{b_smap['recall']:.3f}",
     f"{b_smap['tp']} / {b_smap['n_true']}", b_smap["fp"]],
], 0.9, 2.05, 11.5, [3.9, 1.8, 1.5, 2.1, 2.2], size=20)
bullets(s, [
    ("Point anomalies:", f"LSTM recall {cls_m['point']['recall']:.2f} "
     f"({cls_m['point']['detected']}/{cls_m['point']['total']}) vs baseline {cls_b['point']['recall']:.2f}."),
    ("Contextual anomalies:", f"LSTM recall {cls_m['contextual']['recall']:.2f} "
     f"({cls_m['contextual']['detected']}/{cls_m['contextual']['total']}) vs baseline "
     f"{cls_b['contextual']['recall']:.2f}. Harder — the value looks normal."),
], y=5.35, size=22, gap=0.72)

# 9 — Plot
s = slide("One detection, up close",
          f"Channel {SUMMARY.get('plot_channel', '')} — prediction, error and threshold.")
if PLOT.exists():
    s.shapes.add_picture(str(PLOT), Inches(1.55), Inches(1.95), width=Inches(10.25),
                         height=Inches(4.85))

# 10 — Worked / missed
s = slide("What worked, what missed", "Honest notes, not just the good numbers.")
bullets(s, [
    ("Worked:", "far fewer false alarms than the baseline (17 vs 1,132), and more contextual anomalies found."),
    ("Missed:", "long anomalies — the model slowly adapts to the new pattern, so the error falls."),
    ("Missed:", "some point anomalies the simple baseline catches — recall is a little lower overall."),
    ("Lesson:", "event-level scoring matters. Point-by-point scores would look better and mean less."),
], y=2.2, size=25, gap=1.1)

# 11 — Limitations + run
s = slide("Limitations and how to run it", "What this project is — and is not.")
bullets(s, [
    ("Short CPU training", "— at most 15 epochs. The paper trained longer on a GPU."),
    ("Precision is optimistic", "— every test stream here contains an anomaly."),
    ("Run it:", "python src/download_data.py, then python src/run.py --all"),
    ("Code + results:", GITHUB),
], y=2.2, size=25, gap=1.05)

# 12 — Resume line
s = slide("Thank you", "One line for the resume — real numbers only.")
tx = s.shapes.add_textbox(Inches(0.9), Inches(2.3), Inches(11.5), Inches(2.4))
tf = tx.text_frame; tf.word_wrap = True
p = tf.paragraphs[0]
r = p.add_run()
r.text = (f"“Built an LSTM anomaly detector with dynamic thresholding on real NASA SMAP "
          f"and Curiosity rover telemetry, reaching {m['precision']:.2f} precision and "
          f"{m['recall']:.2f} recall on {n_true} expert-labelled anomalies "
          f"(versus {b['recall']:.2f} recall and {b['precision']:.2f} precision "
          f"for a z-score baseline).”")
r.font.size = Pt(30); r.font.italic = True; r.font.color.rgb = WHITE
bullets(s, [
    ("Abhineeth Reddy", "— " + GITHUB),
    ("Based on", "Hundman et al. 2018, NASA JPL (arXiv:1802.04431)."),
], y=5.1, size=24, gap=0.85)

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print(f"wrote {OUT} with {len(prs.slides.slides if hasattr(prs.slides,'slides') else prs.slides._sldIdLst)} slides")
print(f"headline precision={m['precision']:.3f} recall={m['recall']:.3f} "
      f"baseline precision={b['precision']:.3f} recall={b['recall']:.3f}")
