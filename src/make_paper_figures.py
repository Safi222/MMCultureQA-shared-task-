"""Paper figures as vector PDFs (Tasks 1 and 2, Egyptian Arabic), sized for the ACL two-column template.

    python src/make_paper_figures.py [path/to/dev_arz.parquet]

Writes figures/pdf/*.pdf. Numbers come from results/ (per-question scores, loss logs) and the
results tables. The error-analysis figure needs the dev rows (QCRI/MMCQA-SemEval27, qa/mena/dev_arz.parquet);
without them it is skipped.
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures" / "pdf"
OUT.mkdir(parents=True, exist_ok=True)

# reference palette, light mode (first three categorical slots validate all-pairs)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, NS = "#191919", "#666666", "#e6e6e6", "#a8a8a8"
COL, FULL = 3.15, 6.3      # ACL column and page widths, inches

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
    "axes.titleweight": "bold", "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.6,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)

def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf"); plt.close(fig); print("wrote", OUT / f"{name}.pdf")

def loss(run, stage):
    p = RES / run / "logs" / f"loss_{stage}.json"
    return pd.Series(json.load(open(p))) if p.is_file() else pd.Series(dtype=float)

smooth = lambda s: s.rolling(50, min_periods=1).mean()

# ---------------------------------------------------------------- 1. ladders of dev F1 (Task 2 and Task 1)
LADDER_T2 = [  # label, F1, dev questions, submission?
    ("Copy the question (floor)", .6594, 1000, 0),
    ("Organisers' baseline (3B, no tuning)", .6618, 300, 0),
    ("+ output clean-up", .6931, 300, 0),
    ("QLoRA 4-bit, 550 ex.", .7247, 300, 0),
    ("LoRA 16-bit, 2,000 ex.", .7379, 1000, 0),
    ("3B LoRA, 7,025 ex. (Submission 1)", .7491, 1000, 1),
    ("3B LoRA, 8,875 ex. x 2 passes", .7588, 1000, 0),
    ("7B LoRA, 8,875 ex., 1 pass", .7598, 1000, 0),
    ("7B LoRA, 8,875 ex. x 2 passes (Submission 2)", .7652, 1000, 1),
]
LADDER_T1 = [
    ("Organisers' baseline (audio in, no tuning)", .6255, 300, 0),
    ("+ output clean-up", .6682, 300, 0),
    ("+ stop rules", .6725, 300, 0),
    ("Whisper -> text cascade (no tuning)", .6584, 300, 0),
    ("Whisper -> QLoRA model", .7071, 300, 0),
    ("QLoRA 4-bit, 550 ex. (audio in)", .7142, 300, 0),
    ("3B LoRA, 7,025 ex., audio in (submitted)", .7439, 1000, 1),
]

def ladder(rows, title, name, lo=.60, hi=.79):
    fig, ax = plt.subplots(figsize=(FULL, .27 * len(rows) + .75))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, n, sub) in zip(y, rows):
        ax.barh(yi, v - lo, left=lo, height=.62, color=ORANGE if sub else BLUE)
        ax.text(v + .0015, yi, f"{v:.3f}" + ("" if n == 1000 else f"  (n={n})"), va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, [r[0] for r in rows]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(lo, hi); ax.set_xlabel("BERTScore-F1 on dev (official scorer)")
    ax.set_title(title, pad=16)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE)],
              labels=["development system", "leaderboard submission"], loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.1, handlelength=1, fontsize=7)
    grid(ax, "x")
    save(fig, name)

ladder(LADDER_T2, "Task 2 (written questions): dev F1 at each step", "f1_ladder_task2", .64, .785)
ladder(LADDER_T1, "Task 1 (spoken questions): dev F1 at each step", "f1_ladder_task1", .60, .765)

# ---------------------------------------------------------------- 2. F1 vs training examples seen (Task 2)
SERIES = [  # name, colour, [(examples seen, dev F1)], label offset
    ("7B, r=16", ORANGE, [(2000, .7468), (8875, .7598), (17750, .7652)], (5, 0)),
    ("3B, r=64", AQUA, [(2000, .7393), (7025, .7547), (8875, .7563)], (-34, 7)),
    ("3B, r=16", BLUE, [(2000, .7379), (7025, .7491), (8875, .7541), (17750, .7588)], (5, 0)),
]
fig, ax = plt.subplots(figsize=(COL, 2.3))
for name, c, pts, off in SERIES:
    x, v = zip(*pts)
    ax.plot(x, v, color=c, marker="o", ms=4.5, mec="white", mew=1, label=name, zorder=3)
    ax.annotate(name, (x[-1], v[-1]), xytext=off, textcoords="offset points", va="center", fontsize=7, color=INK)
ax.axvline(8875, color=NS, lw=.8, ls=(0, (3, 3)))
ax.text(9300, .7365, "2nd pass", fontsize=7, color=MUTED, va="bottom")
ax.set_xticks([0, 5000, 10000, 15000, 20000], ["0", "5k", "10k", "15k", "20k"])
ax.set_xlim(0, 23500); ax.set_ylim(.735, .769)
ax.set_xlabel("training examples seen"); ax.set_ylabel("Task 2 dev F1 (1,000 questions)")
ax.set_title("More data, a 2nd pass and a bigger model all help")
ax.legend(loc="lower right", fontsize=7); grid(ax)
save(fig, "f1_vs_examples")

# ---------------------------------------------------------------- 3. ablations (forest plots)
ABL_T2 = [  # label, n, change, low, high
    ("Submission 1 vs organisers' baseline", 300, .084, .078, .092),
    ("Fine-tuning vs best prompted system", 300, .053, .047, .060),
    ("With vs without the photo", 300, .034, .028, .040),
    ("Output clean-up (baseline)", 300, .031, .028, .035),
    ("Submission 2 vs Submission 1", 1000, .016, .013, .019),
    ("More data: 550 -> 2,000", 300, .013, .008, .018),
    ("More data: 2,000 -> 7,025", 1000, .011, .009, .014),
    ("7B vs 3B, same 2,000 ex.", 1000, .009, .006, .011),
    ("7B vs 3B, both 2 passes", 1000, .006, .004, .009),
    ("LoRA r=64 vs 16, 7,025 ex.", 1000, .006, .003, .008),
    ("More data: 7,025 -> 8,875", 1000, .005, .003, .008),
    ("2nd pass (7B)", 1000, .005, .003, .008),
    ("2nd pass (3B)", 1000, .005, .002, .007),
    ("Consensus of 3 systems vs best 7B", 1000, .002, .001, .004),
    ("16-bit LoRA vs 4-bit QLoRA", 1000, .002, -.001, .004),
    ("MBR decoding vs greedy", 300, .002, -.000, .005),
    ("LoRA r=64 vs 16, 2,000 ex.", 1000, .001, -.001, .004),
    ("Similar Q&A examples in prompt (zero-shot)", 300, .003, -.003, .010),
    ("Pearl retrieval, CLIP >= 0.85 only", 300, -.002, -.004, -.001),
    ("Stop rules (prompted baseline)", 300, -.005, -.008, -.001),
    ("Similar examples after fine-tuning", 300, -.008, -.013, -.003),
    ("Pearl retrieval, 2 neighbours", 300, -.008, -.013, -.004),
    ("Training-photo retrieval (CLIP)", 300, -.013, -.018, -.008),
    ("Detailed prompt, zero-shot", 300, -.020, -.026, -.014),
    ("Beam search (4 beams)", 300, -.037, -.043, -.031),
]
ABL_T1 = [
    ("Submitted system vs organisers' baseline", 300, .119, .112, .126),
    ("QLoRA (audio in) vs Whisper cascade", 300, .056, .049, .062),
    ("Output clean-up (baseline)", 300, .043, .039, .046),
    ("Submitted system vs QLoRA-550", 300, .030, .025, .036),
    ("Whisper cascade vs prompted audio model", 300, .016, .009, .022),
    ("Stop rules (prompted baseline)", 300, .004, .002, .007),
    ("Written minus spoken (submitted 3B)", 1000, .005, .002, .008),
    ("Whisper -> QLoRA vs audio straight in", 300, -.007, -.013, -.001),
    ("Detailed prompt, zero-shot (audio)", 300, -.030, -.036, -.023),
]

def forest(rows, title, name, xlim, xticks):
    fig, ax = plt.subplots(figsize=(FULL, .175 * len(rows) + .9))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, n, d, lo, hi) in zip(y, rows):
        c = BLUE if lo > 0 else ORANGE if hi < 0 else NS
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(d, yi, "o", color=c, ms=5, mec="white", mew=1, zorder=3)
        ax.text(1.01, yi, f"{d:+.3f}  [{lo:+.3f}, {hi:+.3f}]  n={n:,}", va="center", fontsize=6.8, color=MUTED,
                transform=ax.get_yaxis_transform(), family="DejaVu Sans Mono")
    ax.axvline(0, color=MUTED, lw=.8)
    ax.set_yticks(y, [r[0] for r in rows]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(*xlim); ax.set_xticks(xticks); ax.set_ylim(-.7, len(rows) - .3)
    ax.set_xlabel("change in dev F1 (paired bootstrap, 2,000 resamples, 95% range)")
    ax.set_title(title, pad=16)
    ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2) for c in (BLUE, NS, ORANGE)],
              labels=["significant gain", "not significant", "significant loss"], loc="lower left",
              bbox_to_anchor=(0, 1.0), ncol=3, borderaxespad=0.1, fontsize=7)
    grid(ax, "x")
    save(fig, name)

forest(ABL_T2, "Task 2 (written): what helped and what did not", "ablations_task2", (-.045, .095), [-.04, -.02, 0, .02, .04, .06, .08])
forest(ABL_T1, "Task 1 (spoken): what helped and what did not", "ablations_task1", (-.04, .13), [-.03, 0, .03, .06, .09, .12])

# ---------------------------------------------------------------- 3b. written vs spoken
GAP = [  # system, Task 2, Task 1 (same 300 dev questions)
    ("Organisers'\nbaseline", .6618, .6255), ("QLoRA,\n550 ex.", .7247, .7142), ("LoRA,\n7,025 ex.", .7462, .7445)]
REG = [  # region, n, Task 2, Task 1 (submitted 3B, 1,000 dev)
    ("Gulf / Levant / Iraq", 219, .7663, .7602), ("Africa", 96, .7613, .7595), ("No place named", 683, .7420, .7365)]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.4))
for ax, rows, labs, ttl, ylim in [
        (a1, GAP, [g[0] for g in GAP], "(a) Fine-tuning closes the gap\n(same 300 dev questions)", (.60, .77)),
        (a2, REG, [f"{r[0]}\n(n={r[1]})" for r in REG], "(b) By region named\n(submitted 3B, 1,000 dev questions)", (.72, .78))]:
    xb, w = np.arange(len(rows)), .38
    t2, t1 = [r[-2] for r in rows], [r[-1] for r in rows]
    ax.bar(xb - w / 2 - .01, t2, w, color=BLUE, label="Task 2 (written)")
    ax.bar(xb + w / 2 + .01, t1, w, color=AQUA, label="Task 1 (spoken)")
    for xi, a, b in zip(xb, t2, t1):
        ax.text(xi, max(a, b) + (ylim[1] - ylim[0]) * .03, f"gap {a - b:+.3f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(xb, labs); ax.set_ylim(*ylim); ax.set_title(ttl, fontsize=8); grid(ax)
a1.set_ylabel("dev F1")
fig.legend(*a1.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=7)
fig.tight_layout(w_pad=2)
save(fig, "written_vs_spoken")

# ---------------------------------------------------------------- 4. error analysis (needs the dev rows)
DEV = Path(sys.argv[1]) if len(sys.argv) > 1 else None
if DEV and DEV.is_file():
    dev = pd.read_parquet(DEV).set_index("id")
    s7 = pd.read_csv(RES / "run7/scores/T2_q7b_lora16_full_ep2.csv", index_col=0)["F1"]
    s3 = pd.read_csv(RES / "run5/scores/T2_lora16_full_ep2.csv", index_col=0)["F1"]
    df = dev.join(s7.rename("f7")).join(s3.rename("f3"))
    rules = [("name", r"اسم"), ("where / which", r"\bفين\b|\bمنين\b|أنهي بلد|انهي بلد|أي بلد|انهي مدينة|أنهي مدينة"),
             ("why", r"\bليه\b|ليش"), ("how", r"إزاي|ازاي"), ("who", r"\bمين\b"), ("how many", r"\bكام\b"),
             ("what", r"إيه|ايه|ايش|شو|إيش")]
    def qtype(q):
        for n, p in rules:
            if re.search(p, q): return n
        return "statement" if "؟" not in q and "?" not in q else "other"
    df["qtype"] = df.question.map(qtype)
    g = df.groupby("qtype").agg(n=("f7", "size"), f7=("f7", "mean"), f3=("f3", "mean"))
    g = g[g.n >= 10].sort_values("f7")
    gw = df.answer.map(lambda s: len(str(s).split()))
    df["bin"] = pd.cut(gw, [0, 12, 20, 30, 999], labels=["<=12", "13-20", "21-30", ">30"])
    b = df.groupby("bin", observed=True).agg(n=("f7", "size"), f7=("f7", "mean"), f3=("f3", "mean"))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw={"width_ratios": [1.15, 1]})
    yy = np.arange(len(g))
    for yi, (t, r) in zip(yy, g.iterrows()):
        a1.plot([r.f3, r.f7], [yi, yi], color=GRID, lw=2, zorder=1)
    a1.plot(g.f3, yy, "o", color=BLUE, ms=5, mec="white", mew=1, label="3B, 2 passes", zorder=3)
    a1.plot(g.f7, yy, "o", color=ORANGE, ms=5, mec="white", mew=1, label="7B, 2 passes", zorder=3)
    a1.set_yticks(yy, [f"{t} (n={int(r.n)})" for t, r in g.iterrows()]); a1.tick_params(axis="y", length=0)
    a1.set_xlabel("Task 2 dev F1"); a1.set_title("(a) By question type", pad=16)
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.1, fontsize=7); grid(a1, "x")
    xb = np.arange(len(b)); w = .38
    a2.bar(xb - w / 2 - .01, b.f3, w, color=BLUE, label="3B, 2 passes")
    a2.bar(xb + w / 2 + .01, b.f7, w, color=ORANGE, label="7B, 2 passes")
    for xi, v in zip(xb, b.f7):
        a2.text(xi + w / 2 + .01, v + .002, f"{v:.3f}", ha="center", fontsize=7, color=INK)
    a2.set_xticks(xb, [f"{i}\n(n={int(r.n)})" for i, r in b.iterrows()]); a2.set_ylim(.72, .81)
    a2.set_xlabel("gold answer length (words)"); a2.set_ylabel("Task 2 dev F1")
    a2.set_title("(b) By gold answer length", pad=16); grid(a2)
    fig.tight_layout(w_pad=2)
    save(fig, "error_analysis")
else:
    print("error_analysis skipped: pass the dev rows parquet (qa/mena/dev_arz.parquet)")

# ---------------------------------------------------------------- 5. training loss, 7B vs 3B
fig, ax = plt.subplots(figsize=(COL, 2.2))
l7 = pd.concat([loss("run6", "C1"), loss("run6", "C2"), loss("run7", "D1")], ignore_index=True)
ax.plot(np.arange(len(l7)), smooth(l7), color=ORANGE, lw=1, label="7B, r=16")
l3 = pd.concat([loss("run5", "A1"), loss("run5", "A2")], ignore_index=True)
ax.plot(np.arange(7025, 7025 + len(l3)), smooth(l3), color=BLUE, lw=1, label="3B, r=16 (log from 7,025)")
ax.axvline(8875, color=NS, lw=.8, ls=(0, (3, 3)))
ax.text(9100, 2.45, "2nd pass", fontsize=7, color=MUTED, va="top")
ax.set_xlabel("training examples seen"); ax.set_ylabel("answer loss (mean of 50)")
ax.set_title("Training loss over two passes", pad=16)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.1, fontsize=6.5, handlelength=1.2); grid(ax)
save(fig, "loss_7b_vs_3b")

# ---------------------------------------------------------------- 6. per-run loss plots (vector versions of the PNGs)
def stages(ax, parts, title):
    off = 0
    for (run, st, lab), c in zip(parts, (BLUE, ORANGE, AQUA)):
        s = loss(run, st)
        if len(s):
            ax.plot(np.arange(off, off + len(s)), smooth(s), color=c, lw=1, label=f"{lab} ({len(s):,} ex.)")
            off += len(s)
    ax.set_title(title); ax.set_xlabel("training example (this run)"); ax.legend(loc="upper right"); grid(ax)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.2), sharey=True)
stages(a1, [("run5", "A1", "A1: unseen examples"), ("run5", "A2", "A2: 2nd pass")], "Run 5, A: 3B r=16")
stages(a2, [("run5", "B1", "B1"), ("run5", "B2", "B2"), ("run5", "B3", "B3")], "Run 5, B: 3B r=64 from scratch")
a1.set_ylabel("answer loss (mean of 50)")
save(fig, "run5_loss")

fig, ax = plt.subplots(figsize=(COL, 2.2))
stages(ax, [("run6", "C1", "C1"), ("run6", "C2", "C2")], "Run 6: 7B r=16, 1st pass")
ax.set_ylabel("answer loss (mean of 50)")
save(fig, "run6_loss")

fig, ax = plt.subplots(figsize=(COL, 2.2))
stages(ax, [("run6", "C1", "Run 6 C1"), ("run6", "C2", "Run 6 C2"), ("run7", "D1", "Run 7 D1: 2nd pass")],
       "7B r=16 over both passes")
ax.set_ylabel("answer loss (mean of 50)")
save(fig, "run7_loss")

# ---------------------------------------------------------------- 7. architecture diagram (raster, wrapped as PDF)
arch = ROOT / "figures" / "architecture.png"
if arch.is_file():
    Image.open(arch).convert("RGB").save(OUT / "architecture.pdf", resolution=300)
    print("wrote", OUT / "architecture.pdf", "(raster image inside a PDF)")
