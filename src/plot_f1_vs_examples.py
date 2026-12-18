"""Task 2 (written questions): BERTScore-F1 against the number of training examples, same 300 dev questions."""
import matplotlib.pyplot as plt

stages = ["Task baseline\n(no fine-tuning)", "QLoRA 4-bit\n550 examples", "LoRA 16-bit\n7,025 examples"]
t2 = [0.6618, 0.7247, 0.7462]          # written question, same 300 dev questions at every point
FLOOR = 0.6594                         # "answer" = the question copied (1,000 dev)

BLUE, GREY, INK = "#1d2fc7", "#8a8fa3", "#1a1a2e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(10, 6.2))
x = range(len(stages))

ax.axhline(FLOOR, color=GREY, lw=1.2, ls="--", zorder=1)
ax.text(2.42, FLOOR, f"floor: copy the question = {FLOOR:.3f}", color=GREY, fontsize=9.5, va="center", ha="right",
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
ax.plot(x, t2, color=BLUE, lw=2.4, marker="o", ms=9, mec="white", mew=1.8, zorder=3)
for i, v in enumerate(t2):
    ax.annotate(f"{v + 1e-9:.3f}", (i, v), xytext=(0, 10), textcoords="offset points", ha="center",
                color=BLUE, fontsize=10.5, fontweight="bold")

ax.set_xticks(list(x)); ax.set_xticklabels(stages, fontsize=10.5)
ax.set_xlim(-0.45, 2.45); ax.set_ylim(0.60, 0.80)
ax.set_ylabel("BERTScore-F1 (official scorer, higher is better)")
ax.set_title("Egyptian Arabic, MMCultureQA Task 2 (written questions): F1 vs training examples",
             loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=24)
ax.text(0, 1.015, "Qwen2.5-Omni-3B · the same 300 dev questions at every point · 1 seed", transform=ax.transAxes,
        fontsize=10.5, color=GREY)
ax.grid(axis="y", color="#e6e8f0", lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("figures/f1_vs_training_examples_written.png", dpi=200, bbox_inches="tight")
plt.show()
