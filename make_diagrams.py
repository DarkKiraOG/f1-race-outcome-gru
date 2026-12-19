"""Draws the concept diagrams (diag_*.png). Run: python make_diagrams.py"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np, os

OUT = "figures"   # run from the project folder
os.makedirs(OUT, exist_ok=True)
C = {"grey": ("#F1F1F1", "#5E5E5E"), "purple": ("#EEEDFE", "#534AB7"), "teal": ("#E1F5EE", "#0F6E56"),
     "coral": ("#FAECE7", "#993C1D"), "blue": ("#E6F1FB", "#185FA5"), "amber": ("#FAEEDA", "#854F0B")}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})


def box(ax, x, y, w, h, title, sub=None, col="grey", fs=11):
    f, e = C[col]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=f, ec=e, lw=1.4))
    if sub:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=fs, weight="bold", color=e)
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=fs - 2.5, color=e)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, weight="bold", color=e)


def arrow(ax, p, q, col="#666", lw=1.4, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, color=col, lw=lw, ls=ls))


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. Pipeline ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(13, 3.2)); ax.set_xlim(0, 13); ax.set_ylim(0, 3.2); ax.axis("off")
steps = [("Download", "68 races\nlaps + results", "grey"), ("Clean", "drop bad rows\nattach labels", "grey"),
         ("Features", "leak-free\n28 per lap", "blue"), ("Cut off", "common race\nclock at 10..75%", "amber"),
         ("Sequences", "(B, T, F)\ntensor", "blue"), ("GRU", "reads laps\nin order", "purple"),
         ("Rank", "sort scores\n-> positions", "teal"), ("Evaluate", "MAE, Spearman\nvs baseline", "coral")]
w, gap = 1.35, 0.25
for i, (t, s, c) in enumerate(steps):
    x = 0.15 + i * (w + gap)
    box(ax, x, 0.9, w, 1.5, t, s, c)
    if i:
        arrow(ax, (x - gap + 0.02, 1.65), (x - 0.02, 1.65))
ax.text(0.15, 0.35, "Train on 2022  |  choose settings on 2023  |  report on 2024 only", fontsize=10, color="#444")
save(fig, "diag_pipeline")

# 2. Cutoff timeline ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 3.8))
rng = np.random.default_rng(3)
drivers = ["VER (leader)", "LEC", "NOR", "SAR (lapped)", "BOT (retired)"]
pace = [92.0, 92.4, 92.7, 101.0, 93.5]
tau = 92.0 * 14
for j, (d, p) in enumerate(zip(drivers, pace)):
    n = 7 if "retired" in d else 25
    t = np.cumsum(p + rng.normal(0, 0.3, n))
    y = len(drivers) - j
    keep = t <= tau
    ax.scatter(t[keep], [y] * keep.sum(), s=28, color="#185FA5", zorder=3)
    ax.scatter(t[~keep], [y] * (~keep).sum(), s=28, facecolors="white", edgecolors="#B3B3B3", zorder=3)
    ax.text(-30, y, d, ha="right", va="center", fontsize=10)
    ax.text(tau + 1450, y, f"{keep.sum()} laps seen", va="center", fontsize=9, color="#185FA5")
ax.axvline(tau, color="#993C1D", lw=2)
ax.text(tau + 25, len(drivers) + 0.7, "cutoff time tau = when the FIRST car completes lap k\n(k = round(stage x scheduled laps))",
        ha="left", fontsize=9.5, color="#993C1D", bbox=dict(fc="white", ec="none"))
ax.set_ylim(0.3, len(drivers) + 1.4); ax.set_xlim(-10, 2400); ax.set_yticks([])
ax.set_xlabel("race clock (seconds)  -  each dot = one completed lap")
ax.scatter([], [], color="#185FA5", label="lap ended before tau: used")
ax.scatter([], [], facecolors="white", edgecolors="#B3B3B3", label="lap ended after tau: never used")
ax.legend(loc="lower right", fontsize=9, frameon=False)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
save(fig, "diag_cutoff")

# 3. Sequences -> tensor ------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 4)); ax.set_xlim(0, 11); ax.set_ylim(0, 4); ax.axis("off")
lens = [6, 4, 2]
names = ["Driver A: 6 laps", "Driver B: 4 laps", "Driver C: 2 laps"]
for r, (L, nm) in enumerate(zip(lens, names)):
    y = 3.0 - r * 1.0
    ax.text(0.1, y + 0.3, nm, fontsize=10, va="center")
    for t in range(6):
        real = t < L
        ax.add_patch(Rectangle((2.1 + t * 0.55, y), 0.5, 0.6, fc="#E6F1FB" if real else "white",
                               ec="#185FA5" if real else "#B3B3B3", ls="-" if real else "--"))
        ax.text(2.35 + t * 0.55, y + 0.3, f"x{t+1}" if real else "0", ha="center", va="center", fontsize=9,
                color="#185FA5" if real else "#999")
    ax.text(5.55, y + 0.3, f"length {L}", fontsize=9, va="center", color="#555")
ax.text(2.1, 3.85, "each x = one lap = vector of F = 28 features", fontsize=9.5, color="#185FA5")
ax.text(2.1, 0.55, "padding (zeros) is skipped: pack_padded_sequence", fontsize=9, color="#777")
arrow(ax, (6.6, 2.3), (7.5, 2.3))
# 3D-ish tensor
for k in range(3):
    ax.add_patch(Rectangle((7.75 + k * 0.18, 1.3 + k * 0.18), 2.6, 1.6, fc="#EEEDFE", ec="#534AB7", lw=1.2))
ax.text(9.25, 2.35, "(B, T, F)", ha="center", fontsize=13, weight="bold", color="#534AB7")
ax.text(9.25, 1.95, "B drivers, T laps, F features", ha="center", fontsize=8.5, color="#534AB7")
ax.text(9.2, 0.95, "e.g. 20 drivers at 25% of a\n57-lap race: (20, 14, 28)", ha="center", fontsize=9, color="#444")
save(fig, "diag_tensor")

# 4. GRU cell ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 6.3)); ax.set_xlim(0, 9); ax.set_ylim(0, 6.6); ax.axis("off")
box(ax, 0.6, 5.5, 2.6, 0.8, "lap input  x_t", col="grey")
box(ax, 5.6, 5.5, 2.8, 0.8, "old memory  h_(t-1)", col="teal")
box(ax, 0.6, 3.9, 3.0, 1.0, "reset gate  r_t", "sigma(...): how much old\nmemory to use for the draft", "purple", 11)
box(ax, 5.4, 3.9, 3.0, 1.0, "update gate  z_t", "sigma(...): how much old\nmemory to keep", "purple", 11)
box(ax, 0.6, 2.2, 3.4, 1.0, "candidate  h~_t", "tanh(W x_t + U (r_t * h_(t-1)))", "teal", 11)
box(ax, 2.0, 0.85, 5.0, 0.9, "mix:  h_t = (1 - z_t) * h~_t  +  z_t * h_(t-1)", col="grey", fs=11)
box(ax, 3.4, -0.25 + 0.0, 2.2, 0.7, "new memory  h_t", col="teal")
for p, q in [((1.9, 5.5), (1.9, 4.9)), ((2.6, 5.5), (6.2, 4.9)), ((7.0, 5.5), (7.0, 4.9)), ((6.2, 5.5), (2.9, 4.9)),
             ((2.1, 3.9), (2.1, 3.2)), ((2.3, 2.2), (3.2, 1.75)), ((6.9, 3.9), (6.0, 1.75)), ((4.5, 0.85), (4.5, 0.45))]:
    arrow(ax, p, q)
ax.add_patch(FancyArrowPatch((8.4, 5.9), (7.0, 1.3), connectionstyle="arc3,rad=-0.35", arrowstyle="-|>",
                             mutation_scale=13, color="#999", ls="--"))
ax.add_patch(FancyArrowPatch((0.6, 5.9), (0.6, 2.7), connectionstyle="arc3,rad=0.4", arrowstyle="-|>",
                             mutation_scale=13, color="#999", ls="--"))
ax.text(8.55, 3.4, "h_(t-1)", fontsize=9, color="#777"); ax.text(0.0, 4.4, "x_t", fontsize=9, color="#777")
ax.text(5.8, 0.0, "-> next lap, and -> prediction", fontsize=9, color="#555")
ax.set_ylim(-0.4, 6.6)
save(fig, "diag_gru_cell")

# 5. Model architecture (unrolled) -------------------------------------------
fig, ax = plt.subplots(figsize=(13, 3.6)); ax.set_xlim(0, 13.3); ax.set_ylim(0, 3.8); ax.axis("off")
labels = ["lap 1", "lap 2", "lap 3", "...", "lap t"]
for i, lab in enumerate(labels):
    x = 0.4 + i * 1.55
    if lab == "...":
        ax.text(x + 0.55, 1.9, "...", fontsize=18, ha="center"); continue
    box(ax, x, 0.35, 1.1, 0.7, f"x_{lab.split()[1]}", col="grey")
    box(ax, x, 1.55, 1.1, 0.8, "GRU", col="purple")
    arrow(ax, (x + 0.55, 1.05), (x + 0.55, 1.55))
    if i:
        arrow(ax, (x - 0.45, 1.95), (x, 1.95))
    ax.text(x - 0.25, 2.12, ("h_(t-1)" if lab == "lap t" else f"h_{i}") if i else "", fontsize=9, color="#0F6E56", ha="center")
ax.text(0.4, 2.75, "same weights at every lap; h = memory (H = hidden size numbers)", fontsize=9.5, color="#534AB7")
x = 0.4 + 4 * 1.55 + 1.1
arrow(ax, (x, 1.95), (x + 0.6, 1.95)); ax.text(x + 0.05, 2.12, "h_t", fontsize=9, color="#0F6E56")
box(ax, x + 0.6, 1.55, 1.1, 0.8, "dropout", col="grey", fs=10)
arrow(ax, (x + 1.7, 1.95), (x + 2.0, 1.95))
box(ax, x + 2.0, 1.55, 1.2, 0.8, "Linear", "H -> 1", "blue", 10)
arrow(ax, (x + 3.2, 1.95), (x + 3.5, 1.95))
box(ax, x + 3.5, 1.4, 1.5, 1.1, "score", "predicted\nposition", "coral", 10)
ax.text(x + 4.25, 0.75, "sort all running\ndrivers' scores\n-> ranks 1..N", ha="center", fontsize=9, color="#993C1D")
save(fig, "diag_model")

# 6. Splits & leakage ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 2.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 2.6); ax.axis("off")
box(ax, 0.3, 1.0, 3.2, 1.1, "2022: TRAIN (22 races)", "learn weights; fit the scaler\n(mean, std) here only", "teal")
box(ax, 3.9, 1.0, 3.2, 1.1, "2023: VALIDATION (22)", "pick hidden size,\nearly-stopping epoch", "amber")
box(ax, 7.5, 1.0, 3.2, 1.1, "2024: TEST (24)", "touched once,\nfor the final numbers", "coral")
arrow(ax, (3.5, 1.55), (3.9, 1.55)); arrow(ax, (7.1, 1.55), (7.5, 1.55))
ax.text(0.3, 0.45, "Split by season (whole races), so no race is in two splits. Official results are only labels, never inputs.",
        fontsize=9.5, color="#444")
save(fig, "diag_splits")
print("diagrams written:", sorted(f for f in os.listdir(OUT) if f.startswith("diag")))
