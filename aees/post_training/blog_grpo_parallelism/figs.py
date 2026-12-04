"""Figures for the GRPO parallelism post (img/*.png).

    uv run --python 3.12 --with matplotlib python blog_grpo_parallelism/figs.py

Concept diagrams (TP, SP, DP, CP) and our layout are drawn in data coordinates on an axis-free canvas. Every measured
number drawn in the data figures is quoted from the run records cited in the post.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = Path(__file__).parent
IMG = HERE / "img"
IMG.mkdir(exist_ok=True)

# One colour per tensor-parallel rank, the same in every figure: (edge, fill)
GPU = [("#2a6fc9", "#dce9f9"), ("#d9622b", "#fbe3d7"), ("#178f66", "#d5f0e5"), ("#6a55d4", "#e5e0fa")]
INK, INK2, MUTE, LINE, SURF = "#1b1f27", "#4a5160", "#868c97", "#cfd4dc", "#ffffff"
REPL_E, REPL_F = "#8d95a3", "#eceef2"          # a full (replicated) tensor
NOTE_F = "#f5f6f8"
SANS, MONO = ["Avenir Next", "DejaVu Sans"], ["Menlo", "DejaVu Sans Mono"]

plt.rcParams.update({"font.family": SANS, "font.size": 11, "figure.facecolor": SURF, "savefig.facecolor": SURF})


def canvas(w, h, xmax, ymax):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def title(ax, x, y, head, sub=None):
    ax.text(x, y, head, fontsize=17, fontweight="bold", color=INK, va="top")
    if sub:
        ax.text(x, y - 3.4, sub, fontsize=11.5, color=INK2, va="top")


def rect(ax, x, y, w, h, fc, ec, lw=1.4, ls="-", hatch=None, r=0.6, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                       hatch=hatch, zorder=z)
    ax.add_patch(p)
    return p


def label(ax, x, y, s, size=10.5, color=INK, mono=False, ha="center", va="center", weight="normal", z=5, **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, zorder=z,
            family=MONO if mono else SANS, **kw)


def arrow(ax, a, b, color=INK2, lw=1.4, style="-|>", ms=12, ls="-", z=3, conn="arc3"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, ls=ls, zorder=z,
                                 connectionstyle=conn, shrinkA=0, shrinkB=0))


def chip(ax, x, y, k, text=None, w=7.2, h=3.2):
    e, f = GPU[k % 4]
    rect(ax, x, y, w, h, e, e, r=1.2)
    label(ax, x + w / 2, y + h / 2, text or f"GPU {k}", size=10, color="white", weight="bold")


def collective(ax, x, y0, y1, name, color=INK, side="right", sub=None):
    """A vertical bracket spanning the lanes it joins, with the collective's name."""
    ax.plot([x, x], [y0, y1], color=color, lw=2.6, solid_capstyle="round", zorder=4)
    for y in (y0, y1):
        ax.plot([x - 0.8, x], [y, y], color=color, lw=2.6, solid_capstyle="round", zorder=4)
    tx = x + 1.2 if side == "right" else x - 1.2
    label(ax, tx, (y0 + y1) / 2 + (1.3 if sub else 0), name, size=10.5, weight="bold", color=color,
          ha="left" if side == "right" else "right", rotation=0)
    if sub:
        label(ax, tx, (y0 + y1) / 2 - 1.6, sub, size=9, color=INK2, ha="left" if side == "right" else "right")


def notes(ax, x, y, w, h, head, lines, size=10.5):
    rect(ax, x, y, w, h, NOTE_F, LINE, lw=1, r=1.2, z=1)
    label(ax, x + 1.6, y + h - 2.0, head, size=11.5, weight="bold", ha="left", va="top")
    yy = y + h - 6.0
    for ln in lines:
        if ln == "":
            yy -= 1.3
            continue
        bold = ln.startswith("**")
        txt = ln.strip("*")
        label(ax, x + 1.6, yy, txt, size=size, ha="left", va="top", color=INK if bold else INK2,
              weight="bold" if bold else "normal", wrap=False)
        yy -= 2.45


def save(fig, name):
    fig.savefig(IMG / name, dpi=200, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Figure 1: tensor parallel
def fig_tp():
    fig, ax = canvas(13.5, 8.6, 135, 86)
    title(ax, 2, 84, "Tensor parallel (TP): every weight matrix is cut into slices, one per GPU",
          "One MLP block of width f, TP = 4. Each GPU multiplies the full input by its own slice; one all-reduce adds the partial outputs.")

    # the two weight matrices and how they are cut
    ax.text(14, 70.5, "MLP weights, cut 4 ways", fontsize=11, color=INK2, fontweight="bold", va="center")
    ax_ = 14
    for k in range(4):                                # A: h x 4h, cut by columns
        e, f = GPU[k]
        rect(ax, ax_ + k * 6.2, 61, 6.2, 6.2, f, e, r=0.2)
        label(ax, ax_ + k * 6.2 + 3.1, 64.1, f"A{k}", mono=True, size=10, color=e, weight="bold")
    label(ax, ax_ + 12.4, 59.4, "A  (h × f): split by columns", size=9.5, color=INK2)
    bx = 48
    for k in range(4):                                # B: 4h x h, cut by rows
        e, f = GPU[k]
        rect(ax, bx, 67.2 - (k + 1) * 2.4 + 0.0, 6.2, 2.4, f, e, r=0.2)
        label(ax, bx + 3.1, 67.2 - k * 2.4 - 1.2, f"B{k}", mono=True, size=8.5, color=e, weight="bold")
    label(ax, bx + 3.1, 56.6, "B  (f × h): split by rows", size=9.5, color=INK2)

    lanes = [46, 34, 22, 10]
    H = 8.6
    for k, y in enumerate(lanes):
        e, f = GPU[k]
        chip(ax, 1, y + H / 2 - 1.6, k)
        # X: full input, the same on every GPU
        rect(ax, 11, y, 9, H, REPL_F, REPL_E)
        label(ax, 15.5, y + H / 2 + 1.2, "X", mono=True, weight="bold")
        label(ax, 15.5, y + H / 2 - 1.6, "s × h", mono=True, size=8.5, color=INK2)
        label(ax, 22, y + H / 2, "×", size=14, color=INK2)
        rect(ax, 24, y + 1.2, 6.2, H - 2.4, f, e)
        label(ax, 27.1, y + H / 2, f"A{k}", mono=True, weight="bold", color=e)
        label(ax, 32.5, y + H / 2, "→", size=14, color=INK2)
        rect(ax, 35, y, 6.2, H, f, e)
        label(ax, 38.1, y + H / 2 + 1.2, f"Y{k}", mono=True, weight="bold", color=e)
        label(ax, 38.1, y + H / 2 - 1.6, "s × f/4", mono=True, size=8.5, color=INK2)
        label(ax, 43.5, y + H / 2, "×", size=14, color=INK2)
        rect(ax, 46, y + 3.1, 6.2, 2.4, f, e)
        label(ax, 49.1, y + H / 2, f"B{k}", mono=True, size=9, weight="bold", color=e)
        label(ax, 54.6, y + H / 2, "→", size=14, color=INK2)
        rect(ax, 57, y, 9, H, f, e, ls=(0, (4, 2)), lw=1.6)
        label(ax, 61.5, y + H / 2 + 1.2, f"Z{k}", mono=True, weight="bold", color=e)
        label(ax, 61.5, y + H / 2 - 1.8, "partial sum", size=8.5, color=INK2)
        arrow(ax, (66.4, y + H / 2), (69.6, y + H / 2))
        rect(ax, 79, y, 9, H, REPL_F, REPL_E)
        label(ax, 83.5, y + H / 2 + 1.2, "Z", mono=True, weight="bold")
        label(ax, 83.5, y + H / 2 - 1.6, "s × h", mono=True, size=8.5, color=INK2)
        arrow(ax, (72.4, y + H / 2), (78.6, y + H / 2))
    label(ax, 26, 7.3, "the activation (GeLU; SwiGLU in Qwen3.6) needs no", size=9, color=INK2)
    label(ax, 26, 5.2, "communication: each GPU owns whole columns of Y", size=9, color=INK2)
    collective(ax, 71, lanes[-1] + 0.6, lanes[0] + H - 0.6, "", color=INK)
    label(ax, 74, lanes[0] + H + 3.4, "all-reduce", size=10.5, weight="bold")
    label(ax, 74, lanes[0] + H + 1.4, "Z = Z0+Z1+Z2+Z3", size=8.5, color=INK2, mono=True)

    notes(ax, 92, 8, 41, 60, "What each GPU holds", [
        "**Weights: 1/4 of every layer",
        "A and B are cut 4 ways; attention is cut",
        "by heads the same way (Q, K, V by",
        "columns, the output projection by rows).",
        "",
        "**Activations: full size",
        "X and Z are whole on every GPU: the",
        "same tokens, the same copy, 4 times.",
        "",
        "**Communication: per block",
        "1 all-reduce forward, 1 backward,",
        "each the size of Z (s × h). Needs a fast",
        "link: NVLink inside one node.",
        "",
        "**Gradient math: unchanged",
        "Each slice's gradient is computed whole;",
        "only the final sum crosses GPUs.",
    ])
    save(fig, "f01_tensor_parallel.png")


# ---------------------------------------------------------------- Figure 2: sequence parallel
def seqbar(ax, x, y, w, h, k, full_ghost=True, all_k=False):
    """An s × h activation drawn with the sequence running top to bottom, cut into 4 token ranges."""
    if all_k:
        rect(ax, x, y, w, h, REPL_F, REPL_E)
        return
    if full_ghost:
        rect(ax, x, y, w, h, "none", LINE, ls=(0, (3, 2)), lw=1.1)
    e, f = GPU[k]
    q = h / 4
    rect(ax, x, y + h - (k + 1) * q, w, q, f, e, r=0.2, z=3)


def fig_sp():
    fig, ax = canvas(13.5, 7.4, 135, 74)
    title(ax, 2, 72.5, "Sequence parallel (SP): TP's replicated activations are cut along the tokens",
          "Same TP = 4 group. Outside the matmuls (norms, dropout, residual), each GPU keeps only its quarter of the tokens.")
    lanes = [46, 34, 22, 10]
    H = 8.6
    # region headers
    for x0, x1, name, sub in ((10, 31, "LayerNorm, dropout, residual", "split by tokens (SP)"),
                              (39, 66, "attention or MLP matmuls", "split by weights (TP, Fig. 1)"),
                              (74, 90, "dropout, residual", "split by tokens (SP)")):
        ax.plot([x0, x1], [59.2, 59.2], color=LINE, lw=1.2)
        label(ax, (x0 + x1) / 2, 62.6, name, size=10.5, weight="bold", color=INK)
        label(ax, (x0 + x1) / 2, 60.6, sub, size=9, color=INK2)
    for k, y in enumerate(lanes):
        e, f = GPU[k]
        chip(ax, 1, y + H / 2 - 1.6, k)
        seqbar(ax, 11, y, 5, H, k)
        label(ax, 20.4, y + H / 2 + 1.1, f"tokens", size=8.5, color=INK2)
        label(ax, 20.4, y + H / 2 - 1.1, ["0 – s/4", "s/4 – s/2", "s/2 – 3s/4", "3s/4 – s"][k], size=8.5, color=INK2, mono=True)
        arrow(ax, (25, y + H / 2), (27.8, y + H / 2))
        seqbar(ax, 31, y, 5, H, k, all_k=True)
        label(ax, 33.5, y + H / 2, "X", mono=True, weight="bold")
        arrow(ax, (36.6, y + H / 2), (39.4, y + H / 2))
        rect(ax, 40, y + 0.8, 20, H - 1.6, f, e)
        label(ax, 50, y + H / 2 + 1.1, f"X·A{k} → ·B{k}", mono=True, size=9.5, color=e, weight="bold")
        label(ax, 50, y + H / 2 - 1.3, "as in Fig. 1", size=8.5, color=INK2)
        arrow(ax, (60.4, y + H / 2), (63.2, y + H / 2))
        rect(ax, 63.6, y, 5, H, f, e, ls=(0, (4, 2)), lw=1.6)
        label(ax, 66.1, y + H / 2, "Z", mono=True, size=9, weight="bold", color=e)
        arrow(ax, (69.2, y + H / 2), (74.4, y + H / 2))
        seqbar(ax, 75, y, 5, H, k)
        label(ax, 84.6, y + H / 2, "summed,\nown tokens", size=8.5, color=INK2)
    collective(ax, 28.6, lanes[-1] + 0.6, lanes[0] + H - 0.6, "", color=INK)
    label(ax, 28.6, 7.6, "all-gather", size=10, weight="bold")
    label(ax, 28.6, 5.6, "tokens → full X", size=8.5, color=INK2)
    collective(ax, 71.8, lanes[-1] + 0.6, lanes[0] + H - 0.6, "", color=INK)
    label(ax, 71.8, 7.6, "reduce-scatter", size=10, weight="bold")
    label(ax, 71.8, 5.6, "sum, then split tokens", size=8.5, color=INK2)

    notes(ax, 93, 8, 40, 60, "SP versus plain TP", [
        "**Memory: ÷4 outside the matmuls",
        "Norm, dropout and residual activations",
        "were whole on every GPU under TP.",
        "With SP each GPU stores s/4 tokens.",
        "",
        "**Communication: the same bytes",
        "TP's all-reduce = reduce-scatter +",
        "all-gather. SP moves the two halves to",
        "the edges of the matmul region.",
        "",
        "**Scope: inside the TP group only",
        "SP needs TP. Attention still sees every",
        "token: the all-gather restores the full",
        "sequence before the matmuls.",
        "",
        "**Gradient math: unchanged",
        "Norms act per token; nothing is",
        "approximated or reordered.",
    ])
    save(fig, "f02_sequence_parallel.png")


# ---------------------------------------------------------------- Figure 3: data parallel
def fig_dp():
    fig, ax = canvas(13.5, 8.2, 135, 82)
    title(ax, 2, 80, "Data parallel (DP): whole copies of the model train on different trajectories",
          "DP = 2. Each copy computes gradients on its own half of the batch; one all-reduce averages them before the update.")
    # batch
    for i in range(16):
        e, f = (GPU[0] if i < 8 else GPU[1])
        rect(ax, 14 + i * 3.4, 64, 2.8, 3.8, f, e, r=0.3)
    label(ax, 14 + 8 * 3.4 - 0.3, 70.0, "one step's batch of trajectories (16 shown)", size=10, color=INK2)
    arrow(ax, (27.5, 63.4), (22.25, 60.1))
    arrow(ax, (54.7, 63.4), (50.25, 60.1))
    for c, (x, name) in enumerate(((10, "copy 1"), (38, "copy 2"))):
        e, f = GPU[c]
        rect(ax, x, 30, 34 - 9.5, 26, "white", INK2, lw=1.6, r=1.4)
        label(ax, x + 12.25, 53.2, f"model {name}", size=11.5, weight="bold")
        chip(ax, x + 8.65, 56.9, c, w=7.2, h=2.8)
        label(ax, x + 12.25, 50.6, "every weight (or one TP group)", size=9, color=INK2)
        for j in range(5):
            rect(ax, x + 2.5, 36 + j * 2.7, 19.5, 2.1, REPL_F, REPL_E, lw=1, r=0.3)
        label(ax, x + 12.25, 33.0, "forward + backward", size=9.5, color=INK2)
        rect(ax, x + 4.5, 22, 15.5, 5, f, e)
        label(ax, x + 12.25, 24.5, f"gradient g{c + 1}", mono=True, size=10, weight="bold", color=e)
        arrow(ax, (x + 12.25, 29.6), (x + 12.25, 27.4))
    # all-reduce
    rect(ax, 18, 8, 46, 8, "#fff7e6", "#c98a00", lw=1.6, r=1.2)
    label(ax, 41, 13.4, "all-reduce:  ḡ = (g1 + g2) / 2", size=11.5, weight="bold", mono=False)
    label(ax, 41, 10.2, "both copies apply the same update, so they stay identical", size=9.5, color=INK2)
    arrow(ax, (22.25, 21.6), (30, 16.4))
    arrow(ax, (50.25, 21.6), (52, 16.4))
    arrow(ax, (18, 12), (8, 12), conn="arc3")
    arrow(ax, (8, 12), (8, 43), style="-")
    arrow(ax, (8, 43), (9.6, 43))
    arrow(ax, (64, 12), (66, 12), style="-")
    arrow(ax, (66, 12), (66, 43), style="-")
    arrow(ax, (66, 43), (62.6, 43))
    label(ax, 6.6, 28, "update", size=9, color=INK2, rotation=90)
    label(ax, 67.8, 28, "update", size=9, color=INK2, rotation=90)

    notes(ax, 74, 22, 59, 48, "What DP buys and costs", [
        "**Throughput: ×2",
        "Two copies run two independent halves of the batch at",
        "the same time. Nothing inside a trajectory is split.",
        "",
        "**Memory per copy: unchanged",
        "Each copy holds everything it would hold alone. DP never",
        "makes a long trajectory fit; it needs the copy to fit first.",
        "",
        "**Communication: once per step",
        "Only the gradients cross between copies. With LoRA these",
        "are the adapter's, not the 27B base model's.",
        "",
        "**Gradient math: unchanged",
        "The average of per-copy gradients is the full-batch",
        "gradient; only the summation order differs.",
    ])
    save(fig, "f03_data_parallel.png")


# ---------------------------------------------------------------- Figure 4: context parallel
def fig_cp():
    """What CP adds on top of TP + SP, along the token dimension only (TP's width split is the same in every layout).
    One Transformer layer as a row of stages: per-token stages (RMSNorm, residual add) and weight-matmul blocks
    (attention, MLP, and after the last layer the output layer). Memory per GPU from the post's estimate."""
    fig, ax = canvas(13.5, 13.4, 135, 134)
    title(ax, 2, 132.5, "Context parallel (CP): what it splits that TP and SP cannot",
          "One Qwen3.6 layer, stage by stage. The bars are the 65,536 tokens of one trajectory; dark: the tokens GPU 0 holds.")
    label(ax, 2, 120.5, "A", size=13, weight="bold", color=GPU[0][0], ha="left")
    label(ax, 5, 120.5, "Where each layout splits the tokens, inside one layer", size=12.5, weight="bold", ha="left")
    stages = [  # name, sub, kind ("pt": per token, no weight matmul; "mm": weight matmuls), width
        ("RMSNorm", "rescale each token", "pt", 10.5), ("Attention", "Q, K, V · attend · out", "mm", 21.5),
        ("+ residual", "add block input", "pt", 10.5), ("RMSNorm", "rescale each token", "pt", 10.5),
        ("MLP", "gate, up · SwiGLU · down", "mm", 21.5), ("+ residual", "add block input", "pt", 10.5),
        ("Logits", "after the 64th layer", "mm", 16)]
    gap, x0 = 1.4, 24.6
    xs, x = [], x0
    for st in stages:
        xs.append(x)
        x += st[3] + gap
    PT_F, MM_F = "#f1f2f5", "#e4ecf8"
    for (name, sub, kind, w), x in zip(stages, xs):
        rect(ax, x, 104, w, 9.5, PT_F if kind == "pt" else MM_F, MUTE if kind == "pt" else GPU[0][0], lw=1.1, r=0.8)
        label(ax, x + w / 2, 110.2, name, size=9.6, weight="bold")
        label(ax, x + w / 2, 107.0, sub, size=7.6, color=INK2)
    for x, (_, _, kind, w) in zip(xs[:-1], stages[:-1]):
        arrow(ax, (x + w + 0.1, 108.7), (x + w + gap - 0.1, 108.7), color=INK2, lw=1.0, ms=6)
    label(ax, 2, 112.0, "one layer", size=9, color=INK2, ha="left", weight="bold")
    label(ax, 2, 109.6, "(×64), then", size=9, color=INK2, ha="left")
    label(ax, 2, 107.2, "the logits", size=9, color=INK2, ha="left")
    rect(ax, x0, 100.2, 4, 2, PT_F, MUTE, lw=1, r=0.3)
    label(ax, x0 + 5, 101.2, "per token: no weight matrix for TP to split, so without SP every GPU holds all tokens",
          size=8.6, color=INK2, ha="left")
    rect(ax, x0 + 70, 100.2, 4, 2, MM_F, GPU[0][0], lw=1, r=0.3)
    label(ax, x0 + 75, 101.2, "weight matmuls: TP splits the width by 4", size=8.6, color=INK2, ha="left")

    def share(kind, layout, name):
        """GPU 0's token intervals (fractions of the sequence) at a stage, and a label."""
        if layout == "TP4":
            return [(0, 1)], "all"
        if layout == "TP4 + SP":
            return ([(0, .25)], "¼") if kind == "pt" else ([(0, 1)], "all")
        return ([(0, .125)], "⅛") if kind == "pt" else ([(0, .25), (.75, 1)], "½")
    rows = [("TP4", 91.5), ("TP4 + SP", 79.5), ("TP4 + SP + CP2", 67.5)]
    for layout, y in rows:
        label(ax, 2, y + 2.6, layout, size=10.5, weight="bold", ha="left")
        label(ax, 2, y + 0.3, {"TP4": "all tokens everywhere", "TP4 + SP": "SP: ¼ between matmuls",
                               "TP4 + SP + CP2": "CP: ½ everywhere"}[layout], size=8.4, color=INK2, ha="left")
        for (name, sub, kind, w), x in zip(stages, xs):
            ivals, tag = share(kind, layout, name)
            rect(ax, x, y, w, 5, "white", LINE, lw=1, r=0.3, z=2)
            for a_, b_ in ivals:
                rect(ax, x + a_ * w, y, (b_ - a_) * w, 5, GPU[0][0], GPU[0][0], lw=0.6, r=0.2, z=3)
            if layout == "TP4 + SP + CP2" and name == "Attention":
                rect(ax, x + .25 * w, y, .5 * w, 5, "none", GPU[0][0], lw=1.3, ls=(0, (2, 1.5)), r=0.2, z=4)
            label(ax, x + w / 2, y - 1.6, tag, size=8.8, weight="bold", color=INK if tag != "all" else INK2)
        if layout == "TP4 + SP":
            for i, (name, sub, kind, w) in enumerate(stages):
                if kind == "mm" and name != "Logits":
                    x = xs[i]
                    label(ax, x - gap / 2, y + 6.6, "AG", size=7.4, color=GPU[1][0], weight="bold")
                    label(ax, x + w + gap / 2, y + 6.6, "RS", size=7.4, color=GPU[1][0], weight="bold")
    label(ax, 5, 61.0, "SP all-gathers (AG) the tokens before each matmul block and reduce-scatters (RS) them after it, so inside "
          "attention, the MLP and the logits GPU 0 still holds all", size=8.8, color=INK2, ha="left")
    label(ax, 5, 58.8, "65,536 tokens. CP gives each rank its own chunks (GPU 0: chunks 0 and 3) everywhere; in attention it "
          "also needs the other chunks' keys and values (dashed).", size=8.8, color=INK2, ha="left")

    # B: memory per GPU (the post's estimate)
    label(ax, 2, 52.5, "B", size=13, weight="bold", color=GPU[0][0], ha="left")
    label(ax, 5, 52.5, "What it is worth: estimated memory per GPU", size=12.5, weight="bold", ha="left")
    bx = fig.add_axes([0.2, 0.12, 0.33, 0.235])
    lays = [  # label, weights + LoRA, saved inputs, one layer recomputed, logits low, logits high
        ("TP4 + SP", 14.5, 10.7, 4, 8, 16), ("TP4 + SP + CP2", 14.5, 5.4, 2, 4, 8),
        ("TP4 + SP,\nlogits in 4 chunks (ours)", 14.5, 10.7, 4, 2, 4)]
    parts = [("weights + LoRA", "#5b6b82"), ("saved layer inputs", GPU[0][0]), ("one layer recomputed", GPU[2][0]),
             ("logits + gradient", GPU[1][0])]
    for i, (name, *v) in enumerate(lays[::-1]):
        left = 0
        for (pn, col), val in zip(parts[:3], v[:3]):
            bx.barh(i, val, left=left, color=col, height=0.55, edgecolor="white", lw=1)
            left += val
        bx.barh(i, v[3], left=left, color=parts[3][1], height=0.55, edgecolor="white", lw=1)
        bx.barh(i, v[4] - v[3], left=left + v[3], color="white", ec=parts[3][1], hatch="////", height=0.55, lw=1)
        bx.text(left + v[4] + 1, i, f"{left + v[3]:.0f}–{left + v[4]:.0f} GB", va="center", fontsize=9.5,
                fontweight="bold", color=INK)
    bx.set_yticks(range(3), [l[0] for l in lays][::-1], fontsize=9.2)
    bx.set_xlim(0, 60)
    bx.set_xlabel("GB per GPU (estimate; hatched: logits range)", fontsize=8.8, color=INK2)
    for sp_ in ("top", "right", "left"):
        bx.spines[sp_].set_visible(False)
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="x", color="#e9ebef")
    bx.set_axisbelow(True)
    bx.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for _, c in parts], labels=[n for n, _ in parts],
              loc="upper center", bbox_to_anchor=(0.42, -0.3), ncol=2, frameon=False, fontsize=8.6)

    # C: the price, traffic CP adds
    label(ax, 74, 52.5, "C", size=13, weight="bold", color=GPU[0][0], ha="left")
    label(ax, 77, 52.5, "The price: tokens' data now crosses GPUs", size=12.5, weight="bold", ha="left")
    own = [0, 1, 1, 0]
    gx, gy, c = 79, 21, 6.2
    for qi in range(4):
        for kj in range(4):
            x, y = gx + kj * c, gy + (3 - qi) * c
            if kj > qi:
                rect(ax, x, y, c, c, "white", LINE, lw=0.7, r=0.1)
                continue
            e, f = GPU[own[qi]]
            remote = own[kj] != own[qi]
            rect(ax, x, y, c, c, f, e, lw=1.0, r=0.1, hatch="..." if remote else None)
    for i in range(4):
        label(ax, gx - 1.0, gy + (3 - i) * c + c / 2, f"Q{i}", mono=True, size=8.2, color=GPU[own[i]][0], ha="right")
        label(ax, gx + i * c + c / 2, gy - 1.4, f"KV{i}", mono=True, size=8.2, color=GPU[own[i]][0])
    label(ax, 108.5, 44.5, "Attention, one layer", size=9.4, weight="bold", ha="left")
    for i, ln in enumerate(["rows: query chunks", "columns: key-value chunks", "colour: the GPU computing it",
                            "dotted: K and V from the other", "GPU, sent around a ring;", "their gradients go back"]):
        label(ax, 108.5, 41.6 - i * 2.4, ln, size=8.5, color=INK2 if i < 3 else INK, ha="left")
    label(ax, 77, 15.4, "Gated DeltaNet (48 of 64 layers): the recurrent state passes chunk to chunk", size=8.8,
          weight="bold", ha="left")
    cx = [81, 94, 107, 120]
    for i, x in enumerate(cx):
        e, f = GPU[own[i]]
        rect(ax, x - 4.4, 7.6, 8.8, 4.4, f, e, r=0.6)
        label(ax, x, 9.8, f"chunk {i}", size=8.6, color=e, weight="bold")
        if i < 3:
            arrow(ax, (x + 4.6, 9.8), (cx[i + 1] - 4.6, 9.8), color=INK, lw=1.4, ms=9)
    label(ax, 77, 4.6, "GPU 0 → GPU 1 → GPU 1 → GPU 0: the state crosses GPUs twice, forward and backward", size=8.4,
          color=INK2, ha="left")
    save(fig, "f04_context_parallel.png")


# ---------------------------------------------------------------- Figure 5: our layout (also the closing figure)
def chevron(ax, x, y, w, h, fc, ec, first=False):
    d = 1.6
    pts = [(x, y), (x + w - d, y), (x + w, y + h / 2), (x + w - d, y + h), (x, y + h)]
    if not first:
        pts.append((x + d, y + h / 2))
    ax.add_patch(plt.Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.2, zorder=2))


def fig_layout():
    fig, ax = canvas(13.5, 16.4, 135, 164)
    title(ax, 2, 163, "Our layout: TP4 + SP + DP2 on one 8×H100 node",
          "Two copies of the model, each cut across four GPUs. Every 65,536-token trajectory runs whole inside one copy.")

    # A: the node, its ranks and its traffic
    label(ax, 2, 151.5, "A", size=13, weight="bold", color=GPU[0][0], ha="left")
    label(ax, 5, 151.5, "The eight GPUs, their ranks, and who talks to whom", size=12.5, weight="bold", ha="left")
    rect(ax, 2, 86, 131, 62.5, "white", INK2, lw=1.6, r=1.4, z=1)
    label(ax, 4.5, 145.6, "one 8 × H100 80 GB node · NVLink through NVSwitch", size=9.5, color=INK2, weight="bold", ha="left")
    label(ax, 130.5, 145.6, "global rank = 4 × dp + tp   ·   TP group: same dp   ·   DP pair: same tp", size=9.5,
          color=INK2, weight="bold", ha="right")
    w, h, step, x0 = 27, 16, 33.6, 4.3
    for d, (ty, lab, sub) in enumerate(((122, "TP group 0  =  model copy 1  =  DP rank 0", "global ranks 0–3 · half of each batch"),
                                        (97, "TP group 1  =  model copy 2  =  DP rank 1", "global ranks 4–7 · the other half"))):
        label(ax, 4.5, ty + h + 3.2 if d == 0 else ty - 2.9, lab, size=10.5, weight="bold", ha="left")
        label(ax, 130.5, ty + h + 3.2 if d == 0 else ty - 2.9, sub, size=9.3, color=INK2, ha="right")
        for t in range(4):
            e, f = GPU[t]
            x = x0 + t * step
            rect(ax, x, ty, w, h, f, e, lw=1.8, r=1.0)
            rect(ax, x + 1.2, ty + h - 4.3, 7.6, 3.2, e, e, r=0.8, z=3)
            label(ax, x + 5.0, ty + h - 2.7, f"GPU {4 * d + t}", size=9.5, color="white", weight="bold")
            label(ax, x + 10.0, ty + h - 2.7, f"rank {4 * d + t} · tp {t} · dp {d}", size=9.2, color=e, weight="bold", ha="left")
            vals = [("weights", "¼ of every matrix · 13.5 GB"), ("LoRA", "142.6M params · ½ of Adam"),
                    ("vocab", f"{62080 * t:,} – {62080 * (t + 1) - 1:,}"), ("tokens", f"{16384 * t:,} – {16384 * (t + 1) - 1:,}")]
            for i, (k, v) in enumerate(vals):
                yy = ty + h - 6.6 - i * 2.55
                label(ax, x + 1.4, yy, k, size=8.4, color=INK2, weight="bold", ha="left")
                label(ax, x + 7.6, yy, v, size=8.4, color=INK, ha="left")
            if t < 3:
                ym = ty + h / 2 + 0.6
                arrow(ax, (x + w + 0.5, ym), (x + step - 0.5, ym), color=INK, lw=1.6, style="<|-|>", ms=10)
                label(ax, x + w + (step - w) / 2, ym + 1.6, "AG", size=7.8, color=INK2, weight="bold")
                label(ax, x + w + (step - w) / 2, ym - 1.6, "RS", size=7.8, color=INK2, weight="bold")
    for t in range(4):
        e, _ = GPU[t]
        xm = x0 + t * step + 5.5
        arrow(ax, (xm, 121.4), (xm, 113.6), color=e, lw=2.2, style="<|-|>", ms=12)
        label(ax, xm + 1.6, 117.5, f"DP pair ({t},{t + 4})", size=9.3, color=e, weight="bold", ha="left")
    ax.plot([4.5, 130.5], [92.2, 92.2], color=LINE, lw=1)
    arrow(ax, (4.8, 90.2), (9.6, 90.2), color=INK, lw=1.6, style="<|-|>", ms=9)
    label(ax, 11, 90.2, "TP traffic, inside a group, every layer: all-gather (AG) before the matmuls, reduce-scatter (RS) after; "
          "in forward, recompute and backward", size=9, ha="left")
    arrow(ax, (7.2, 89.0), (7.2, 86.9), color=GPU[0][0], lw=1.8, style="<|-|>", ms=7)
    label(ax, 11, 87.9, "DP traffic, between groups, once per step: each pair reduce-scatters its LoRA gradients in fp32, "
          "each GPU updates half of the Adam state, and an all-gather returns the new weights",
          size=9, ha="left")

    # B: one layer inside a TP group
    label(ax, 2, 80.5, "B", size=13, weight="bold", color=GPU[0][0], ha="left")
    label(ax, 5, 80.5, "What the four GPUs of a TP group do in every layer", size=12.5, weight="bold", ha="left")
    label(ax, 5, 77.6, "Each GPU runs this on its own slice; the AG and RS arrows in A are these two collectives.", size=9.5,
          color=INK2, ha="left")
    boxes = [("my ¼ of the tokens", "16,384 × 5,120"), ("all 65,536 tokens", "65,536 × 5,120"),
             ("× my weight slice", "¼ of heads, ¼ of W₁ columns"), ("× my slice of W₂ rows", "partial sums, all tokens"),
             ("my ¼ of the tokens", "summed over the 4 GPUs")]
    bw, bstep = 22.6, 27.1
    for i, (t1, t2) in enumerate(boxes):
        x = 2 + i * bstep
        rect(ax, x, 64.5, bw, 7.4, NOTE_F if i in (0, 4) else "white", INK2, lw=1.2, r=0.8)
        label(ax, x + bw / 2, 69.4, t1, size=9.6, weight="bold")
        label(ax, x + bw / 2, 66.8, t2, size=8.6, color=INK2)
        if i < 4:
            arrow(ax, (x + bw + 0.5, 68.2), (x + bstep - 0.5, 68.2), color=INK, lw=1.6)
    for i, name in ((0, "all-gather"), (3, "reduce-scatter")):
        xm = 2 + i * bstep + bw + (bstep - bw) / 2
        label(ax, xm, 73.6, name, size=8.6, color="white", weight="bold",
              bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc="#2b3445", ec="none"))
    label(ax, 2, 61.6, "Twice per layer (attention, then MLP). Norms and residual adds touch only the GPU's own ¼ of the tokens: "
          "that is SP, and it is why saved inputs are 10.7 GB per GPU, not 42.9.", size=9.2, color=INK2, ha="left")

    # C: logits in 4 chunks
    label(ax, 2, 55, "C", size=13, weight="bold", color=GPU[0][0], ha="left")
    label(ax, 5, 55, "Logits in 4 chunks, on each GPU", size=12.5, weight="bold", ha="left")
    ys = [44.5, 38.5, 32.5, 26.5]
    for i, y in enumerate(ys):
        hot = i == 1
        rect(ax, 5.5, y, 4, 5.4, "#8d95a3" if hot else REPL_F, REPL_E, lw=1, r=0.3)
        label(ax, 4.2, y + 2.7, str(i + 1), size=9, color=INK2, ha="right")
        rect(ax, 76, y, 3, 5.4, GPU[2][0] if hot else REPL_F, GPU[2][0] if hot else REPL_E, lw=1, r=0.3)
    label(ax, 7.5, 24.4, "h", size=10, weight="bold")
    label(ax, 7.5, 22.4, "65,536 × 5,120", size=8.4, color=INK2)
    rect(ax, 24, 26.5, 31, 23.4, "white", MUTE, lw=1.1, ls=(0, (3, 2)), r=0.6, z=1)
    rect(ax, 24.4, 38.7, 30.2, 5.0, GPU[1][0], GPU[1][0], r=0.4)
    label(ax, 39.5, 41.2, "16,384 × 62,080 logits ≈ 2 GB", size=9.2, color="white", weight="bold")
    label(ax, 39.5, 47.2, "one chunk exists at a time", size=9, color=INK2)
    label(ax, 39.5, 34.2, "never held whole:", size=9, color=INK2)
    label(ax, 39.5, 31.6, "65,536 × 62,080 ≈ 8 GB,", size=9, color=INK2)
    label(ax, 39.5, 29.2, "16 GB in fp32", size=9, color=INK2)
    label(ax, 39.5, 24.4, "logits for my ¼ of the vocabulary", size=9.5, weight="bold")
    arrow(ax, (10.2, 41.2), (23.4, 41.2), color=INK, lw=1.6)
    label(ax, 16.8, 44.6, "chunk 2 ×", size=9, weight="bold")
    label(ax, 16.8, 42.6, "my W_out slice", size=8.6, color=INK2)
    arrow(ax, (55.6, 41.2), (75.4, 41.2), color=INK, lw=1.6)
    label(ax, 65.5, 47.8, "log-softmax over", size=8.8, weight="bold")
    label(ax, 65.5, 45.9, "the full vocabulary:", size=8.8, weight="bold")
    label(ax, 65.5, 38.6, "max and sum per token", size=8.4, color=INK2)
    label(ax, 65.5, 36.7, "all-reduced across 4 GPUs", size=8.4, color=INK2)
    label(ax, 77.5, 24.4, "log p", size=10, weight="bold")
    label(ax, 77.5, 22.4, "65,536", size=8.4, color=INK2)
    label(ax, 2, 19.6, "Each chunk is checkpointed: its logits are freed after forward and rebuilt in backward. Prompt rows are skipped.",
          size=9.2, color=INK2, ha="left")

    # D: activation checkpointing
    label(ax, 82, 55, "D", size=13, weight="bold", color=GPU[0][0], ha="left")
    label(ax, 85, 55, "Activation checkpointing, every layer", size=12.5, weight="bold", ha="left")
    label(ax, 83, 50.6, "forward: keep only each layer's input", size=9.2, weight="bold", ha="left")
    arrow(ax, (83, 48.8), (133, 48.8), color=INK, lw=1.5)
    names = ["L1", "L2", "L3", "…", "L62", "L63", "L64"]
    for i, n in enumerate(names):
        x = 84 + i * 7.0
        if n == "…":
            label(ax, x + 2.8, 43.5, "…", size=12, color=INK2)
            continue
        hot = n == "L63"
        rect(ax, x, 41, 5.6, 5, GPU[2][1] if hot else "white", GPU[2][0] if hot else INK2, lw=1.6 if hot else 1.1, r=0.5)
        label(ax, x + 2.8, 43.5, n, size=9.2, weight="bold")
        ax.add_patch(plt.Polygon([(x - 0.9, 43.5), (x, 44.6), (x + 0.9, 43.5), (x, 42.4)], fc=GPU[0][0], ec="none", zorder=4))
    arrow(ax, (133, 38.2), (83, 38.2), color=GPU[2][0], lw=1.6)
    label(ax, 83, 35.8, "backward: rebuild one layer from its input,", size=9.2, weight="bold", ha="left")
    label(ax, 83, 33.8, "take its gradient, free it, move left", size=9, color=INK2, ha="left")
    ax.add_patch(plt.Polygon([(83.4, 29.6), (84.3, 30.5), (85.2, 29.6), (84.3, 28.7)], fc=GPU[0][0], ec="none", zorder=4))
    label(ax, 86.6, 29.6, "saved input: 168 MB per layer per GPU, 10.7 GB in all", size=9, ha="left")
    rect(ax, 83.4, 25.4, 1.8, 1.8, GPU[2][1], GPU[2][0], lw=1.2, r=0.2)
    label(ax, 86.6, 26.3, "rebuilt layer: 3–4 GB, for a moment; costs one extra forward", size=9, ha="left")

    # E: inside one training step
    label(ax, 2, 14.6, "E", size=13, weight="bold", color=GPU[0][0], ha="left")
    label(ax, 5, 14.6, "Inside one training step", size=12.5, weight="bold", ha="left")
    stages = [("1  Batch", "scored trajectories,", "half per DP rank"),
              ("2  Forward", "each trajectory whole in", "one TP group; save inputs"),
              ("3  Loss", "log-probs from logits", "in 4 chunks; GRPO loss"),
              ("4  Backward", "rebuild layers one by one;", "LoRA gradients"),
              ("5  DP reduce-scatter", "sum LoRA gradients over", "(0,4) … (3,7); keep half, fp32"),
              ("6  Update", "Adam on its half; all-gather", "weights, send to SGLang")]
    for i, (hd, l1, l2) in enumerate(stages):
        x = 2 + i * 21.9
        chevron(ax, x, 2.6, 21.4, 9.0, NOTE_F if i % 2 == 0 else "#e9eff8", INK2, first=(i == 0))
        label(ax, x + (2.4 if i else 1.4), 9.6, hd, size=10, weight="bold", ha="left")
        label(ax, x + (2.4 if i else 1.4), 6.6, l1, size=8.5, color=INK2, ha="left")
        label(ax, x + (2.4 if i else 1.4), 4.6, l2, size=8.5, color=INK2, ha="left")
    label(ax, 2, 0.6, "Steps 2–4 repeat for each trajectory on its TP group; the two groups work in parallel on different trajectories.",
          size=9.2, color=INK2, ha="left")
    save(fig, "f05_our_layout.png")


# ---------------------------------------------------------------- Measured memory, per option we tried
def fig_measured():
    rows = [  # label, refused (lo, hi), largest refused GiB (or text), peak GiB, highlight
        ("Logits whole, 1 layer per checkpoint", (563, 563), 7.52, 32.7, False),
        ("Logits in 2 chunks", (674, 674), 3.43, None, False),
        ("Logits in 4 chunks  (chosen)", (88, 88), 0.62, None, True),
        ("Logits in 8 chunks  (3.4× slower step)", (0, 0), "none refused", None, False),
        ("2 layers per checkpoint", (404, 404), None, 29.7, False),
        ("4 layers per checkpoint", (467, 467), None, 35.3, False),
        ("8 layers per checkpoint", (909, 909), None, 50.8, False),
        ("Production, first step", (179, 502), 1.0, None, False),
    ]
    fig = plt.figure(figsize=(13, 5.6))
    axes = [fig.add_axes([0.26 + i * 0.255, 0.13, 0.215, 0.68]) for i in range(3)]
    heads = ["(a) Allocations refused and retried", "(b) Largest refused allocation", "(c) Peak memory in use"]
    xl = ["count, one training step", "GiB", "GiB per GPU"]
    lims = [1050, 9.5, 92]
    n = len(rows)
    for j, a in enumerate(axes):
        for i, (name, ref, big, peak, hot) in enumerate(rows):
            y = n - 1 - i
            col = GPU[0][0] if hot else "#9aa1ad"
            prod = name.startswith("Production")
            if j == 0:
                lo, hi = ref
                if prod:
                    a.barh(y, hi - lo, left=lo, color="white", ec="#9aa1ad", hatch="///", height=0.6)
                    a.text(hi + 15, y, f"{lo}–{hi}", va="center", fontsize=10, fontweight="bold", color=INK)
                else:
                    a.barh(y, hi, color=col, height=0.6)
                    a.text(hi + 15, y, f"{hi}", va="center", fontsize=10, fontweight="bold", color=INK)
            elif j == 1:
                if isinstance(big, str):
                    a.text(0.15, y, big, va="center", fontsize=9.5, fontweight="bold", color=INK)
                elif big is None:
                    a.text(0.15, y, "not recorded", va="center", fontsize=9.3, color=MUTE)
                else:
                    a.barh(y, big, color="#c4c8cf" if prod else col, height=0.6)
                    a.text(big + 0.15, y, ("about 1 GiB" if prod else f"{big:.2f} GiB"), va="center", fontsize=10,
                           fontweight="bold", color=INK)
            else:
                if peak is None:
                    a.text(1.5, y, "not recorded", va="center", fontsize=9.3, color=MUTE)
                else:
                    a.barh(y, peak, color=col, height=0.6)
                    a.text(peak + 1.2, y, f"{peak} GiB", va="center", fontsize=10, fontweight="bold", color=INK)
        a.set_xlim(0, lims[j])
        a.set_ylim(-0.6, n - 0.4)
        a.set_yticks(range(n), [r[0] for r in rows][::-1] if j == 0 else [])
        if j == 0:
            for lab, r in zip(a.get_yticklabels(), rows[::-1]):
                if r[4]:
                    lab.set_color(GPU[0][0]); lab.set_fontweight("bold")
        a.tick_params(axis="y", length=0, labelsize=10.5)
        for sp in ("top", "right", "left"):
            a.spines[sp].set_visible(False)
        a.grid(axis="x", color="#e9ebef")
        a.set_axisbelow(True)
        a.set_title(heads[j], loc="left", fontsize=11.5, fontweight="bold", color=INK)
        a.set_xlabel(xl[j], color=INK2, fontsize=9.5)
    c = axes[2]
    c.axvline(76, color=INK, ls=":", lw=1.5)
    c.axvline(80, color="#c0392b", ls="--", lw=1.6)
    c.text(75, n - 0.75, "76 GiB reserved", rotation=90, va="top", ha="right", fontsize=8.8, color=INK)
    c.text(81.5, n - 0.75, "80 GB per H100", rotation=90, va="top", ha="left", fontsize=8.8, color="#c0392b")
    fig.text(0.02, 0.95, "What the memory manager measured, per option we tried", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.02, 0.9, "Qwen3.6-27B, TP4 + SP + DP2, one training step on the same batch of trajectories up to 65,536 tokens; "
             "the last row is the first step in production.", fontsize=10.5, color=INK2)
    save(fig, "f06b_measured_memory.png")


# ---------------------------------------------------------------- Figure 6: memory per GPU, by layout
def fig_memory():
    fig = plt.figure(figsize=(12.5, 5.6))
    ax = fig.add_axes([0.25, 0.17, 0.72, 0.66])
    opts = [  # label, weights, lora+adam, saved inputs, recompute, logits low, logits high
        ("TP2 + SP", 27, 2, 21.5, 4, 16, 33),
        ("TP4, no SP", 13.5, 1, 42.9, 4, 8, 16),
        ("TP4 + SP", 13.5, 1, 10.7, 4, 8, 16),
        ("TP4 + SP + logits /4  (ours)", 13.5, 1, 10.7, 4, 2, 4),
    ]
    parts = [("base weights (bf16)", "#5b6b82"), ("LoRA + Adam", GPU[3][0]), ("saved layer inputs", GPU[0][0]),
             ("one layer's recompute", GPU[2][0]), ("logits + their gradient", GPU[1][0])]
    for i, (name, *v) in enumerate(opts):
        left = 0
        for (pname, col), val in zip(parts[:4], v[:4]):
            ax.barh(i, val, left=left, color=col, height=0.56, edgecolor="white", lw=1.2)
            left += val
        ax.barh(i, v[4], left=left, color=parts[4][1], height=0.56, edgecolor="white", lw=1.2)
        ax.barh(i, v[5] - v[4], left=left + v[4], color="white", height=0.56, edgecolor=parts[4][1], lw=1.2,
                hatch="////")
        lo, hi = left + v[4], left + v[5]
        ax.text(hi + 1.2, i, f"{lo:.0f}–{hi:.0f} GB", va="center", fontsize=10.5, color=INK, fontweight="bold")
    ax.axvline(80, color="#c0392b", lw=1.6, ls="--")
    ax.text(80.6, 3.42, "80 GB per H100", color="#c0392b", fontsize=10, va="center")
    ax.set_yticks(range(len(opts)), [o[0] for o in opts], fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_xlabel("GB per GPU during a 65,536-token training pass (estimate)", color=INK2)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e9ebef")
    ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in parts] + [
        plt.Rectangle((0, 0), 1, 1, fc="white", ec=GPU[1][0], hatch="////")]
    fig.legend(handles, [n for n, _ in parts] + ["logits range (low to high estimate)"], loc="lower center", ncol=6,
               frameon=False, fontsize=9.3, bbox_to_anchor=(0.6, 0.0))
    fig.text(0.02, 0.95, "Memory per GPU for the layouts we considered", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.02, 0.895, "Qwen3.6-27B, LoRA r64, one 65,536-token trajectory per pass. TP above 4 is impossible: the "
             "model has 4 KV heads.", fontsize=10.5, color=INK2)
    save(fig, "f06_memory.png")


# ---------------------------------------------------------------- Figure 7: gradient checks
def fig_gradcheck():
    import json
    runs = json.loads((HERE / "data" / "grad_checks.json").read_text())["runs"]
    draws = ["A0", "A1", "A2", "A3", "A4", "B0", "B1", "B2", "B3", "B4"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw=dict(wspace=0.22))
    fig.subplots_adjust(top=0.78, bottom=0.2, left=0.06, right=0.98)
    style = {("cp2", "vanilla"): dict(marker="o", color=GPU[0][0], mfc=GPU[0][0], label="CP2, GRPO loss"),
             ("cp2", "aux"): dict(marker="o", color=GPU[0][0], mfc="white", label="CP2, GRPO + auxiliary loss"),
             ("dp2", "vanilla"): dict(marker="s", color=GPU[1][0], mfc=GPU[1][0], label="DP2, GRPO loss"),
             ("dp2", "aux"): dict(marker="s", color=GPU[1][0], mfc="white", label="DP2, GRPO + auxiliary loss")}
    off = {("cp2", "vanilla"): -0.18, ("cp2", "aux"): -0.06, ("dp2", "vanilla"): 0.06, ("dp2", "aux"): 0.18}
    for key, st in style.items():
        rs = [r for r in runs if (r["layout"], r["loss"]) == key]
        xs = [draws.index(r["draw"]) + off[key] for r in rs]
        a1.plot(xs, [r["cos"] for r in rs], ls="none", ms=8, mew=1.6, **st)
        a2.plot(xs, [r["ratio"] for r in rs], ls="none", ms=8, mew=1.6, **{k: v for k, v in st.items() if k != "label"})
    for a in (a1, a2):
        a.set_xticks(range(10), draws)
        a.axvspan(1.5, 2.5, color="#fdecea", zorder=0)
        a.axvline(4.5, color=LINE, lw=1)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.grid(axis="y", color="#e9ebef")
        a.set_axisbelow(True)
        a.text(2, a.get_ylim()[1] if False else 0, "", ha="center")
    a1.set_ylim(0, 1.05)
    a1.set_ylabel("cosine to the 1-GPU gradient", color=INK2)
    a1.set_title("Direction", loc="left", fontsize=12, fontweight="bold", color=INK)
    a1.text(2, 0.42, "A2: 0.33\n(0.12 with\nthe aux loss)", ha="center", fontsize=9.3, color="#b03a2e")
    a2.set_yscale("log")
    a2.set_ylim(0.1, 1.6)
    a2.set_yticks([0.1, 0.2, 0.5, 1.0, 1.5], ["0.1", "0.2", "0.5", "1.0", "1.5"])
    a2.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a2.axhline(1, color=MUTE, lw=1)
    a2.set_ylabel("gradient norm ÷ 1-GPU norm", color=INK2)
    a2.set_title("Size", loc="left", fontsize=12, fontweight="bold", color=INK)
    a2.text(2, 0.62, "A2: 0.35 and 0.16", ha="center", fontsize=9.3, color="#b03a2e")
    for a, yy in ((a1, 0.06), (a2, 0.115)):
        a.text(2, yy, "not run\nunder DP2", ha="center", fontsize=8.5, color=INK2, va="bottom")
    for a in (a1, a2):
        a.text(2.0, -0.17, "short trajectories (1,600 tokens)", transform=a.get_xaxis_transform(), ha="center", fontsize=8.8, color=INK2)
        a.text(7.0, -0.17, "long trajectories (10–16k tokens)", transform=a.get_xaxis_transform(), ha="center",
               fontsize=8.8, color=INK2)
    fig.legend(loc="lower center", ncol=4, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.02, 0.95, "Gradient checks: every LoRA gradient against a 1-GPU reference", fontsize=15,
             fontweight="bold", color=INK)
    fig.text(0.02, 0.895, "Ten batches of real GRPO trajectories, same model, adapter and data. On the long draws CP2 and "
             "DP2 sit at the same distance from the reference. On A2 they disagree by about 3×.", fontsize=10.5, color=INK2)
    save(fig, "f07_gradient_checks.png")


# ---------------------------------------------------------------- Figure 8: chunking and recompute measurements (a table)
def fig_tables():
    fig, ax = canvas(13, 7.2, 130, 72)
    ax.text(2, 70.5, "Two ways to fit a 65,536-token pass, measured on the same 160-trajectory batch", fontsize=15,
            fontweight="bold", color=INK, va="top")
    ax.text(2, 66.6, "TP4 + SP + DP2 on one 8×H100 node. A refusal is an allocation the memory manager turned down for "
            "lack of headroom; the step then retries.", fontsize=10.5, color=INK2, va="top")

    def table(y, head, cols, widths, rows, hi=None):
        ax.text(2, y, head, fontsize=12, fontweight="bold", color=INK, va="top")
        y -= 4.2
        x = 2
        for c, w in zip(cols, widths):
            ax.text(x + 1, y, c, fontsize=9.5, color=INK2, fontweight="bold", va="top")
            x += w
        y -= 2.6
        ax.plot([2, 2 + sum(widths)], [y, y], color=INK2, lw=1)
        for i, row in enumerate(rows):
            y -= 4.2
            if hi == i:
                rect(ax, 2, y - 1.1, sum(widths), 4.2, "#eaf2fc", "none", r=0.3, z=0)
            x = 2
            for v, w in zip(row, widths):
                ax.text(x + 1, y + 1.0, v, fontsize=10.2, color=INK, va="center",
                        fontweight="bold" if hi == i and x == 2 else "normal")
                x += w
            ax.plot([2, 2 + sum(widths)], [y - 1.1, y - 1.1], color="#e6e8ec", lw=0.8)
        return y

    w = [30, 20, 18, 19, 41]
    y = table(61, "(a) Logits computed in chunks of rows",
              ["Logits chunk", "Training step", "Refusals", "Largest refused", "Gradient vs no chunking (norm ratio, cosine)"], w,
              [["none", "213 s", "563", "7.52 GiB", "reference"],
               ["/2: 32,768 rows", "214 s", "674", "3.43 GiB", "not measured"],
               ["/4: 16,384 rows (chosen)", "213 s", "88", "0.62 GiB", "1.00058, 0.99994"],
               ["/8: 8,192 rows", "729 s (one run)", "0", "none", "1.00018, 0.99995"]], hi=2)
    w2 = [30, 22, 18, 58]
    table(y - 6, "(b) Recompute several layers per checkpoint (uniform method), no chunking",
          ["Layers per checkpoint", "Peak in use", "Refusals", "What happened"], w2,
          [["1 (what we run)", "32.7 GiB", "563", "the reference above"],
           ["2", "29.7 GiB", "404", "3 GiB lower peak; most refusals remain"],
           ["4", "35.3 GiB", "467", "the recompute burst outgrows the saving"],
           ["8", "50.8 GiB", "909", "2 allocator retries; worst of all"]], hi=0)
    save(fig, "f08_chunk_and_recompute.png")


# ---------------------------------------------------------------- The memory bill (before any parallelism)
def fig_bill():
    """Qwen3.6-27B, one 65,536-token trajectory, everything on one device. Sizes from the model config:
    hidden 5,120, 64 layers, FFN 17,408, vocabulary 248,320, about 27B parameters; LoRA r64 = 318.7M parameters."""
    fig = plt.figure(figsize=(10.2, 6.6))
    ax = fig.add_axes([0.36, 0.15, 0.6, 0.66])
    rows = [  # label, low GB, high GB, kept (True) or avoided (False), note
        ("Base weights, bf16, frozen", 54, 54, True, "27B × 2 B"),
        ("LoRA r64: bf16 weights, fp32 grads,\nfp32 master copy, Adam m and v", 5.7, 5.7, True, "318.7M × 18 B"),
        ("Saved layer inputs (recompute every layer)", 42.9, 42.9, True, "64 × 65,536 × 5,120 × 2 B"),
        ("One layer recomputed during backward", 11, 16, True, "attention or DeltaNet + SwiGLU MLP, bf16"),
        ("Logits for one trajectory + their gradient", 32.5, 65, True, "65,536 × 248,320, bf16 to fp32"),
        ("Avoided: full fine-tuning, with grads\nand Adam for all 27B parameters", 432, 432, False, "27B × 16 B"),
        ("Avoided: keeping every activation\n(no recompute)", 730, 1000, False, "64 layers × 11–16 GB"),
    ]
    rows = rows[::-1]
    for i, (name, lo, hi, kept, note) in enumerate(rows):
        col = GPU[0][0] if kept else "#9aa1ad"
        ax.barh(i, lo, color=col if kept else "white", ec=col, hatch=None if kept else "////", height=0.58, lw=1.4)
        if hi > lo:
            ax.barh(i, hi - lo, left=lo, color="white", ec=col, hatch="....", height=0.58, lw=1.4)
        val = f"{lo:g}–{hi:g} GB" if hi > lo and hi < 1000 else ("0.73–1 TB" if hi >= 1000 else f"{lo:g} GB")
        bg = dict(boxstyle="square,pad=0.15", fc="white", ec="none")
        ax.text(hi * 1.12, i + 0.1, val, va="center", fontsize=10.5, fontweight="bold", color=INK, bbox=bg, zorder=6)
        ax.text(hi * 1.12, i - 0.27, note, va="center", fontsize=8.6, color=INK2, bbox=bg, zorder=6)
    ax.set_xscale("log")
    ax.set_xlim(3, 12000)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=10.2)
    for xv, lab in ((80, "one H100: 80 GB"), (640, "the whole node: 640 GB")):
        ax.axvline(xv, color="#c0392b", lw=1.4, ls="--")
        ax.text(xv * 1.05, len(rows) - 0.35, lab, color="#c0392b", fontsize=9.5, va="bottom")
    ax.set_xticks([10, 100, 1000], ["10 GB", "100 GB", "1 TB"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e9ebef", which="major")
    ax.set_axisbelow(True)
    ax.axhline(1.5, color=LINE, lw=1)
    fig.text(0.02, 0.955, "The memory bill for one 65,536-token trajectory", fontsize=15, fontweight="bold", color=INK)
    fig.text(0.02, 0.925, "Qwen3.6-27B on a single device, before any parallelism (log scale). What we hold adds up\n"
             "to 146–184 GB: two H100s' worth or more, so it must be split.", fontsize=10.5, color=INK2, va="top")
    fig.text(0.02, 0.035, "Activation sizes are estimates of the tensors each layer saves, in bf16: Korthikanti et al.'s 34·s·h "
             "bytes per layer\ngives the low end; counting Qwen3.6's SwiGLU MLP and gated attention gives the high end.",
             fontsize=8.6, color=INK2)
    save(fig, "f00_memory_bill.png")


# ---------------------------------------------------------------- Ring all-reduce on 4 GPUs
def fig_allreduce():
    fig, ax = canvas(13.5, 6.6, 135, 66)
    title(ax, 2, 64.5, "All-reduce on a ring of 4 GPUs: reduce-scatter, then all-gather",
          "Each GPU starts with its own gradient (4 chunks a–d). After 2 × 3 steps every GPU holds the sum, and each sent only 1.5× its data.")
    # the ring
    cx, cy, r = 19, 35, 11
    pos = [(cx - r, cy + r * 0.62), (cx + r, cy + r * 0.62), (cx + r, cy - r * 0.62), (cx - r, cy - r * 0.62)]
    for k, (x, y) in enumerate(pos):
        chip(ax, x - 3.6, y - 1.6, k)
    for k in range(4):
        (x0, y0), (x1, y1) = pos[k], pos[(k + 1) % 4]
        dx, dy = x1 - x0, y1 - y0
        n = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / n, dy / n
        off = 4.6 if abs(dx) > 0 else 2.6
        arrow(ax, (x0 + ux * off, y0 + uy * off), (x1 - ux * off, y1 - uy * off), color=INK, lw=1.8, ms=14)
    label(ax, cx, cy + 1.2, "each GPU sends to", size=9.5, color=INK2)
    label(ax, cx, cy - 1.2, "its right neighbour", size=9.5, color=INK2)
    label(ax, cx, 19.5, "On an H100 node the ring runs over NVLink", size=9.5, color=INK2)
    label(ax, cx, 17.3, "through the NVSwitches: 900 GB/s per GPU", size=9.5, color=INK2)

    # the chunk tables: start, after reduce-scatter, after all-gather
    names = "abcd"
    stages = [("Start", None), ("After reduce-scatter (3 steps)", "rs"), ("After all-gather (3 more steps)", "ag")]
    x0, cw, ch, gap = 44, 4.6, 3.6, 2.6
    for si, (head, kind) in enumerate(stages):
        top = 52 - si * 13.5
        label(ax, x0, top + 3.2, head, size=11, weight="bold", ha="left")
        for g in range(4):
            gx = x0 + g * (4 * cw + gap)
            e, f = GPU[g]
            label(ax, gx + 2 * cw, top + 0.6, f"GPU {g}", size=9, color=e, weight="bold")
            for c in range(4):
                x, y = gx + c * cw, top - ch - 0.6
                if kind is None:
                    rect(ax, x, y, cw - 0.4, ch, f, e, lw=1, r=0.25)
                    label(ax, x + (cw - 0.4) / 2, y + ch / 2, f"{names[c]}{g}", mono=True, size=8.5, color=e)
                elif kind == "rs" and c != (g + 1) % 4:
                    rect(ax, x, y, cw - 0.4, ch, "white", LINE, lw=0.8, r=0.25)
                    label(ax, x + (cw - 0.4) / 2, y + ch / 2, "·", size=9, color=MUTE)
                else:
                    rect(ax, x, y, cw - 0.4, ch, "#2b3445", "#2b3445", lw=1, r=0.25)
                    label(ax, x + (cw - 0.4) / 2, y + ch / 2, f"Σ{names[c]}", size=9, color="white", weight="bold")
        if kind == "rs":
            label(ax, x0, top - ch - 3.6, "Every step, each GPU passes one chunk to the right, and the receiver adds its own. "
                  "After 3 steps GPU k owns one fully summed chunk.", size=9, color=INK2, ha="left")
        if kind == "ag":
            label(ax, x0, top - ch - 3.6, "Three more steps pass the finished sums around the ring, with no arithmetic. "
                  "Everyone now holds Σa…Σd.", size=9, color=INK2, ha="left")
    notes(ax, 44, 0.5, 89, 11, "Why rings: the bandwidth bound", [
        "Each GPU sends 2·(N−1)/N of its data in total: 1.5× for N = 4, under 2× for any N. Patarasuk and Yuan (2009) proved",
        "no all-reduce can send less, so the ring is bandwidth-optimal; its weakness is latency, N−1 steps per phase.",
    ], size=9.5)
    save(fig, "f09_ring_allreduce.png")


# ---------------------------------------------------------------- DistBelief model parallelism vs Megatron TP
def fig_distbelief():
    fig, ax = canvas(13.5, 7.4, 135, 74)
    title(ax, 2, 72.5, "Model parallelism, 2012 and 2019: split the network, pay only for what crosses the cut",
          "Left: redrawn after Dean et al. (2012), Figure 1. Right: one dense layer under Megatron-style tensor parallelism.")
    # --- DistBelief: 5 locally connected layers, 4 machines (2 x 2)
    counts = [4, 6, 8, 6, 8]
    ys = [56, 47.5, 36, 27.5, 19]
    dx, xc = 5.2, 30
    nodes = [[(xc + (i - (n - 1) / 2) * dx, ys[L]) for i in range(n)] for L, n in enumerate(counts)]
    mach = lambda L, x: (0 if L < 2 else 2) + (0 if x < xc else 1)
    boxes = {0: (6, 42.5, 23, 18), 1: (31, 42.5, 23, 18), 2: (6, 13.5, 23, 27), 3: (31, 13.5, 23, 27)}
    for m, (x, y, w, h) in boxes.items():
        rect(ax, x, y, w, h, "#e3eefb", "#3a6fb7", lw=1.2, ls=(0, (2, 2)), r=1.2, z=1)
        lx = x - 1.3 if m % 2 == 0 else x + w + 1.3
        label(ax, lx, y + h / 2, f"Machine {m + 1}", size=9, color="#3a6fb7", rotation=90 if m % 2 == 0 else -90)
    cut = 0
    for L in range(4):
        for (x1, y1) in nodes[L]:
            for (x2, y2) in nodes[L + 1]:
                if abs(x1 - x2) <= dx * 1.01 + 0.01:
                    crosses = mach(L, x1) != mach(L + 1, x2)
                    cut += crosses
                    ax.plot([x1, x2], [y1, y2], color=INK if crosses else "#9aa1ad", lw=2.4 if crosses else 0.9, zorder=2)
    for L, row in enumerate(nodes):
        for (x, y) in row:
            ax.add_patch(plt.Circle((x, y), 1.15, fc="#c9ced6", ec=INK, lw=1.1, zorder=3))
    label(ax, 30, 9.6, "Locally connected layers on CPU machines. Only nodes with an edge across a", size=9, color=INK2)
    label(ax, 30, 7.4, "machine boundary (thick) send their state, once per neighbouring machine.", size=9, color=INK2)
    label(ax, 30, 4.4, "Communication scales with the cut: sparse nets scaled to 144 partitions,", size=9, color=INK2)
    label(ax, 30, 2.2, "a fully connected speech model stopped speeding up past 8 machines.", size=9, color=INK2)

    # --- Megatron TP: one dense layer, outputs split over 4 GPUs
    ins = [(76 + i * 6.2, 58) for i in range(8)]
    outs = [(76 + i * 6.2, 38) for i in range(8)]
    for g in range(4):
        e, f = GPU[g]
        rect(ax, outs[2 * g][0] - 2.6, 34.4, 11.4, 7.2, f, e, lw=1.2, r=1.0, z=1)
        label(ax, outs[2 * g][0] + 3.1, 32.4, f"GPU {g}", size=9, color=e, weight="bold")
    for (x1, y1) in ins:
        for g in range(4):
            for (x2, y2) in outs[2 * g:2 * g + 2]:
                ax.plot([x1, x2], [y1, y2], color=GPU[g][0], lw=0.7, alpha=0.55, zorder=2)
    for (x, y) in ins:
        ax.add_patch(plt.Circle((x, y), 1.15, fc=REPL_F, ec=REPL_E, lw=1.1, zorder=3))
    for g in range(4):
        for (x, y) in outs[2 * g:2 * g + 2]:
            ax.add_patch(plt.Circle((x, y), 1.15, fc=GPU[g][1], ec=GPU[g][0], lw=1.3, zorder=3))
    rect(ax, 72.5, 55.2, 50.6, 5.6, "none", REPL_E, lw=1.0, ls=(0, (2, 2)), r=1.0, z=1)
    label(ax, 97.8, 63.2, "input X: replicated on every GPU", size=9.5, color=INK2)
    label(ax, 97.8, 28.2, "Every output needs every input, so the cut is everything:", size=9, color=INK2)
    label(ax, 97.8, 26.0, "make the communication one collective per block instead.", size=9, color=INK2)
    notes(ax, 70, 1, 57, 20, "Same idea, different economics", [
        "**DistBelief (2012): partition neurons, ship the cut edges",
        "Point-to-point messages over a datacenter network; wins when the net is sparse.",
        "**Megatron-LM (2019): partition every weight matrix",
        "Column- then row-split GEMMs: one all-reduce forward, one backward, over NVLink.",
    ], size=9.3)
    save(fig, "f10_distbelief_megatron.png")

if __name__ == "__main__":
    fig_measured()
    fig_bill()
    fig_allreduce()
    fig_distbelief()
    fig_tp()
    fig_sp()
    fig_dp()
    fig_cp()
    fig_layout()
    fig_memory()
    fig_gradcheck()
    fig_tables()
