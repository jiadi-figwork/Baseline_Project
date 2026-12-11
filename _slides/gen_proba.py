"""Generate the probability-based-strategy illustration.

Two-panel figure:
  TOP    — one concrete example: lookback window, trigger, forward window,
            target & stop lines, sample trajectory.
  BOTTOM — aggregate outcome bar across many historical occurrences, ending
            with the empirical 'tradable probability'.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

OUT = Path(__file__).parent

NAVY = "#1E2761"
TEAL = "#1C7293"
GOLD = "#F5B700"
GREEN = "#10B981"
RED = "#EF4444"
GREY = "#94A3B8"
LIGHT_GREY = "#E2E8F0"
INK = "#1E293B"
MUTED = "#64748B"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#475569",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
})

rng = np.random.default_rng(11)


def make_proba_strategy():
    # ----- Pattern parameters (illustrative) -----
    N = 5            # lookback bars
    X = 0.0075       # 0.75% trigger
    M = 60           # forward bars (compressed from 120 for display)
    Y = 0.005        # +0.5% target
    Z = 0.010        # -1.0% stop

    # ----- Build a sample intraday price path -----
    total = 120
    trigger_t = 40    # where the trigger fires
    # Pre-trigger: flat-ish drift with a quick pop in the last N bars
    pre = np.concatenate([
        100 + np.cumsum(rng.normal(0, 0.04, trigger_t - N)),
    ])
    # Quick pop in last N bars — rise X% from where pre left off
    base = pre[-1]
    pop = np.linspace(base, base * (1 + X * 1.05), N + 1)[1:]  # rise to target
    # Forward path: hits the target around bar 35
    fwd_n = total - trigger_t
    # Build a winning trajectory: drifts up, dips slightly, hits target by t+35
    target_px = pop[-1] * (1 + Y)
    stop_px = pop[-1] * (1 - Z)
    fwd_x = np.arange(fwd_n)
    drift = np.linspace(0, Y * 1.25, fwd_n)
    bumps = (
        0.4 * np.sin(2 * np.pi * fwd_x / 18) * Y +
        0.2 * np.sin(2 * np.pi * fwd_x / 7) * Y
    )
    noise = rng.normal(0, 0.0008, fwd_n)
    fwd = pop[-1] * (1 + drift + bumps + np.cumsum(noise))
    # Find where it first hits target_px
    target_hit_idx = None
    for i, p in enumerate(fwd):
        if p >= target_px:
            target_hit_idx = i; break
    if target_hit_idx is None:
        target_hit_idx = int(fwd_n * 0.6)
        fwd[target_hit_idx:] = target_px + np.linspace(0, 0.04, fwd_n - target_hit_idx)

    price = np.concatenate([pre, pop, fwd])
    x = np.arange(len(price))

    # ----- Set up figure -----
    fig = plt.figure(figsize=(9.5, 5.2))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.1], hspace=0.55)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ===== TOP PANEL — one concrete example =====
    # Highlight the lookback window
    lb_start = trigger_t - N
    lb_end = trigger_t
    ax1.add_patch(Rectangle((lb_start, ax1.get_ylim()[0] if False else price.min() - 0.5),
                              N, 30,  # height larger than ylim — gets clipped later
                              facecolor=TEAL, alpha=0.10, zorder=1))
    # Highlight the forward window
    fw_start = trigger_t
    fw_end = trigger_t + M
    ax1.add_patch(Rectangle((fw_start, price.min() - 0.5), M, 30,
                              facecolor=GOLD, alpha=0.08, zorder=1))

    # Plot price
    ax1.plot(x, price, color=NAVY, lw=1.8, zorder=4)

    # Target & stop horizontal lines (extend across the forward window)
    target_y = pop[-1] * (1 + Y)
    stop_y = pop[-1] * (1 - Z)
    ax1.hlines(target_y, fw_start, fw_end, color=GREEN, lw=1.8,
                linestyles="--", zorder=3)
    ax1.hlines(stop_y, fw_start, fw_end, color=RED, lw=1.8,
                linestyles="--", zorder=3)

    # Mark the trigger bar
    ax1.scatter([trigger_t], [pop[-1]], s=180, color=GOLD,
                 marker="^", zorder=6, edgecolors=NAVY, linewidths=1.8)
    # Mark the target hit
    hit_abs_x = trigger_t + target_hit_idx + 1
    ax1.scatter([hit_abs_x], [price[hit_abs_x]], s=130,
                 color=GREEN, marker="o", zorder=6, edgecolors="white",
                 linewidths=1.8)

    # Annotations
    # Lookback label
    ax1.annotate(f"LOOKBACK\nN = {N} min",
                  xy=(lb_start + N/2, price[lb_start - 1] - 0.3),
                  xytext=(lb_start + N/2 - 4, price[lb_start - 1] - 1.3),
                  fontsize=9.5, color=TEAL, fontweight="bold",
                  ha="center",
                  arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8))
    # Trigger label
    ax1.annotate(f"Trigger fires:\n+{X*100:.2f}% in {N} min",
                  xy=(trigger_t, pop[-1] + 0.03),
                  xytext=(trigger_t - 12, pop[-1] + 0.8),
                  fontsize=10, color=GOLD, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=GOLD, lw=1.4))
    # Forward window label
    ax1.text(trigger_t + M/2, price.max() + 0.25,
              f"FORWARD WINDOW\nM = {M} min",
              fontsize=9.5, color="#a87d00", fontweight="bold",
              ha="center")
    # Target line label
    ax1.text(fw_end + 0.5, target_y, f" +{Y*100:.1f}%  target",
              fontsize=10, color=GREEN, fontweight="bold", va="center")
    # Stop line label
    ax1.text(fw_end + 0.5, stop_y, f" −{Z*100:.1f}%  stop",
              fontsize=10, color=RED, fontweight="bold", va="center")
    # Target hit label — placed RIGHT of the hit so it doesn't overlap the trigger label
    ax1.annotate("Target hit → WIN",
                  xy=(hit_abs_x, price[hit_abs_x] + 0.05),
                  xytext=(hit_abs_x + 6, price[hit_abs_x] - 0.7),
                  fontsize=10, color=GREEN, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4))

    ax1.set_xlim(0, total + 10)
    ax1.set_ylim(price.min() - 0.5, price.max() + 1.0)
    ax1.set_ylabel("Price", color=MUTED, fontsize=10)
    ax1.set_xlabel("Time (minutes)", color=MUTED, fontsize=10)
    ax1.set_title("One historical occurrence of the pattern",
                    fontsize=12.5, fontweight="bold", color=NAVY, pad=8,
                    loc="left")
    ax1.grid(True, color=LIGHT_GREY, linestyle="--", lw=0.5, zorder=0)

    # ===== BOTTOM PANEL — aggregate outcome counts =====
    # Realistic numbers: 12,449 historical patterns matching (N,X,M,Y,Z)
    total_n = 12449
    win_n = 8159   # ~65.5%
    loss_n = 3540  # ~28.4%
    timeout_n = total_n - win_n - loss_n  # ~6.0%
    win_pct = win_n / total_n * 100
    loss_pct = loss_n / total_n * 100
    timeout_pct = timeout_n / total_n * 100

    categories = [
        ("Target hit (WIN)", win_pct, GREEN, f"{win_n:,} bars"),
        ("Stop hit (LOSS)",  loss_pct, RED,   f"{loss_n:,} bars"),
        ("Timed out",        timeout_pct, GREY, f"{timeout_n:,} bars"),
    ]
    # Bars take 0–60% horizontal space; labels + summary fit cleanly to the right
    ax2.set_xlim(0, 160)
    ax2.set_ylim(-0.6, 2.6)
    max_bar = 60  # cap the bar widths so labels & summary fit cleanly
    for i, (label, pct, color, count) in enumerate(categories):
        y = 2 - i  # top-down
        bar_w = pct * max_bar / 100.0  # scale 0-100% to 0-max_bar
        ax2.barh(y, bar_w, height=0.55, color=color, alpha=0.85,
                  edgecolor=color, linewidth=0)
        ax2.text(-0.5, y, label, ha="right", va="center",
                  fontsize=10, color=INK, fontweight="bold")
        ax2.text(bar_w + 0.8, y, f"{pct:.1f}%",
                  ha="left", va="center",
                  fontsize=10.5, color=color, fontweight="bold")
        ax2.text(bar_w + 14.0, y, count,
                  ha="left", va="center", fontsize=9, color=MUTED)

    ax2.set_yticks([])
    ax2.set_xticks([])
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.set_title(f"Across {total_n:,} historical patterns matching "
                    f"(N={N}, X={X*100:.2f}%, M={M}, Y={Y*100:.1f}%, Z={Z*100:.1f}%)",
                    fontsize=12.0, fontweight="bold", color=NAVY,
                    pad=10, loc="left")
    # Summary box on the right (clear of the bars)
    ax2.text(124, 1.95, "TRADABLE",
              fontsize=10, color=MUTED, fontweight="bold", ha="left")
    ax2.text(124, 1.45, "PROBABILITY",
              fontsize=10, color=MUTED, fontweight="bold", ha="left")
    ax2.text(124, 0.45, f"{win_pct:.1f}%",
              fontsize=28, color=GREEN, fontweight="bold", ha="left")

    fig.savefig(OUT / "probability_strategy.png", dpi=150,
                 bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_proba_strategy()
    print("Wrote", OUT / "probability_strategy.png")
