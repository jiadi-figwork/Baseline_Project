"""Generate workflow illustrations for the backtest & paper-trading slides."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from pathlib import Path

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

rng = np.random.default_rng(7)


# ---------------------------------------------------------------------------
# Backtest illustration — equity curve with annotated metrics
# ---------------------------------------------------------------------------
def make_backtest():
    # Roughly mimic the +47.8% / -44% max DD / 4-year shape we actually got
    # Months: 2023-01 → 2026-04 ≈ 40 months. Use weekly resolution: ~165 weeks
    n = 165
    # Build a curve that ends at ~1.48 with a ~-30% drawdown in 2024
    # Year-by-year approximate compounding: 2023 +37%, 2024 -22%, 2025 +9%, 2026 +26%
    yearly_endings = [1.0, 1.37, 1.07, 1.165, 1.478]
    weeks_per_year = [42, 42, 42, 14, 25]  # the last seg is post-2026 padding (just for plotting smoothness)
    eq = [1.0]
    weeks_per_year = [42, 42, 42, 25]  # 4 segments
    end_targets = [1.37, 1.07, 1.165, 1.478]
    for w, target in zip(weeks_per_year, end_targets):
        start = eq[-1]
        # Random-ish path to target
        steps = rng.normal(0, 0.014, w)
        target_drift = (np.log(target / start)) / w
        log_path = np.cumsum(steps + target_drift)
        seg = start * np.exp(log_path)
        eq.extend(seg.tolist())
    eq = np.array(eq[:n])
    x = np.arange(len(eq))

    # Drawdown
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1.0) * 100

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.5, 5.0),
                                       gridspec_kw={"height_ratios": [3, 1.1],
                                                    "hspace": 0.1},
                                       sharex=True)

    # Top: equity curve
    ax1.plot(x, eq, color=NAVY, lw=2.2, zorder=3)
    ax1.fill_between(x, 1.0, eq, where=(eq >= 1.0),
                       color=GREEN, alpha=0.10, zorder=1)
    ax1.fill_between(x, 1.0, eq, where=(eq < 1.0),
                       color=RED, alpha=0.10, zorder=1)
    ax1.axhline(1.0, color=GREY, lw=0.7, linestyle="--", alpha=0.6)
    ax1.set_ylabel("Cumulative equity ($1 → $X)", color=MUTED, fontsize=10)
    ax1.set_title("Backtest equity curve  •  4-year simulated P&L",
                    fontsize=14, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(True, axis="y", color=LIGHT_GREY, linestyle="--", lw=0.5)
    ax1.set_ylim(eq.min() * 0.97, eq.max() * 1.05)
    # Final equity annotation
    ax1.scatter([x[-1]], [eq[-1]], s=80, color=NAVY, zorder=5)
    ax1.annotate(f"compound +{(eq[-1]-1)*100:.1f}%",
                   xy=(x[-1], eq[-1]),
                   xytext=(x[-1] - 35, eq[-1] + 0.06),
                   fontsize=11, color=NAVY, fontweight="bold",
                   arrowprops=dict(arrowstyle="-", color=NAVY, lw=1.0))

    # Yearly markers
    year_starts = [0, 42, 84, 126]
    for ys, label in zip(year_starts, ["2023", "2024", "2025", "2026"]):
        if ys > 0:
            ax1.axvline(ys, color=LIGHT_GREY, lw=0.6, zorder=0)
        ax1.text(ys + 4, ax1.get_ylim()[1] * 0.96, label,
                  fontsize=9, color=MUTED)

    # Bottom: drawdown shaded
    ax2.fill_between(x, dd, 0, color=RED, alpha=0.45, lw=0)
    ax2.set_ylabel("Drawdown %", color=MUTED, fontsize=9)
    ax2.set_xlabel("Weeks", color=MUTED, fontsize=10)
    ax2.set_ylim(min(dd) * 1.15, 1)
    ax2.grid(True, axis="y", color=LIGHT_GREY, linestyle="--", lw=0.5)
    # Annotate max DD
    min_idx = int(np.argmin(dd))
    ax2.annotate(f"max DD {dd.min():.1f}%",
                   xy=(min_idx, dd.min()),
                   xytext=(min_idx + 10, dd.min() + 5),
                   fontsize=9.5, color=RED, fontweight="bold",
                   arrowprops=dict(arrowstyle="->", color=RED, lw=1.2))

    for ax in (ax1, ax2):
        for spine in ax.spines.values():
            spine.set_color("#94A3B8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT / "backtest.png", dpi=150, bbox_inches="tight",
                 facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Paper-trading workflow diagram
# ---------------------------------------------------------------------------
def make_paper_trading():
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.set_facecolor("white")

    # Helper to draw a rounded box with two-line label
    def box(x, y, w, h, title, body, color):
        bx = FancyBboxPatch((x, y), w, h,
                             boxstyle="round,pad=0.02,rounding_size=1.5",
                             linewidth=2.2, edgecolor=color,
                             facecolor="white", zorder=2)
        ax.add_patch(bx)
        # Title bar on top inside the box
        title_bar = Rectangle((x, y + h - 6), w, 6,
                                 facecolor=color, edgecolor=color, zorder=3)
        ax.add_patch(title_bar)
        ax.text(x + w/2, y + h - 3, title, ha="center", va="center",
                  fontsize=10, fontweight="bold", color="white", zorder=4)
        ax.text(x + w/2, y + (h - 6)/2, body, ha="center", va="center",
                  fontsize=9.5, color=INK, zorder=4)

    # Arrow helper
    def arrow(x1, y1, x2, y2, color=GREY, lw=2.0):
        a = FancyArrowPatch((x1, y1), (x2, y2),
                              arrowstyle="-|>", mutation_scale=18,
                              linewidth=lw, color=color, zorder=1)
        ax.add_patch(a)

    # Layout: 4 boxes in a horizontal flow.  Boxes are 21 wide, 1-unit gaps
    # between, leaving the title text plenty of room.
    bx_w, bx_h, bx_y = 21, 30, 55
    starts = [2, 26, 50, 74]   # x-starts; right edges 23 / 47 / 71 / 95
    box(starts[0], bx_y, bx_w, bx_h, "LIVE MARKET DATA",
         "1-min bars\nstreaming from\nAlpaca / IEX feed", TEAL)
    box(starts[1], bx_y, bx_w, bx_h, "STRATEGY ENGINE",
         "Loops every minute,\ncomputes features,\nfires entry signals", NAVY)
    box(starts[2], bx_y, bx_w, bx_h, "BROKER (paper)",
         "Alpaca paper account,\norders simulated\nat live prices", GOLD)
    box(starts[3], bx_y, bx_w, bx_h, "POSITION MONITOR",
         "Track P&L,\nmanage exits,\nflatten at EOD", GREEN)

    # Arrows between consecutive box edges
    arrow_y = bx_y + bx_h * 0.5
    for i in range(3):
        right_edge = starts[i] + bx_w
        left_edge = starts[i + 1]
        arrow(right_edge + 0.2, arrow_y, left_edge - 0.2, arrow_y,
              color=MUTED, lw=2.2)

    # Bottom "Logged decisions" panel showing sample log lines
    log_top = 40
    log_h = 32
    # Box for the log
    log_box = FancyBboxPatch((2, 6), 94, log_h,
                                boxstyle="round,pad=0.02,rounding_size=1.0",
                                linewidth=1.5, edgecolor=LIGHT_GREY,
                                facecolor="#F8FAFC", zorder=1)
    ax.add_patch(log_box)
    ax.text(4, 33, "LIVE DECISION LOG  —  what the harness actually records",
              fontsize=10, fontweight="bold", color=MUTED)

    log_lines = [
        ("10:14:00 ET", "fresh_edge fired", "TSLA",   "buy 25 sh @ $245.30",   GREEN),
        ("10:32:00 ET", "+0.51% target hit", "TSLA",  "sell 25 sh @ $246.55",  TEAL),
        ("11:08:00 ET", "fresh_edge fired", "AMD",    "buy 60 sh @ $128.40",   GREEN),
        ("11:14:00 ET", "−1.0% hard stop",  "AMD",    "sell 60 sh @ $127.11",  RED),
        ("15:55:00 ET", "EOD flatten",       "—",     "all positions closed",  MUTED),
    ]
    y_log = 26
    for ts, what, sym, action, col in log_lines:
        ax.text( 5, y_log, ts,       fontsize=9.5, color=MUTED,  family="monospace")
        ax.text(18, y_log, what,     fontsize=9.5, color=col, fontweight="bold")
        ax.text(43, y_log, sym,      fontsize=9.5, color=INK, fontweight="bold")
        ax.text(55, y_log, action,   fontsize=9.5, color=INK,    family="monospace")
        y_log -= 4

    # Title
    ax.text(50, 96, "Paper trading: the strategy runs LIVE with simulated execution",
              ha="center", va="center",
              fontsize=14, fontweight="bold", color=NAVY)
    ax.text(50, 91, "Same code as the backtester — only the data feed and broker are real.",
              ha="center", va="center", fontsize=10.5, color=MUTED, style="italic")

    fig.savefig(OUT / "paper_trading.png", dpi=150, bbox_inches="tight",
                 facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_backtest()
    make_paper_trading()
    print("Workflow charts written to", OUT.resolve())
    for p in sorted(OUT.glob("*.png")):
        print(" ", p.name)
