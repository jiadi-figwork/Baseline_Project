"""Generate illustrative charts for the strategies-overview deck."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).parent

# Shared style — finance navy / teal palette
NAVY = "#1E2761"
TEAL = "#1C7293"
GOLD = "#F5B700"
GREEN = "#10B981"
RED = "#EF4444"
GREY = "#94A3B8"
LIGHT_GREY = "#E2E8F0"
BG = "#FFFFFF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#475569",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "axes.grid": True,
    "grid.color": LIGHT_GREY,
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
})

rng = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# 1. MA Crossover
# ---------------------------------------------------------------------------
def make_ma_crossover():
    n = 120
    # Build a trending price series with some pullback
    drift = np.concatenate([
        np.linspace(0, -2, 25),
        np.linspace(-2, 6, 60),
        np.linspace(6, 4, 35),
    ])
    noise = rng.normal(0, 0.4, n)
    price = 100 + drift + np.cumsum(noise * 0.3)
    x = np.arange(n)

    # EMAs
    def ema(arr, span):
        alpha = 2 / (span + 1)
        out = np.empty_like(arr)
        out[0] = arr[0]
        for i in range(1, len(arr)):
            out[i] = alpha * arr[i] + (1 - alpha) * out[i-1]
        return out

    ema_short = ema(price, 5)
    ema_long = ema(price, 20)

    # Find first cross-up where ema_short crosses above ema_long
    above = ema_short > ema_long
    cross_up = None
    cross_dn = None
    for i in range(20, n):
        if above[i] and not above[i-1]:
            cross_up = i; break
    if cross_up is not None:
        for i in range(cross_up + 5, n):
            if not above[i] and above[i-1]:
                cross_dn = i; break

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, price, color="#1E293B", lw=1.2, label="Price", alpha=0.85)
    ax.plot(x, ema_short, color=TEAL, lw=2.2, label="EMA 5  (short)")
    ax.plot(x, ema_long, color=NAVY, lw=2.2, label="EMA 20 (long)")

    if cross_up is not None:
        ax.scatter([cross_up], [price[cross_up]], s=170, color=GREEN,
                   marker="^", zorder=5, edgecolors="white", linewidths=1.5)
        ax.annotate("BUY: short MA\ncrosses above long",
                    xy=(cross_up, price[cross_up]),
                    xytext=(cross_up - 30, price[cross_up] + 4),
                    fontsize=10, color=GREEN, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4))
    if cross_dn is not None:
        ax.scatter([cross_dn], [price[cross_dn]], s=170, color=RED,
                   marker="v", zorder=5, edgecolors="white", linewidths=1.5)
        ax.annotate("SELL: short MA\ncrosses below long",
                    xy=(cross_dn, price[cross_dn]),
                    xytext=(cross_dn + 5, price[cross_dn] + 3.5),
                    fontsize=10, color=RED, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))

    ax.set_xlabel("Time (bars)")
    ax.set_ylabel("Price")
    ax.set_title("Moving-Average Crossover", fontsize=15, fontweight="bold",
                  color=NAVY, pad=12)
    ax.legend(loc="lower right", framealpha=0.95, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "ma_crossover.png", dpi=150, bbox_inches="tight",
                 facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Opening Range Breakout (ORB)
# ---------------------------------------------------------------------------
def make_orb():
    # Intraday minute bars: 9:30 to 16:00 → 390 bars
    n = 390
    x = np.arange(n)
    # First 30 min: range-bound consolidation between 99.5 and 100.5
    open_range = rng.normal(0, 0.18, 30)
    open_range = np.clip(open_range, -0.45, 0.45)
    open_prices = 100 + open_range

    # After bar 30: a clean breakout uptrend
    drift = np.concatenate([
        np.linspace(0.1, 1.5, 80),   # breakout move
        np.linspace(1.5, 2.2, 100),  # continuation
        np.linspace(2.2, 1.6, 80),   # pullback
        np.linspace(1.6, 2.4, 100),  # final push
    ])
    noise = rng.normal(0, 0.18, 360)
    after = open_prices[-1] + drift + np.cumsum(noise * 0.15) * 0.4
    price = np.concatenate([open_prices, after])

    or_high = price[:30].max()
    or_low = price[:30].min()

    # Find breakout above OR high
    breakout_idx = None
    for i in range(30, n):
        if price[i] > or_high:
            breakout_idx = i; break

    fig, ax = plt.subplots(figsize=(8, 4.5))
    # Highlight the opening-range zone
    ax.add_patch(Rectangle((0, or_low), 30, or_high - or_low,
                            facecolor=GOLD, alpha=0.18, zorder=1,
                            edgecolor=GOLD, linewidth=1.5, linestyle="--"))
    ax.axhline(or_high, color=GOLD, lw=1.5, linestyle="--", alpha=0.7,
                xmin=0.0, xmax=1.0)
    ax.axhline(or_low, color=GOLD, lw=1.5, linestyle="--", alpha=0.7)
    ax.text(15, or_high + 0.15, "Opening Range (first 30 min)",
             fontsize=10, color=GOLD, fontweight="bold", ha="center")

    ax.plot(x, price, color=NAVY, lw=1.5)

    if breakout_idx is not None:
        ax.scatter([breakout_idx], [price[breakout_idx]], s=170,
                    color=GREEN, marker="^", zorder=5,
                    edgecolors="white", linewidths=1.5)
        ax.annotate("BUY: price breaks\nabove OR high",
                     xy=(breakout_idx, price[breakout_idx]),
                     xytext=(breakout_idx + 15, price[breakout_idx] - 0.6),
                     fontsize=10, color=GREEN, fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4))

    ax.set_xlabel("Minutes from open (9:30 → 16:00)")
    ax.set_ylabel("Price")
    ax.set_title("Opening Range Breakout (ORB)", fontsize=15,
                  fontweight="bold", color=NAVY, pad=12)
    fig.tight_layout()
    fig.savefig(OUT / "orb.png", dpi=150, bbox_inches="tight",
                 facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. VWAP
# ---------------------------------------------------------------------------
def make_vwap():
    # Intraday with oscillation around a rising VWAP
    n = 390
    x = np.arange(n)
    drift = np.linspace(0, 1.6, n)
    # Add a few large excursions both sides of VWAP
    excursions = (
        2.0 * np.sin(2 * np.pi * x / 130) +
        0.6 * np.sin(2 * np.pi * x / 40)
    )
    noise = rng.normal(0, 0.15, n)
    price = 100 + drift + excursions * 0.6 + np.cumsum(noise * 0.05)
    volume = rng.uniform(800, 1500, n) + 400 * np.abs(np.sin(x / 30))

    # Cumulative VWAP
    cum_pv = np.cumsum(price * volume)
    cum_v = np.cumsum(volume)
    vwap = cum_pv / cum_v

    # Pick a far-from-VWAP point as the "reversion" entry
    dist = (price - vwap)
    sell_idx = int(np.argmax(dist[40:200])) + 40  # high above VWAP
    buy_idx  = int(np.argmin(dist[200:350])) + 200  # low below VWAP

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, price, color="#1E293B", lw=1.5, label="Price", alpha=0.9)
    ax.plot(x, vwap, color=TEAL, lw=2.5, label="VWAP")

    # Shade the deviation band (price - vwap)
    ax.fill_between(x, vwap, price, where=(price > vwap),
                     color=RED, alpha=0.10, label="Above VWAP")
    ax.fill_between(x, vwap, price, where=(price < vwap),
                     color=GREEN, alpha=0.10, label="Below VWAP")

    # Annotate the "fade the move" entries — keep annotations below the title area
    ax.scatter([sell_idx], [price[sell_idx]], s=170, color=RED,
                marker="v", zorder=5, edgecolors="white", linewidths=1.5)
    ax.annotate("SELL: far above VWAP\n→ expect reversion",
                 xy=(sell_idx, price[sell_idx]),
                 xytext=(sell_idx + 20, price[sell_idx] + 0.05),
                 fontsize=10, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=1.4))

    ax.scatter([buy_idx], [price[buy_idx]], s=170, color=GREEN,
                marker="^", zorder=5, edgecolors="white", linewidths=1.5)
    ax.annotate("BUY: far below VWAP\n→ expect reversion",
                 xy=(buy_idx, price[buy_idx]),
                 xytext=(buy_idx - 130, price[buy_idx] - 0.05),
                 fontsize=10, color=GREEN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.4))

    ax.set_xlabel("Minutes from open")
    ax.set_ylabel("Price")
    ax.set_title("VWAP Reversion", fontsize=15, fontweight="bold",
                  color=NAVY, pad=12)
    # Give the chart a bit of top headroom so annotations don't crash the title
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin - 0.3, ymax + 0.4)
    ax.legend(loc="lower right", framealpha=0.95, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "vwap.png", dpi=150, bbox_inches="tight",
                 facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    make_ma_crossover()
    make_orb()
    make_vwap()
    print("Charts written to", OUT.resolve())
    for p in sorted(OUT.glob("*.png")):
        print(" ", p.name)
