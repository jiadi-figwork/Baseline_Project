"""Build a 5-slide deck explaining MA crossover, ORB, and VWAP strategies."""
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

HERE = Path(__file__).resolve().parent

# Palette — navy / teal / gold
NAVY    = RGBColor(0x1E, 0x27, 0x61)
TEAL    = RGBColor(0x1C, 0x72, 0x93)
GOLD    = RGBColor(0xF5, 0xB7, 0x00)
DARK    = RGBColor(0x0F, 0x17, 0x2A)
INK     = RGBColor(0x1E, 0x29, 0x3B)
MUTED   = RGBColor(0x64, 0x74, 0x8B)
LIGHT   = RGBColor(0xF1, 0xF5, 0xF9)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
GREEN   = RGBColor(0x10, 0xB9, 0x81)
RED     = RGBColor(0xEF, 0x44, 0x44)


def set_fill(shape, color: RGBColor) -> None:
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()


def add_text(slide, x, y, w, h, text, *,
              size=14, bold=False, color=INK, align=PP_ALIGN.LEFT,
              font_name="Calibri", anchor=MSO_ANCHOR.TOP) -> None:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    if isinstance(text, str):
        lines = text.split("\n")
    else:
        lines = text
    for i, line in enumerate(lines):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = line
        r.font.name = font_name
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color


def add_filled_rect(slide, x, y, w, h, color=NAVY) -> None:
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                     Inches(x), Inches(y), Inches(w), Inches(h))
    set_fill(shape, color)


def add_image(slide, path, x, y, w=None, h=None) -> None:
    if w is None and h is None:
        slide.shapes.add_picture(str(path), Inches(x), Inches(y))
    elif w is None:
        slide.shapes.add_picture(str(path), Inches(x), Inches(y), height=Inches(h))
    elif h is None:
        slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))
    else:
        slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                   width=Inches(w), height=Inches(h))


# ---------------------------------------------------------------------------
# Build deck
# ---------------------------------------------------------------------------
prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
SW = 13.333
SH = 7.5

blank = prs.slide_layouts[6]  # blank


# ---- Slide 1: Title ----------------------------------------------------------
s = prs.slides.add_slide(blank)
add_filled_rect(s, 0, 0, SW, SH, DARK)
# Accent vertical bar
add_filled_rect(s, 0, 0, 0.25, SH, GOLD)
# Title
add_text(s, 1.0, 2.2, 11.5, 1.1,
          "Three Foundational",
          size=54, bold=True, color=WHITE, font_name="Calibri")
add_text(s, 1.0, 3.2, 11.5, 1.1,
          "Intraday Trading Strategies",
          size=54, bold=True, color=GOLD, font_name="Calibri")
# Subtitle
add_text(s, 1.0, 4.6, 11.5, 0.6,
          "Moving-Average Crossover  •  Opening Range Breakout  •  VWAP Reversion",
          size=20, color=LIGHT, font_name="Calibri")
# Footer
add_text(s, 1.0, 6.6, 11.5, 0.4,
          "Strategy primer", size=12, color=MUTED, font_name="Calibri")


# ---- Helper: build a strategy content slide --------------------------------
def add_strategy_slide(*, num: str, name: str, thesis: str,
                        chart_path: Path,
                        rule_lines: list[str],
                        works_lines: list[str],
                        fails_lines: list[str]) -> None:
    s = prs.slides.add_slide(blank)
    # Background
    add_filled_rect(s, 0, 0, SW, SH, WHITE)
    # Left dark band (15% width)
    add_filled_rect(s, 0, 0, 0.15, SH, NAVY)
    # Top thin gold accent
    add_filled_rect(s, 0.15, 0, SW - 0.15, 0.08, GOLD)

    # Slide number
    add_text(s, 0.45, 0.45, 1.0, 0.5, num,
              size=14, bold=True, color=GOLD, font_name="Calibri")
    # Title row
    add_text(s, 0.7, 0.35, 11.0, 0.75, name,
              size=32, bold=True, color=NAVY, font_name="Calibri")
    add_text(s, 0.7, 1.05, 11.0, 0.5, thesis,
              size=15, color=MUTED, font_name="Calibri")

    # Chart on right (about 55% width)
    chart_w = 7.5
    chart_x = SW - chart_w - 0.5
    chart_y = 1.8
    add_image(s, chart_path, chart_x, chart_y, w=chart_w)

    # Text content on left (about 45% width)
    text_x = 0.7
    text_y = 1.95
    text_w = 5.0

    # Rule block
    add_text(s, text_x, text_y, text_w, 0.4, "▸ The rule",
              size=15, bold=True, color=TEAL, font_name="Calibri")
    add_text(s, text_x, text_y + 0.45, text_w, 1.6, rule_lines,
              size=13, color=INK, font_name="Calibri")

    # Works / fails — two stacked mini-blocks
    y_works = text_y + 2.3
    add_text(s, text_x, y_works, text_w, 0.4,
              "▸ Works well when…", size=15, bold=True, color=GREEN,
              font_name="Calibri")
    add_text(s, text_x, y_works + 0.45, text_w, 1.4, works_lines,
              size=13, color=INK, font_name="Calibri")

    y_fails = y_works + 1.95
    add_text(s, text_x, y_fails, text_w, 0.4,
              "▸ Fails when…", size=15, bold=True, color=RED,
              font_name="Calibri")
    add_text(s, text_x, y_fails + 0.45, text_w, 1.4, fails_lines,
              size=13, color=INK, font_name="Calibri")


# ---- Slide 2: MA Crossover --------------------------------------------------
add_strategy_slide(
    num="01",
    name="Moving-Average Crossover",
    thesis="Trade in the direction of the trend. Wait for confirmation by two moving averages crossing.",
    chart_path=HERE / "ma_crossover.png",
    rule_lines=[
        "• Compute a short EMA (e.g. 5) and a long EMA (e.g. 20).",
        "• BUY when short EMA crosses above long EMA.",
        "• SELL / exit when short EMA crosses below long EMA.",
        "",
        "Variants: simple vs. exponential MA, slow/fast windows,",
        "added stop-loss or take-profit exits.",
    ],
    works_lines=[
        "• Persistent trending markets — clean direction sustained for many bars.",
        "• Liquid, broadly-followed instruments (SPY, big-cap tech).",
    ],
    fails_lines=[
        "• Choppy or range-bound markets — repeated false crosses generate whipsaw losses.",
        "• Indicators lag price; gains arrive late, losses arrive early.",
    ],
)


# ---- Slide 3: ORB -----------------------------------------------------------
add_strategy_slide(
    num="02",
    name="Opening Range Breakout (ORB)",
    thesis="The first 30 minutes set the day's range. A break above (or below) signals follow-through.",
    chart_path=HERE / "orb.png",
    rule_lines=[
        "• Mark the high & low of the first N minutes (commonly 15 or 30).",
        "• BUY when price breaks above the opening-range high.",
        "• SHORT (or skip) on a break below the opening-range low.",
        "",
        "Variants: volume-confirmation filters, no-progress time stops,",
        "per-symbol loss caps to prevent re-entry chop.",
    ],
    works_lines=[
        "• Days with a clear morning thesis — earnings reactions, macro releases, gap opens.",
        "• High-beta names where intraday range is wide enough to develop.",
    ],
    fails_lines=[
        "• Listless mid-day sessions — false breakouts that immediately reverse.",
        "• Tight opening ranges in low-vol stocks → many micro-breakouts.",
    ],
)


# ---- Slide 4: VWAP ----------------------------------------------------------
add_strategy_slide(
    num="03",
    name="VWAP Reversion",
    thesis="Volume-weighted average price acts as fair value. Excessive deviation tends to revert.",
    chart_path=HERE / "vwap.png",
    rule_lines=[
        "• Compute VWAP = Σ(price × volume) / Σ(volume) cumulatively from open.",
        "• When price diverges far ABOVE VWAP → SELL (expect pullback).",
        "• When price diverges far BELOW VWAP → BUY (expect bounce).",
        "",
        "Variants: thresholds in standard-deviation bands,",
        "or trend mode (long if price > VWAP, short if below).",
    ],
    works_lines=[
        "• Range-bound or oscillating sessions — price snaps back to volume mean.",
        "• Liquid, high-volume names where VWAP reliably reflects institutional flow.",
    ],
    fails_lines=[
        "• Strong one-way trend days — price diverges further, never returns.",
        "• Thin-volume periods — VWAP itself becomes noisy and unreliable.",
    ],
)


# ---- Slide 5: Comparison summary -------------------------------------------
s = prs.slides.add_slide(blank)
add_filled_rect(s, 0, 0, SW, SH, WHITE)
add_filled_rect(s, 0, 0, 0.15, SH, NAVY)
add_filled_rect(s, 0.15, 0, SW - 0.15, 0.08, GOLD)

add_text(s, 0.7, 0.35, 11.5, 0.75,
          "Side-by-Side Comparison",
          size=32, bold=True, color=NAVY, font_name="Calibri")
add_text(s, 0.7, 1.05, 11.5, 0.5,
          "Three different bets on intraday price behaviour. Each works in a different regime.",
          size=15, color=MUTED, font_name="Calibri")

# Comparison table — manually placed for visual control
def add_card(x, y, w, h, *, title: str, color: RGBColor, body_lines):
    # Card background
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                                 Inches(x), Inches(y), Inches(w), Inches(h))
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.color.rgb = LIGHT
    # Colored top stripe
    stripe = s.shapes.add_shape(MSO_SHAPE.RECTANGLE,
                                   Inches(x), Inches(y), Inches(w), Inches(0.18))
    set_fill(stripe, color)
    # Title
    add_text(s, x + 0.25, y + 0.35, w - 0.5, 0.4, title,
              size=18, bold=True, color=NAVY, font_name="Calibri")
    # Body — each body line is (label, value)
    body_y = y + 1.0
    for label, value in body_lines:
        add_text(s, x + 0.25, body_y, w - 0.5, 0.3, label,
                  size=11, bold=True, color=MUTED, font_name="Calibri")
        add_text(s, x + 0.25, body_y + 0.3, w - 0.5, 0.6, value,
                  size=12, color=INK, font_name="Calibri")
        body_y += 1.0


card_y = 1.9
card_h = 5.1
card_w = 3.9
gap = 0.25
left = 0.7

add_card(left + (card_w + gap) * 0, card_y, card_w, card_h,
          title="MA Crossover",
          color=TEAL,
          body_lines=[
              ("ENTRY", "Short EMA crosses above long EMA"),
              ("THESIS", "Capture confirmed trends"),
              ("REGIME", "Trending markets"),
              ("WEAKNESS", "Whipsaws in chop; lagging entries"),
          ])
add_card(left + (card_w + gap) * 1, card_y, card_w, card_h,
          title="Opening Range Breakout",
          color=GOLD,
          body_lines=[
              ("ENTRY", "Break above 1st-30-min range high"),
              ("THESIS", "Morning sets the day's direction"),
              ("REGIME", "News / event-driven days"),
              ("WEAKNESS", "False breakouts; tight-range days"),
          ])
add_card(left + (card_w + gap) * 2, card_y, card_w, card_h,
          title="VWAP Reversion",
          color=GREEN,
          body_lines=[
              ("ENTRY", "Buy below / sell above VWAP"),
              ("THESIS", "Price reverts to volume-weighted fair value"),
              ("REGIME", "Range-bound, mean-reverting sessions"),
              ("WEAKNESS", "Strong-trend days: keeps diverging"),
          ])

# Footer takeaway
add_text(s, 0.7, 7.0, 12.0, 0.4,
          "Takeaway:  Pick the strategy whose regime matches the day — or run multiple sleeves and let the market decide which fires.",
          size=13, bold=True, color=NAVY, font_name="Calibri")


# ---- Helper: process-explanation slide (backtest / paper trading) -----------
def add_process_slide(*, num: str, name: str, thesis: str,
                       chart_path: Path,
                       block_a_title: str, block_a_color: RGBColor,
                       block_a_lines: list[str],
                       block_b_title: str, block_b_color: RGBColor,
                       block_b_lines: list[str]) -> None:
    s = prs.slides.add_slide(blank)
    add_filled_rect(s, 0, 0, SW, SH, WHITE)
    add_filled_rect(s, 0, 0, 0.15, SH, NAVY)
    add_filled_rect(s, 0.15, 0, SW - 0.15, 0.08, GOLD)

    add_text(s, 0.45, 0.45, 1.0, 0.5, num,
              size=14, bold=True, color=GOLD, font_name="Calibri")
    add_text(s, 0.7, 0.35, 11.0, 0.75, name,
              size=32, bold=True, color=NAVY, font_name="Calibri")
    add_text(s, 0.7, 1.05, 11.0, 0.5, thesis,
              size=15, color=MUTED, font_name="Calibri")

    # Chart on right (~55% width)
    chart_w = 7.5
    chart_x = SW - chart_w - 0.5
    chart_y = 1.8
    add_image(s, chart_path, chart_x, chart_y, w=chart_w)

    # Two text blocks on the left
    text_x = 0.7
    text_w = 5.0

    # Block A — what / how
    add_text(s, text_x, 1.95, text_w, 0.4, block_a_title,
              size=15, bold=True, color=block_a_color, font_name="Calibri")
    add_text(s, text_x, 2.4, text_w, 2.8, block_a_lines,
              size=13, color=INK, font_name="Calibri")

    # Block B — caveats / why it matters
    y_b = 4.7
    add_text(s, text_x, y_b, text_w, 0.4, block_b_title,
              size=15, bold=True, color=block_b_color, font_name="Calibri")
    add_text(s, text_x, y_b + 0.45, text_w, 2.5, block_b_lines,
              size=13, color=INK, font_name="Calibri")


# ---- Slide 6: Probability-based strategy ------------------------------------
add_process_slide(
    num="04",
    name="Probability-Based: Learn the Pattern from Data",
    thesis="Define a price-action trigger, then count how often the same pattern historically reached its target before its stop. Trade only when that empirical probability is reliably above 50%.",
    chart_path=HERE / "probability_strategy.png",
    block_a_title="▸ How it works",
    block_a_color=TEAL,
    block_a_lines=[
        "• Define a trigger: \"price rose X% in the last N min.\"",
        "• Walk every historical bar where the trigger fired.",
        "• Look forward M min — did price hit +Y target",
        "   before −Z stop?  Count wins / losses / timeouts.",
        "• That ratio is the tradable probability.",
        "• Train on 2023–24, validate on 2025–26 to confirm",
        "   the rate holds out of sample.",
    ],
    block_b_title="▸ Why it matters",
    block_b_color=GREEN,
    block_b_lines=[
        "• The feature is defined in the same terms the trade uses",
        "   — no gap between calibration and execution.",
        "• Sweep (N, X, M, Y, Z) to find the highest-edge pattern.",
        "• Add context filters (volume, market direction, breadth)",
        "   to lift the probability further.",
        "• Caveat: ~65% is the empirical ceiling on price-only",
        "   features. Higher requires new data classes.",
    ],
)


# ---- Slide 7: Backtest ------------------------------------------------------
add_process_slide(
    num="05",
    name="Backtest: Validate on History",
    thesis="Replay the strategy across past minute bars to estimate hypothetical P&L before risking capital.",
    chart_path=HERE / "backtest.png",
    block_a_title="▸ What we measure",
    block_a_color=TEAL,
    block_a_lines=[
        "• Compound return — equity from $1 over the test window.",
        "• Sharpe ratio — return per unit of daily volatility.",
        "• Max drawdown — worst peak-to-trough loss.",
        "• Win rate, average win, average loss.",
        "• Per-trade expectancy = P(win)×Y − P(loss)×Z.",
    ],
    block_b_title="▸ Critical caveats",
    block_b_color=RED,
    block_b_lines=[
        "• Train / test split — tune on 2023–24, validate on 2025–26.",
        "• Look-ahead bias — features must use only past data.",
        "• Transaction costs — every trade pays commission + slippage.",
        "• Survivorship — the universe must be selected without",
        "   knowledge of who survived.",
    ],
)


# ---- Slide 8: Paper Trading -------------------------------------------------
add_process_slide(
    num="06",
    name="Paper Trading: Live Dress Rehearsal",
    thesis="Same code as the backtest, but running against real-time data and a broker's simulated paper account.",
    chart_path=HERE / "paper_trading.png",
    block_a_title="▸ What it tests",
    block_a_color=TEAL,
    block_a_lines=[
        "• Live data ingest — does the feed deliver bars on time?",
        "• Decision latency — entry signals fire fast enough to fill.",
        "• Order routing — broker API accepts and confirms orders.",
        "• EOD flatten — positions close at session end as expected.",
        "• Restart logic — harness recovers from crashes / network blips.",
    ],
    block_b_title="▸ Why it matters",
    block_b_color=GREEN,
    block_b_lines=[
        "• Paper trading catches bugs the backtest can't — latency,",
        "   partial fills, restart state, off-hours behaviour.",
        "• Acts as the final filter before live capital.",
        "• Caveat: paper fills are simulated optimistically — real",
        "   markets will show some slippage vs. paper prices.",
    ],
)


# Write output
out_path = HERE / "strategies_overview.pptx"
prs.save(str(out_path))
print(f"Wrote {out_path}")
