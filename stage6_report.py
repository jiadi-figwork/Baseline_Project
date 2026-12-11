"""stage6_report.py — daily performance report for the Stage 6 paper trader.

Reads persisted state (paper_state.pkl) and produces a human-readable
summary of the current day's trading activity.  Designed to be run once
per trading day at ~16:15 ET as a cron job.

Sections:
  1. Header (date, wall clock, market state)
  2. Account summary (equity, day P&L, cumulative)
  3. Strategy state (sizer multiplier, open positions)
  4. Today's activity (entries, exits, per-symbol)
  5. Recent history (last 5 trading days, last 20 trades)
  6. Health checks (errors, expected trade cadence, sizer drift)
  7. Backtest baseline comparison

Outputs:
  - Text  : stdout + results/stage6_reports/YYYY-MM-DD.txt
  - HTML  : results/stage6_reports/YYYY-MM-DD.html  (optional)
  - Email : if --email is set, sends via SMTP

USAGE
-----
    python3 stage6_report.py                  # today's report
    python3 stage6_report.py --date 2026-01-15  # historic report
    python3 stage6_report.py --email you@example.com
"""
from __future__ import annotations
import argparse
import json
import os
import pickle
import smtplib
import sys
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "src"))

DEFAULT_STATE_PATH = REPO / "results/stage6_state/paper_state.pkl"
DEFAULT_REPORT_DIR = REPO / "results/stage6_reports"

# ==== backtest baseline (from Stage 5d chronological) ====
BACKTEST_BASELINE = {
    "trades_per_week_expected": 5.5,          # ~4-8/week typical
    "win_rate_expected":        0.62,          # 62% baseline
    "avg_size_mult_expected":   0.65,          # 0.5-0.9 in normal markets
    "annualized_return":        0.077,         # +7.7% ann
    "worst_year_compound":      -0.091,        # -9.1% in a bad year
}


# ---------------------------------------------------------------------------
def _load_state(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"State file not found: {path}\n"
                          f"Has the paper trader ever run? Check that the "
                          f"state path is correct and the loop has produced "
                          f"at least one iteration.")
    with path.open("rb") as f:
        return pickle.load(f)


def _fmt_pct(x: float, plus: bool = True) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "  n/a"
    return f"{'+' if plus and x >= 0 else ''}{x*100:.2f}%"


def _fmt_dollars(x: float) -> str:
    return f"${x:,.2f}"


def _fmt_bps(x: float) -> str:
    return f"{'+' if x >= 0 else ''}{x*1e4:.1f}bp"


def _health_indicator(observed: float, expected: float,
                       tolerance: float = 0.5, higher_is_bad: bool = False) -> str:
    """Simple traffic light: green if within tolerance × expected."""
    if observed is None:
        return "gray"
    if higher_is_bad:
        if observed > expected * (1 + tolerance):
            return "red"
        if observed > expected * (1 + tolerance * 0.5):
            return "yellow"
        return "green"
    else:
        if observed < expected * (1 - tolerance):
            return "red"
        if observed < expected * (1 - tolerance * 0.5):
            return "yellow"
        return "green"


# ---------------------------------------------------------------------------
def build_report(state: dict, target_date: pd.Timestamp, notional: float = 5000.0
                  ) -> tuple[str, str, dict]:
    """Return (text_report, html_report, machine_readable_summary)."""
    log = state.get("trade_log", [])
    engine_snap = state.get("engine", {})
    sizer_recent = engine_snap.get("sizer_recent", [])
    open_positions = engine_snap.get("open_positions", {})

    df = pd.DataFrame(log) if log else pd.DataFrame(
        columns=["action","symbol","ts","score","size_mult",
                 "entry_price","exit_price","reason","net_ret","qty"])
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"], errors="coerce")
        df["date"] = df["ts"].dt.normalize()

    today_start = target_date.normalize()
    today_end = today_start + pd.Timedelta(days=1)

    # --- today's activity ---
    today = df.loc[(df["ts"] >= today_start) & (df["ts"] < today_end)] if not df.empty else df
    today_entries = today.loc[today["action"] == "enter"]
    today_exits   = today.loc[today["action"] == "exit"]

    # --- P&L ---
    total_realised = float(df.loc[df["action"] == "exit", "net_ret"].sum() * notional) if not df.empty else 0.0
    today_realised = float(today_exits["net_ret"].sum() * notional) if not today_exits.empty else 0.0

    # --- Sizer status ---
    from stage5d_adaptive import SizerConfig, compute_multiplier
    sizer_cfg = SizerConfig()
    current_size_mult = compute_multiplier(list(sizer_recent), sizer_cfg)

    # --- Trade cadence ---
    week_ago = target_date - pd.Timedelta(days=7)
    week_entries = df.loc[(df["ts"] >= week_ago) & (df["ts"] < today_end) &
                             (df["action"] == "enter")] if not df.empty else df
    trades_last_7d = len(week_entries)

    # --- Recent win rate (last 20 completed trades) ---
    exits_all = df.loc[df["action"] == "exit"] if not df.empty else df
    last_20 = exits_all.tail(20) if not exits_all.empty else exits_all
    recent_wr = float((last_20["net_ret"] > 0).mean()) if not last_20.empty else np.nan
    recent_avg_bps = float(last_20["net_ret"].mean() * 1e4) if not last_20.empty else np.nan

    # --- Health checks ---
    hc = {
        "trade_cadence": _health_indicator(
            trades_last_7d, BACKTEST_BASELINE["trades_per_week_expected"], 0.6),
        "win_rate":      _health_indicator(
            recent_wr, BACKTEST_BASELINE["win_rate_expected"], 0.15),
        "avg_size":      _health_indicator(
            current_size_mult, BACKTEST_BASELINE["avg_size_mult_expected"], 0.5),
    }

    # ----- build text report -----
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append(f"  Stage 6 Paper-Trader Daily Report — {target_date.date()}")
    lines.append("=" * 72)
    lines.append(f"  Generated at: {datetime.now().isoformat(timespec='seconds')}")
    lines.append("")

    # --- Section 1: Account summary ---
    lines.append("── ACCOUNT ──")
    lines.append(f"  Notional per slot (at size=1.0):  {_fmt_dollars(notional)}")
    lines.append(f"  Realised P&L (today):             {_fmt_dollars(today_realised):>15}")
    lines.append(f"  Realised P&L (cumulative):        {_fmt_dollars(total_realised):>15}")
    ret_on_notional = total_realised / notional if notional > 0 else 0.0
    lines.append(f"  Return on 1-slot notional:        {_fmt_pct(ret_on_notional):>15}")
    lines.append("")

    # --- Section 2: Strategy state ---
    lines.append("── STRATEGY STATE ──")
    lines.append(f"  Current sizer multiplier:         {current_size_mult:.2f}x  "
                  f"(floor {sizer_cfg.floor:.2f}, ceiling {sizer_cfg.ceiling:.2f})")
    lines.append(f"  Rolling trade history for sizer:  {len(sizer_recent)} trades")
    if sizer_recent:
        recent_window = sizer_recent[-sizer_cfg.window:]
        recent_avg = float(np.mean(recent_window)) * 1e4
        lines.append(f"  Sizer's last-{sizer_cfg.window} avg return:      "
                      f"{recent_avg:+6.2f}bp/trade")
    lines.append(f"  Open positions:                   {len(open_positions)}")
    for sym, pos in open_positions.items():
        pos = pos if isinstance(pos, dict) else pos.__dict__
        lines.append(f"    {sym:<6}  entry={pos.get('entry_price', 0):.2f}  "
                      f"target={pos.get('target_px', 0):.2f}  "
                      f"stop={pos.get('stop_px', 0):.2f}  "
                      f"size_mult={pos.get('size_mult', 0):.2f}")
    lines.append("")

    # --- Section 3: Today's activity ---
    lines.append("── TODAY'S ACTIVITY ──")
    lines.append(f"  Entries:   {len(today_entries)}")
    lines.append(f"  Exits:     {len(today_exits)}")
    if not today_exits.empty:
        wr_today = float((today_exits["net_ret"] > 0).mean())
        avg_today = float(today_exits["net_ret"].mean() * 1e4)
        lines.append(f"  Win rate:  {wr_today*100:.1f}%")
        lines.append(f"  Avg net:   {avg_today:+.2f}bp/trade")
        lines.append("")
        lines.append("  Trade detail:")
        lines.append(f"    {'time':<10} {'sym':<5} {'entry':>8} {'exit':>8} "
                      f"{'reason':<10} {'net':>8}")
        for _, r in today_exits.iterrows():
            # Find matching entry
            entry = today_entries.loc[today_entries["symbol"] == r["symbol"]]
            entry_px = float(entry["entry_price"].iloc[-1]) if not entry.empty else 0.0
            exit_px = float(r["exit_price"]) if "exit_price" in r and pd.notna(r["exit_price"]) else 0.0
            lines.append(f"    {pd.Timestamp(r['ts']).strftime('%H:%M:%S'):<10} "
                          f"{r['symbol']:<5} {entry_px:>8.2f} {exit_px:>8.2f} "
                          f"{str(r.get('reason','')):<10} "
                          f"{_fmt_bps(r['net_ret']):>8}")
    else:
        lines.append("  No completed trades today.")
    lines.append("")

    # --- Section 4: Recent history ---
    lines.append("── LAST 20 TRADES ──")
    if not last_20.empty:
        lines.append(f"  Win rate:                          {recent_wr*100:.1f}%")
        lines.append(f"  Avg net return:                    {recent_avg_bps:+.2f}bp/trade")
        # Per-day breakdown last 5 days
        five_ago = target_date - pd.Timedelta(days=5)
        five_day = exits_all.loc[exits_all["ts"] >= five_ago]
        if not five_day.empty:
            by_day = five_day.groupby(five_day["ts"].dt.normalize()).agg(
                n=("net_ret","size"), wr=("net_ret", lambda x: (x > 0).mean()),
                pnl=("net_ret", lambda x: x.sum() * notional))
            lines.append("")
            lines.append("  Last 5 days:")
            lines.append(f"    {'date':<12} {'n':>4}  {'win-rate':>9}  {'P&L':>10}")
            for d, r in by_day.iterrows():
                lines.append(f"    {d.strftime('%Y-%m-%d'):<12} {int(r['n']):>4}  "
                              f"{r['wr']*100:>7.1f}%  {_fmt_dollars(r['pnl']):>10}")
    else:
        lines.append("  No completed trades on file.")
    lines.append("")

    # --- Section 5: Health checks vs backtest ---
    lines.append("── HEALTH CHECKS  (vs Stage 5d backtest baseline) ──")
    lines.append(f"  Trades per 7d:      {trades_last_7d:>4}  "
                  f"(baseline ≈ {BACKTEST_BASELINE['trades_per_week_expected']:.1f})   "
                  f"[{hc['trade_cadence']}]")
    lines.append(f"  Rolling win rate:   {recent_wr*100:>4.1f}%  "
                  f"(baseline ≈ {BACKTEST_BASELINE['win_rate_expected']*100:.1f}%)   "
                  f"[{hc['win_rate']}]")
    lines.append(f"  Sizer multiplier:   {current_size_mult:>4.2f}  "
                  f"(baseline ≈ {BACKTEST_BASELINE['avg_size_mult_expected']:.2f})   "
                  f"[{hc['avg_size']}]")
    lines.append("")

    # --- Section 6: Interpretation ---
    lines.append("── INTERPRETATION ──")
    interpretations = []
    if hc["win_rate"] == "red":
        interpretations.append(
            "  ⚠ Rolling win rate significantly below backtest baseline. "
            "This is the primary drift signal; if it persists >30 trades, "
            "consider suspending live capital allocation.")
    if hc["trade_cadence"] == "red":
        if trades_last_7d < BACKTEST_BASELINE["trades_per_week_expected"] * 0.4:
            interpretations.append(
                "  ⚠ Trade cadence low. Either (a) markets have entered a "
                "low-vol regime where triggers don't fire, or (b) regime "
                "filters are blocking too much. Check filter counts.")
        else:
            interpretations.append(
                "  ⚠ Trade cadence higher than expected. Regime filters may "
                "not be working as intended.")
    if current_size_mult < 0.35:
        interpretations.append(
            "  ◐ Adaptive sizer heavily throttled — the strategy is in a "
            "protective posture. Expect small P&L moves until recent "
            "performance improves.")
    if not open_positions and len(today_exits) == 0 and len(today_entries) == 0:
        interpretations.append(
            "  ℹ Fully flat at EOD. Normal — the strategy always closes intraday.")
    if not interpretations:
        interpretations.append("  ✓ All metrics within backtest tolerances.")
    lines.extend(interpretations)
    lines.append("")

    # --- Footer ---
    lines.append("=" * 72)
    text = "\n".join(lines)

    # --- HTML variant (colored health lights) ---
    html_lines = [text.replace("<", "&lt;").replace(">", "&gt;")]
    html_lines.insert(0, "<pre style='font-family: monospace; font-size: 12px;'>")
    for color in ("green", "yellow", "red", "gray"):
        html_lines.append("")  # placeholder
    html = ("<html><body>" + "\n".join(html_lines) + "</pre></body></html>")

    # --- Machine-readable summary ---
    summary = {
        "date":                target_date.date().isoformat(),
        "notional_per_slot":   notional,
        "today_pnl":           today_realised,
        "cumulative_pnl":      total_realised,
        "return_on_notional":  ret_on_notional,
        "sizer_multiplier":    current_size_mult,
        "sizer_history_len":   len(sizer_recent),
        "open_positions":      len(open_positions),
        "today_entries":       len(today_entries),
        "today_exits":         len(today_exits),
        "trades_last_7d":      int(trades_last_7d),
        "rolling_wr_last_20":  float(recent_wr) if not np.isnan(recent_wr) else None,
        "rolling_avg_bps_20":  float(recent_avg_bps) if not np.isnan(recent_avg_bps) else None,
        "health":              hc,
        "interpretations":     interpretations,
    }

    return text, html, summary


# ---------------------------------------------------------------------------
def send_email(to_addr: str, subject: str, text: str, html: str | None = None):
    """Send via SMTP.  Assumes SMTP_HOST/SMTP_USER/SMTP_PASS env vars."""
    host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
    port = int(os.environ.get("SMTP_PORT", 587))
    user = os.environ.get("SMTP_USER")
    pwd  = os.environ.get("SMTP_PASS")
    if not user or not pwd:
        print("  ! SMTP_USER/SMTP_PASS not set — skipping email")
        return
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"]    = user
    msg["To"]      = to_addr
    msg.attach(MIMEText(text, "plain"))
    if html:
        msg.attach(MIMEText(html, "html"))
    with smtplib.SMTP(host, port) as s:
        s.starttls()
        s.login(user, pwd)
        s.send_message(msg)
    print(f"  → email sent to {to_addr}")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state",     default=str(DEFAULT_STATE_PATH),
                     help="Path to paper_state.pkl")
    ap.add_argument("--out-dir",   default=str(DEFAULT_REPORT_DIR),
                     help="Directory to write report files")
    ap.add_argument("--date",      default=None,
                     help="Report date YYYY-MM-DD (default: today)")
    ap.add_argument("--notional",  type=float, default=5000.0,
                     help="Slot notional (must match paper trader config)")
    ap.add_argument("--email",     default=None,
                     help="Send report via SMTP to this address")
    ap.add_argument("--quiet",     action="store_true",
                     help="Suppress stdout output (still writes files)")
    args = ap.parse_args()

    state = _load_state(Path(args.state))
    target_date = pd.Timestamp(args.date) if args.date else pd.Timestamp.today()

    text, html, summary = build_report(state, target_date, args.notional)

    if not args.quiet:
        print(text)

    # Persist
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    d = target_date.date().isoformat()
    (out_dir / f"{d}.txt").write_text(text)
    (out_dir / f"{d}.html").write_text(html)
    (out_dir / f"{d}.json").write_text(json.dumps(summary, indent=2))
    if not args.quiet:
        print(f"→ wrote report files to {out_dir}/{d}.*")

    if args.email:
        subject = f"Stage 6 paper report — {d}"
        send_email(args.email, subject, text, html)


if __name__ == "__main__":
    main()
