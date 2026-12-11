# Scheduling — start at night, kick in at market open

The paper-trade harness `xs_ma_area_paper.py` is **idle-when-closed**:
it checks `in_rth(now, warmup_minutes)` at every poll and just logs an
"idle" line when the market is shut.  So you can launch it any time
before 9:30 ET and it will start trading on its own.

Two recommended ways to schedule it.  Pick whichever matches your OS.

---

## Option A — macOS / Linux: cron

Set up an hourly check that ensures the harness is running.  If it's
already running, the script no-ops; if it died (or was never started),
it relaunches.  Crank up to every minute if you want sub-minute restart
guarantees.

### 1. Create a launcher script

`~/.../Trade/start_paper.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

# Skip on weekends — saves API calls and log noise
DOW=$(date +%u)   # Mon=1 ... Sun=7
if [[ $DOW -gt 5 ]]; then
  exit 0
fi

# Idempotent — only one instance ever runs
if pgrep -f "xs_ma_area_paper.py.*--loop" > /dev/null; then
  exit 0
fi

export ALPACA_API_KEY="<paper-key>"
export ALPACA_SECRET_KEY="<paper-secret>"

# Use full path to your venv's python if you're in one
PYTHON="${PYTHON:-/usr/bin/env python3}"

nohup "$PYTHON" -u xs_ma_area_paper.py \
    --config config_xs_ma_area_v2.yaml \
    --submit-orders \
    --loop \
    --poll-seconds 30 \
    >> logs/paper_runner.log 2>&1 &
```

Make it executable:

```bash
chmod +x ~/.../Trade/start_paper.sh
```

### 2. Schedule it via cron

`crontab -e`:

```
# Trading harness — try to start every weekday at 8:00 PM and again
# every hour up to 9:25 AM.  If it's already running, the script exits
# fast.  If the host rebooted overnight, the next hourly tick relaunches.
0 20 * * 1-5  ~/.../Trade/start_paper.sh
0 *  * * 1-5  ~/.../Trade/start_paper.sh
```

(Replace `~/.../Trade` with the actual absolute path on your system.)

The 8:00 PM run gets things started.  The hourly fallback covers
restart-and-recover after reboots, network blips, OS sleep, etc.

The harness itself sleeps when outside RTH and exits at 16:00 ET.
Tomorrow's 8:00 PM run starts a fresh process for the next session.

---

## Option B — macOS: launchd (cleaner than cron on Mac)

Create `~/Library/LaunchAgents/com.local.xs_ma_area.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>com.local.xs_ma_area</string>

  <key>ProgramArguments</key>
  <array>
    <string>/bin/bash</string>
    <string>-c</string>
    <string>~/.../Trade/start_paper.sh</string>
  </array>

  <key>StartCalendarInterval</key>
  <array>
    <!-- 8 PM the night before -->
    <dict>
      <key>Hour</key><integer>20</integer>
      <key>Minute</key><integer>0</integer>
    </dict>
    <!-- Hourly retries between 5 AM and 9 AM -->
    <dict>
      <key>Hour</key><integer>5</integer>
      <key>Minute</key><integer>0</integer>
    </dict>
    <dict>
      <key>Hour</key><integer>6</integer>
      <key>Minute</key><integer>0</integer>
    </dict>
    <dict>
      <key>Hour</key><integer>7</integer>
      <key>Minute</key><integer>0</integer>
    </dict>
    <dict>
      <key>Hour</key><integer>8</integer>
      <key>Minute</key><integer>0</integer>
    </dict>
    <dict>
      <key>Hour</key><integer>9</integer>
      <key>Minute</key><integer>0</integer>
    </dict>
  </array>

  <key>RunAtLoad</key>
  <true/>
  <key>StandardOutPath</key>
  <string>~/.../Trade/logs/launchd.out</string>
  <key>StandardErrorPath</key>
  <string>~/.../Trade/logs/launchd.err</string>
</dict>
</plist>
```

Load it:

```bash
launchctl load -w ~/Library/LaunchAgents/com.local.xs_ma_area.plist
```

---

## Verifying it's working

```bash
cd ~/.../Trade

# Is the loop process alive?
pgrep -fl "xs_ma_area_paper.py"

# Today's trade decisions log
tail -f logs/paper_$(date +%Y%m%d).log

# Holdings persisted between iterations
cat state/live_state.json
```

When the market is closed you should see lines like:

```
[INFO] outside RTH/warmup window (22:30:00 ET); idle
```

When it kicks in at 10:00 ET (after 30-min warmup) you should see entry
evaluations, EMA stats, and (if `--submit-orders`) Alpaca order
submissions.

---

## First-time sanity check

Before letting it run live overnight, smoke-test once during market
hours:

```bash
cd ~/.../Trade
export ALPACA_API_KEY=...
export ALPACA_SECRET_KEY=...

# Pull live bars + run one strategy step.  Logs only — no orders.
python3 xs_ma_area_paper.py \
    --config config_xs_ma_area_v2.yaml \
    --dry-run \
    --once
```

You should see one block per symbol with the latest indicators, and
either a "no candidates" line or an "ENTRY {sym}" preview that does
NOT submit anything.

If that works, schedule the loop with `--submit-orders`.
