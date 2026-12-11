# Stage 6 — Remote Deployment Guide

How to run `stage6_paper.py` continuously on a Linux server, with a daily report cron job.

Two components run on separate schedules:

| Component | Schedule | Mechanism |
|---|---|---|
| **Paper trader loop** (`stage6_paper.py`) | Continuous during RTH (9:30 – 16:00 ET, Mon–Fri) | systemd service |
| **Daily report** (`stage6_report.py`) | Once daily at 16:15 ET | cron |

The paper trader itself detects RTH and sleeps outside it — you can leave the service always-on and it'll just idle overnight/weekends.

---

## Server recommendation

- **Instance**: AWS EC2 t3.small (2 vCPU, 2 GB RAM, ~$15/month) or DigitalOcean $12/mo droplet
- **OS**: Ubuntu 22.04 LTS
- **Region**: `us-east-1` (closest to Alpaca's servers = lowest data latency)
- **Storage**: 20 GB gp3 EBS is plenty (~5 GB for models + feature matrix, rest for logs)
- **Network**: Standard — no special egress needed, Alpaca API is all HTTPS

Minimal specs matter here: the engine's steady-state is ~50 events/minute, which even a t3.micro handles. Go slightly larger (t3.small) for headroom during morning volume spikes.

---

## 1. Server setup (one-time)

Connect to the fresh server:

```bash
ssh -i your_key.pem ubuntu@your.server.ip
```

Install system dependencies:

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv git logrotate mailutils
```

Clone the repo (or `rsync` your local copy):

```bash
cd /home/ubuntu
git clone <your-repo-url> baseline_project
cd baseline_project
```

Create a Python venv and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install pandas numpy matplotlib pyyaml alpaca-py yfinance
```

Copy the trained feature matrix (this is the big file — ~330 MB):

```bash
# From your local machine:
scp -i your_key.pem -r results/feature_matrix_v1 ubuntu@your.server.ip:/home/ubuntu/baseline_project/results/
```

---

## 2. Secrets configuration

Create an environment file that both systemd and cron will source:

```bash
sudo mkdir -p /etc/stage6
sudo tee /etc/stage6/env > /dev/null <<'EOF'
ALPACA_API_KEY=your_paper_api_key_here
ALPACA_SECRET_KEY=your_paper_secret_here

# Optional — for the daily report email
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=you@gmail.com
SMTP_PASS=your_app_password
EOF

sudo chmod 600 /etc/stage6/env
sudo chown root:root /etc/stage6/env
```

**Never commit `/etc/stage6/env` to git.** These credentials give order-placement access to your Alpaca account.

---

## 3. Systemd service — continuous paper trader

Create the service definition:

```bash
sudo tee /etc/systemd/system/stage6-paper.service > /dev/null <<'EOF'
[Unit]
Description=Stage 6 paper trader (LiveInferenceEngine + Alpaca)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=/home/ubuntu/baseline_project
EnvironmentFile=/etc/stage6/env
ExecStart=/home/ubuntu/baseline_project/venv/bin/python3 -u stage6_paper.py \
          --notional 5000 --poll 30 --feed iex
Restart=on-failure
RestartSec=30

# Cap resource use so a runaway won't take down the box
MemoryMax=1G
CPUQuota=90%

# Rotate stdout/stderr through journald
StandardOutput=journal
StandardError=journal
SyslogIdentifier=stage6-paper

[Install]
WantedBy=multi-user.target
EOF
```

Enable and start:

```bash
sudo systemctl daemon-reload
sudo systemctl enable stage6-paper
sudo systemctl start stage6-paper
```

Verify:

```bash
sudo systemctl status stage6-paper
# should show "active (running)"

# Watch it live:
sudo journalctl -u stage6-paper -f
```

Handy commands:

```bash
sudo systemctl stop stage6-paper       # halt
sudo systemctl restart stage6-paper    # bounce (picks up state pkl)
sudo systemctl disable stage6-paper    # don't auto-start on boot
sudo journalctl -u stage6-paper --since today
sudo journalctl -u stage6-paper --since "1 hour ago"
```

Because the paper trader persists state to `results/stage6_state/paper_state.pkl` after every polling iteration, a restart resumes with all open positions and the sizer's rolling history intact.

---

## 4. Cron — daily report at 16:15 ET

Cron doesn't natively use ET; the server is likely in UTC. In summer 16:15 ET = 20:15 UTC (EDT), in winter = 21:15 UTC (EST). Two options:

**Option A — set the server timezone to America/New_York:**

```bash
sudo timedatectl set-timezone America/New_York
```

Then cron can use ET times directly. Simpler; recommended.

**Option B — use UTC times** and just live with the 1-hour shift twice a year. Ugly, don't do it.

After setting the timezone, create the cron job:

```bash
crontab -e
```

Add these lines:

```
# Daily performance report — 16:15 ET Mon-Fri (RTH weekdays)
15 16 * * 1-5 cd /home/ubuntu/baseline_project && \
              /home/ubuntu/baseline_project/venv/bin/python3 stage6_report.py \
              --notional 5000 --quiet --email you@example.com \
              2>&1 | logger -t stage6-report

# Weekly recap — Friday 16:20 ET
20 16 * * 5   cd /home/ubuntu/baseline_project && \
              /home/ubuntu/baseline_project/venv/bin/python3 stage6_report.py \
              --notional 5000 --quiet --email you@example.com \
              2>&1 | logger -t stage6-recap
```

Cron gets a stripped environment by default, so the SMTP variables need to be sourced explicitly. Simpler than editing crontab-syntax env: source `/etc/stage6/env` inside a wrapper script.

Create `/home/ubuntu/baseline_project/run_report.sh`:

```bash
tee /home/ubuntu/baseline_project/run_report.sh > /dev/null <<'EOF'
#!/bin/bash
set -e
cd /home/ubuntu/baseline_project
set -a  # export everything
source /etc/stage6/env
set +a
exec ./venv/bin/python3 stage6_report.py "$@"
EOF
chmod +x /home/ubuntu/baseline_project/run_report.sh
```

Then simplify the cron line:

```
15 16 * * 1-5 /home/ubuntu/baseline_project/run_report.sh --notional 5000 --quiet --email you@example.com 2>&1 | logger -t stage6-report
```

Verify cron is running the job:

```bash
grep CRON /var/log/syslog | tail -20
grep stage6-report /var/log/syslog | tail -20
```

---

## 5. Log rotation

Systemd's journald handles the paper trader's logs automatically (default rotation: 4 GB or 30 days). Check size:

```bash
sudo journalctl --disk-usage
```

For the reports themselves, we write text/html/json files under `results/stage6_reports/`. Set up rotation to purge > 90 days:

```bash
sudo tee /etc/logrotate.d/stage6 > /dev/null <<'EOF'
/home/ubuntu/baseline_project/results/stage6_reports/*.txt
/home/ubuntu/baseline_project/results/stage6_reports/*.html
/home/ubuntu/baseline_project/results/stage6_reports/*.json
{
    daily
    rotate 90
    missingok
    notifempty
    compress
    delaycompress
}
EOF
```

The rotator kicks in daily via `/etc/cron.daily/logrotate` (system default).

---

## 6. Health monitoring & alerts

Two things you want alerts on:

**A. Service down**

Cron every 5 min:

```
*/5 * * * * /home/ubuntu/baseline_project/run_healthcheck.sh
```

`run_healthcheck.sh`:

```bash
#!/bin/bash
if ! systemctl is-active --quiet stage6-paper; then
  echo "stage6-paper is not running" | \
    mail -s "ALERT: stage6-paper down" you@example.com
fi
```

**B. Trade drift**

The daily report already flags this in the "HEALTH CHECKS" section. Set your email filter to look for `[red]` in the subject. Even better: parse the JSON summary in the cron script and fire an alert only when a metric goes red:

```bash
# Add after the report cron
15 16 * * 1-5 python3 -c "
import json
from pathlib import Path
import datetime
d = datetime.date.today().isoformat()
p = Path('/home/ubuntu/baseline_project/results/stage6_reports/' + d + '.json')
if p.exists():
    s = json.load(p.open())
    for k,v in s['health'].items():
        if v == 'red':
            print(f'{k}: {v}')
" | mail -s "ALERT: stage6 metric red" you@example.com 2>/dev/null
```

**C. Alpaca API errors**

Systemd journal captures all Alpaca errors from the paper trader. Grep every 15 min:

```bash
*/15 * * * * (sudo journalctl -u stage6-paper --since "15 min ago" | grep -i "error\|traceback" | head -20 | mail -s "stage6 errors" you@example.com) 2>/dev/null || true
```

---

## 7. First-day checklist

Before you enable the systemd service in real mode, walk through this in `--dry-run`:

```bash
cd /home/ubuntu/baseline_project
source venv/bin/activate
set -a; source /etc/stage6/env; set +a

# 7a. Sanity: model loads and Alpaca keys work
python3 -c "
from alpaca.trading.client import TradingClient
import os
c = TradingClient(os.environ['ALPACA_API_KEY'], os.environ['ALPACA_SECRET_KEY'], paper=True)
print(f'Account equity: \${float(c.get_account().equity):,.2f}')
print(f'Buying power:  \${float(c.get_account().buying_power):,.2f}')
"

# 7b. One dry-run iteration — should complete in ~10s
python3 stage6_paper.py --dry-run --once

# 7c. Full dry-run for 5 minutes
timeout 300 python3 stage6_paper.py --dry-run

# 7d. Check the state file was created
ls -la results/stage6_state/
python3 -c "
import pickle
s = pickle.load(open('results/stage6_state/paper_state.pkl','rb'))
print(f'trade_log entries: {len(s.get(\"trade_log\", []))}')"

# 7e. Generate a test report
./run_report.sh --quiet
cat results/stage6_reports/$(date +%Y-%m-%d).txt
```

If all five steps succeed, you're clear to `sudo systemctl start stage6-paper`.

---

## 8. Deployment schedule (recommended)

**Week 0** — dry-run only (`--dry-run` flag in systemd unit). Confirms polling, logging, decision flow, no orders submitted.

**Weeks 1-2** — small live (`--notional 500`). Observes real fills, slippage, order timing. Any of these can invalidate assumptions.

**Weeks 3-8** — target live (`--notional 5000`). This is where you learn whether backtest metrics hold up. Watch for:

- Trade cadence within backtest range (4-8/week)
- Win rate stays ≥ 55%
- Sizer mult remains in [0.35, 1.0] band (not stuck at floor)
- No unexpected losses or Alpaca errors

**Month 3 review** — full statistical audit. Do live metrics agree with backtest bootstrap CI? If yes, ready to consider scaling. If no, root-cause the drift before adding capital.

---

## 9. Common issues and fixes

**Q: paper trader spams "no bars returned" during RTH.**

A: IEX feed occasionally has gaps for lightly-traded symbols. Only IEX symbols are covered on the free tier. If persistent, upgrade to `--feed sip` (requires Alpaca subscription).

**Q: `Trade rejected: buying_power` errors.**

A: Alpaca paper account has fixed starting equity ($100k). If you request oversized notional, orders get rejected. Verify `--notional` × K × sizer_ceiling < account equity × 0.5 (leave headroom).

**Q: state pkl gets corrupt after crash.**

A: Delete it and restart. The trader loses its adaptive sizer history but is otherwise fine — sizer re-warms after 20 trades.

**Q: cron not firing.**

A: Check timezone (`timedatectl`), check `crontab -l -u ubuntu`, check `sudo grep CRON /var/log/syslog`. Common cause: forgot `chmod +x` on `run_report.sh`.

**Q: How do I stop the whole thing?**

```bash
sudo systemctl stop stage6-paper
crontab -r  # deletes all cron entries for the current user
```

**Q: How do I inspect what the strategy is *thinking* right now?**

```bash
sudo journalctl -u stage6-paper -f       # live decision stream
tail -f results/stage6_reports/$(date +%Y-%m-%d).txt  # after 16:15 ET
```

Or look at the persisted state directly:

```bash
python3 -c "
import pickle
s = pickle.load(open('/home/ubuntu/baseline_project/results/stage6_state/paper_state.pkl','rb'))
print('open positions:')
for sym, pos in s['engine']['open_positions'].items():
    print(f'  {sym}: {pos}')
print(f'sizer trades logged: {len(s[\"engine\"][\"sizer_recent\"])}')
print(f'total trade log entries: {len(s[\"trade_log\"])}')
"
```

---

## 10. What this deployment gets you

**Operationally:**
- 24/7 paper trader, auto-restart on crash
- Persisted state — restarts pick up mid-position without losing anything
- Daily email report at 16:15 ET
- Health check emails when metrics drift
- 90 days of logged reports for audit

**Cost:**
- ~$15/month for a t3.small (probably $10 with Reserved pricing)
- Alpaca paper trading is free
- Email via Gmail SMTP is free
- Total: **~$15/month for a fully automated paper-trading harness**

**Effort after setup:**
- Read the daily email at 4:15pm every day (2 min)
- Weekly Friday recap (5 min)
- Monthly review of health check trends (30 min)
- Total: ~1 hour/month of ongoing attention

---

## 11. Beyond paper — steps to consider before live capital

Once the paper trader has run for 8+ weeks and metrics agree with backtest:

1. **Compute realized slippage** — average of (fill_price − bar_close_price) per trade. If systematically > 3 bps, your effective break-even cost is worse than backtest assumed and expected returns need to be re-computed.

2. **Compare realized win rate to bootstrap CI** — if live falls outside the [3.14%, 66.29%] CI at the 8-week mark, the strategy has drifted materially from its expected distribution. Suspend and diagnose.

3. **Increase notional gradually** — never jump from $5k to $50k. Double every 4 weeks, watching for any regime break or execution surprises.

4. **Deploy on Alpaca live** — same code, `paper=False` in `TradingClient`, real capital. From this codebase perspective, it's a one-line change. From a risk perspective, it's a completely different world. Do it slowly.
