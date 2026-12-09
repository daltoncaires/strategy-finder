# Deployment units

Versioned systemd units for running Strategy Finder as a service on a Linux host.

| File | Purpose |
| --- | --- |
| `strategy-finder-worker.service` | Continuous worker: `run-queue --until-empty`, restarts on failure. |
| `strategy-finder-batch.service` + `.timer` | Periodic drain every 15 minutes, for hosts that prefer timers over a long-lived process. |
| `worker.env.example` | Template for `STRATEGY_FINDER_DB_URL`; copy to `/etc/strategy-finder/worker.env` with mode `0600`. |

## Install

```bash
sudo useradd --system --home /opt/strategy-finder --shell /usr/sbin/nologin strategy-finder
sudo install -d -o strategy-finder -g strategy-finder \
  /opt/strategy-finder /etc/strategy-finder
sudo install -m 0644 deploy/strategy-finder-*.service deploy/strategy-finder-*.timer \
  /etc/systemd/system/
sudo install -m 0600 deploy/worker.env.example /etc/strategy-finder/worker.env
sudo systemctl daemon-reload
sudo systemctl enable --now strategy-finder-worker.service
# or, for timer-based operation:
# sudo systemctl enable --now strategy-finder-batch.timer
```

`ExecStart` assumes the checkout at `/opt/strategy-finder` with a `.venv` and the
campaign file at `/etc/strategy-finder/campaign.yaml`. Adjust the paths and the
`ReadWritePaths` list to match the host before enabling.

The worker exits when the queue is empty; `Restart=always` makes it poll again
after `RestartSec`. Alerts are emitted as `run_alert` structured log events
(`STAGE_SLOW`, `STAGE_FAILURE_RATE`, `COMPUTE_BUDGET_EXHAUSTED`), so point the
journal or log collector at those events instead of running a metrics server.
