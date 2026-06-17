"""
dataops/scheduler.py
─────────────────────
Schedules the data pipeline to run every 3 minutes.
Logs every execution with timestamp, status, and duration.

Run with:
    python dataops/scheduler.py

Stop with:  Ctrl + C
"""

import time
import signal
import sys
from datetime import datetime
from pathlib import Path

# ── Allow import from project root ───────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dataops.pipeline import run_pipeline, log

# ── Config ────────────────────────────────────────────────────
INTERVAL_SECONDS = 180   # 3 minutes = 180 seconds
DISPLAY_INTERVAL = True  # print countdown to terminal


def countdown(seconds: int):
    """Print a live countdown ticker in the terminal."""
    for remaining in range(seconds, 0, -1):
        mins, secs = divmod(remaining, 60)
        print(
            f"\r  ⏱  Next run in: {mins:02d}:{secs:02d}  "
            f"(Ctrl+C to stop scheduler)",
            end="",
            flush=True,
        )
        time.sleep(1)
    print("\r" + " " * 55 + "\r", end="", flush=True)


def handle_shutdown(sig, frame):
    print("\n")
    log.info("🛑 Scheduler stopped by user (Ctrl+C).")
    sys.exit(0)


signal.signal(signal.SIGINT,  handle_shutdown)
signal.signal(signal.SIGTERM, handle_shutdown)


def main():
    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║         DATAOPS SCHEDULER STARTED                   ║")
    log.info(f"║  Interval : every {INTERVAL_SECONDS // 60} minutes ({INTERVAL_SECONDS}s)              ║")
    log.info("║  Stop     : Ctrl + C                                ║")
    log.info("╚══════════════════════════════════════════════════════╝")

    run_count = 0

    while True:
        run_count += 1
        log.info(f"\n{'─'*55}")
        log.info(f"  SCHEDULED EXECUTION #{run_count}  |  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log.info(f"{'─'*55}")

        status = run_pipeline()

        log.info(f"  Run #{run_count} completed with status: {status.upper()}")

        if DISPLAY_INTERVAL:
            print(f"\n  ✅ Run #{run_count} done [{status}]. Sleeping {INTERVAL_SECONDS // 60} min...")
            countdown(INTERVAL_SECONDS)
        else:
            time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
