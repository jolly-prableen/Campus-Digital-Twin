"""
Campus Digital Twin — Scheduled Report Generator
===============================================
Uses APScheduler to automatically generate PDF sustainability reports
on configurable schedules (daily, weekly, monthly).

Reports are saved to data/reports/ and a generation log is maintained.

Usage:
    from app.scheduler import start_scheduler, stop_scheduler, get_schedule_status
    start_scheduler()     # called automatically on API startup
    stop_scheduler()      # graceful shutdown
"""

import os
import logging
from datetime import datetime

logger = logging.getLogger("scheduler")

# ---------------------------------------------------------------------
# Report schedule configuration
# ---------------------------------------------------------------------
REPORT_SCHEDULES = {
    "daily": {
        "cron_hour": 6,
        "cron_minute": 0,
        "report_days": 1,
        "description": "Daily summary at 6:00 AM",
    },
    "weekly": {
        "cron_hour": 7,
        "cron_minute": 30,
        "cron_day_of_week": "mon",
        "report_days": 7,
        "description": "Weekly report every Monday at 7:30 AM",
    },
    "monthly": {
        "cron_hour": 8,
        "cron_minute": 0,
        "cron_day": 1,
        "report_days": 30,
        "description": "Monthly report on the 1st at 8:00 AM",
    },
}

_scheduler = None
_generation_log = []  # in-memory log of recent generations
_MAX_LOG_SIZE = 50


def _generate_report_task(report_type):
    """APScheduler job: generate a report of the specified type."""
    from app.data.report_generator import generate_weekly_report

    config = REPORT_SCHEDULES.get(report_type)
    if not config:
        logger.error(f"Unknown report type: {report_type}")
        return

    start_time = datetime.now()
    try:
        file_path = generate_weekly_report(days=config["report_days"])
        elapsed = (datetime.now() - start_time).total_seconds()
        entry = {
            "timestamp": datetime.now().isoformat(),
            "report_type": report_type,
            "status": "success",
            "file_path": file_path,
            "file_size_bytes": os.path.getsize(file_path) if os.path.exists(file_path) else 0,
            "elapsed_seconds": round(elapsed, 2),
            "period_days": config["report_days"],
        }
        logger.info(f"Scheduled {report_type} report generated: {file_path} ({elapsed:.1f}s)")
    except Exception as e:
        elapsed = (datetime.now() - start_time).total_seconds()
        entry = {
            "timestamp": datetime.now().isoformat(),
            "report_type": report_type,
            "status": "error",
            "error": str(e),
            "elapsed_seconds": round(elapsed, 2),
        }
        logger.error(f"Scheduled {report_type} report failed: {e}")

    _generation_log.append(entry)
    if len(_generation_log) > _MAX_LOG_SIZE:
        _generation_log.pop(0)


def start_scheduler():
    """Start the APScheduler with configured report schedules.
    Called automatically on API startup."""
    global _scheduler

    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.triggers.cron import CronTrigger
    except ImportError:
        logger.warning("APScheduler not installed. Scheduled reports disabled. "
                       "Install with: pip install apscheduler")
        return False

    _scheduler = BackgroundScheduler(timezone="Asia/Kolkata")

    for report_type, config in REPORT_SCHEDULES.items():
        trigger_kwargs = {
            "hour": config["cron_hour"],
            "minute": config["cron_minute"],
        }
        if "cron_day_of_week" in config:
            trigger_kwargs["day_of_week"] = config["cron_day_of_week"]
        if "cron_day" in config:
            trigger_kwargs["day"] = config["cron_day"]

        trigger = CronTrigger(**trigger_kwargs)
        _scheduler.add_job(
            _generate_report_task,
            trigger=trigger,
            args=[report_type],
            id=f"report_{report_type}",
            name=f"{report_type} report",
            replace_existing=True,
        )
        logger.info(f"Scheduled {report_type}: {config['description']}")

    _scheduler.start()
    logger.info("Report scheduler started")
    return True


def stop_scheduler():
    """Gracefully shut down the scheduler."""
    global _scheduler
    if _scheduler:
        _scheduler.shutdown(wait=False)
        _scheduler = None
        logger.info("Report scheduler stopped")


def get_schedule_status():
    """Return current scheduler status and job details."""
    if not _scheduler:
        return {
            "scheduler_running": False,
            "message": "Scheduler not started (APScheduler may not be installed)",
            "schedules": _summarize_schedules(),
            "recent_generations": _generation_log[-10:],
        }

    jobs = []
    for job in _scheduler.get_jobs():
        next_run = job.next_run_time
        jobs.append({
            "id": job.id,
            "name": job.name,
            "next_run": next_run.isoformat() if next_run else None,
        })

    return {
        "scheduler_running": True,
        "active_jobs": len(jobs),
        "jobs": jobs,
        "schedules": _summarize_schedules(),
        "recent_generations": _generation_log[-10:],
    }


def trigger_scheduled_report(report_type="weekly"):
    """Manually trigger a scheduled report (bypasses the cron schedule).
    Useful for on-demand generation without waiting for the next scheduled run."""
    config = REPORT_SCHEDULES.get(report_type)
    if not config:
        return {"status": "error", "message": f"Unknown report type '{report_type}'. "
                f"Valid: {list(REPORT_SCHEDULES.keys())}"}

    _generate_report_task(report_type)
    if _generation_log:
        return _generation_log[-1]
    return {"status": "error", "message": "Generation failed silently"}


def _summarize_schedules():
    result = {}
    for rtype, config in REPORT_SCHEDULES.items():
        result[rtype] = {
            "description": config["description"],
            "report_days": config["report_days"],
        }
    return result
