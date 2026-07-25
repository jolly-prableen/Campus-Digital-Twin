"""
Campus Digital Twin — Weekly PDF Report Generator
=================================================
Generates a professional sustainability report as PDF using reportlab.
Includes: executive summary, building breakdown, anomaly summary,
and auto-generated recommendations.

Usage:
    from app.data.report_generator import generate_weekly_report
    path = generate_weekly_report(days=7)
"""

import os
from datetime import datetime, timedelta

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, HRFlowable,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

from app.config import ELECTRICITY_TARIFF_INR_PER_KWH, GRID_EMISSION_FACTOR_KG_PER_KWH, VALID_BUILDINGS
from app.ml.lstm_common import load_series

REPORTS_DIR = "data/reports"


def _get_building_summary(days=7):
    """Collect stats for all buildings over the last N days."""
    summaries = []
    for bid in VALID_BUILDINGS:
        df = load_series(bid, "electricity_kwh")
        if df.empty:
            summaries.append({"building_id": bid, "total_kwh": 0, "daily_avg_kwh": 0, "status": "no_data"})
            continue

        df = df.set_index("timestamp")
        cutoff = df.index.max() - timedelta(days=days)
        recent = df[df.index >= cutoff]
        total_kwh = float(recent["value"].sum())
        daily_avg = total_kwh / days if days > 0 else 0
        total_co2 = total_kwh * GRID_EMISSION_FACTOR_KG_PER_KWH
        total_cost = total_kwh * ELECTRICITY_TARIFF_INR_PER_KWH

        summaries.append({
            "building_id": bid,
            "total_kwh": round(total_kwh, 2),
            "daily_avg_kwh": round(daily_avg, 2),
            "total_co2_kg": round(total_co2, 2),
            "total_cost_inr": round(total_cost, 2),
            "status": "ok",
        })

    summaries.sort(key=lambda x: x["total_kwh"], reverse=True)
    return summaries


def _get_previous_summary(days=7):
    """Get summary for the period BEFORE the current one (for comparison)."""
    summaries = []
    for bid in VALID_BUILDINGS:
        df = load_series(bid, "electricity_kwh")
        if df.empty:
            continue
        df = df.set_index("timestamp")
        latest = df.index.max()
        window_end = latest - timedelta(days=days)
        window_start = window_end - timedelta(days=days)
        window = df[(df.index > window_start) & (df.index <= window_end)]
        if not window.empty:
            summaries.append({"building_id": bid, "total_kwh": float(window["value"].sum())})
    return {s["building_id"]: s["total_kwh"] for s in summaries}


def _get_anomaly_count(days=7):
    """Count anomalies from the detected_anomalies table."""
    import sqlite3
    db_path = "data/campus_twin.db"
    if not os.path.exists(db_path):
        return 0, {}
    conn = sqlite3.connect(db_path)
    try:
        cursor = conn.execute(
            "SELECT COUNT(*) FROM detected_anomalies WHERE detected_at >= datetime('now', ?)",
            (f"-{days} days",),
        )
        total = cursor.fetchone()[0]

        cursor2 = conn.execute(
            "SELECT building_id, COUNT(*) as cnt FROM detected_anomalies "
            "WHERE detected_at >= datetime('now', ?) GROUP BY building_id ORDER BY cnt DESC",
            (f"-{days} days",),
        )
        per_building = {row[0]: row[1] for row in cursor2.fetchall()}
    except Exception:
        total = 0
        per_building = {}
    finally:
        conn.close()
    return total, per_building


def _get_heatmap_status():
    """Get current heatmap status for all buildings."""
    import torch
    from app.ml.whatif import get_baseline_forecast
    statuses = []
    for b in VALID_BUILDINGS:
        model_path = f"models/lstm_{b}_electricity_kwh.pt"
        if not os.path.exists(model_path):
            statuses.append({"building_id": b, "status": "unknown"})
            continue
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        historical_mean = checkpoint["mean"]
        forecast = get_baseline_forecast(b, "electricity_kwh")
        predicted_mean = float(forecast.mean())
        ratio = predicted_mean / historical_mean if historical_mean > 0 else 1.0
        if ratio > 1.15:
            status = "red"
        elif ratio < 0.85:
            status = "green"
        else:
            status = "yellow"
        statuses.append({"building_id": b, "status": status})
    return statuses


def generate_weekly_report(days=7):
    """Generate a PDF sustainability report. Returns the file path."""
    os.makedirs(REPORTS_DIR, exist_ok=True)
    date_str = datetime.now().strftime("%Y-%m-%d")
    file_path = os.path.join(REPORTS_DIR, f"weekly_report_{date_str}.pdf")

    doc = SimpleDocTemplate(file_path, pagesize=A4,
                            topMargin=25*mm, bottomMargin=25*mm,
                            leftMargin=20*mm, rightMargin=20*mm)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("Title2", parent=styles["Title"], fontSize=22, spaceAfter=6)
    heading_style = ParagraphStyle("Heading2", parent=styles["Heading2"], fontSize=14,
                                   textColor=colors.HexColor("#1a237e"), spaceAfter=8)
    subheading_style = ParagraphStyle("Heading3", parent=styles["Heading3"], fontSize=12,
                                      textColor=colors.HexColor("#333333"), spaceAfter=6)
    body_style = ParagraphStyle("Body2", parent=styles["BodyText"], fontSize=10, leading=14)
    small_style = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=8, textColor=colors.grey)

    story = []

    # ---- PAGE 1: Executive Summary ----
    story.append(Paragraph("Campus Digital Twin", title_style))
    story.append(Paragraph("Weekly Sustainability Report", ParagraphStyle("Sub", parent=styles["Heading3"], fontSize=14, textColor=colors.HexColor("#555555"))))
    story.append(Spacer(1, 4*mm))

    start_date = (datetime.now() - timedelta(days=days)).strftime("%d %b %Y")
    end_date = datetime.now().strftime("%d %b %Y")
    story.append(Paragraph(f"<b>Period:</b> {start_date} to {end_date}", body_style))
    story.append(Paragraph(f"<b>Generated:</b> {datetime.now().strftime('%d %b %Y, %I:%M %p')}", body_style))
    story.append(Spacer(1, 6*mm))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#1a237e"), thickness=2))
    story.append(Spacer(1, 6*mm))

    summaries = _get_building_summary(days)
    prev_summaries = _get_previous_summary(days)
    total_kwh = sum(s["total_kwh"] for s in summaries)
    total_co2 = sum(s["total_co2_kg"] for s in summaries if "total_co2_kg" in s)
    total_cost = sum(s["total_cost_inr"] for s in summaries if "total_cost_inr" in s)
    prev_total_kwh = sum(prev_summaries.values()) if prev_summaries else 0

    story.append(Paragraph("<b>Executive Summary</b>", heading_style))
    story.append(Spacer(1, 3*mm))

    summary_data = [
        ["Metric", "Value"],
        ["Total Electricity Consumed", f"{total_kwh:,.1f} kWh"],
        ["Total CO2 Emissions", f"{total_co2:,.1f} kg"],
        ["Estimated Total Cost", f"Rs {total_cost:,.0f}"],
    ]
    if prev_total_kwh > 0:
        change = ((total_kwh - prev_total_kwh) / prev_total_kwh) * 100
        direction = "increased" if change > 0 else "decreased"
        summary_data.append(["vs Previous Period", f"{abs(change):.1f}% {direction}"])

    heatmap = _get_heatmap_status()
    green_count = sum(1 for h in heatmap if h["status"] == "green")
    red_count = sum(1 for h in heatmap if h["status"] == "red")
    yellow_count = sum(1 for h in heatmap if h["status"] == "yellow")
    summary_data.append(["Campus Heatmap", f"{green_count} green, {yellow_count} yellow, {red_count} red"])

    summary_table = Table(summary_data, colWidths=[180, 280])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(summary_table)
    story.append(PageBreak())

    # ---- PAGE 2: Building-wise Breakdown ----
    story.append(Paragraph("<b>Building-wise Breakdown</b>", heading_style))
    story.append(Spacer(1, 3*mm))

    table_data = [["Building", "Avg Daily kWh", "Total kWh", "Cost (Rs)", "CO2 (kg)", "Status"]]
    for s in summaries:
        status_icon = {"green": "GREEN", "yellow": "YELLOW", "red": "RED"}.get(
            next((h["status"] for h in heatmap if h["building_id"] == s["building_id"]), "unknown"), "N/A"
        )
        table_data.append([
            s["building_id"],
            f"{s['daily_avg_kwh']:.1f}",
            f"{s['total_kwh']:,.1f}",
            f"{s['total_cost_inr']:,.0f}",
            f"{s['total_co2_kg']:,.1f}",
            status_icon,
        ])

    building_table = Table(table_data, colWidths=[60, 80, 80, 70, 70, 60])
    building_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "LEFT"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f5f5")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(building_table)
    story.append(PageBreak())

    # ---- PAGE 3: Anomaly Summary ----
    story.append(Paragraph("<b>Anomaly Summary</b>", heading_style))
    story.append(Spacer(1, 3*mm))

    anomaly_count, per_building_anomalies = _get_anomaly_count(days)
    story.append(Paragraph(f"Total anomalies detected this period: <b>{anomaly_count}</b>", body_style))
    story.append(Spacer(1, 3*mm))

    if per_building_anomalies:
        anomaly_data = [["Building", "Anomaly Count"]]
        for bid, cnt in sorted(per_building_anomalies.items(), key=lambda x: -x[1]):
            anomaly_data.append([bid, str(cnt)])
        anomaly_table = Table(anomaly_data, colWidths=[150, 150])
        anomaly_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a237e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cccccc")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(anomaly_table)
    else:
        story.append(Paragraph("No anomalies detected this period.", body_style))

    story.append(PageBreak())

    # ---- PAGE 4: Recommendations ----
    story.append(Paragraph("<b>Recommendations</b>", heading_style))
    story.append(Spacer(1, 3*mm))

    recommendations = []
    for s in summaries:
        bid = s["building_id"]
        status = next((h["status"] for h in heatmap if h["building_id"] == bid), "unknown")
        if status == "red":
            recommendations.append(f"<b>{bid}</b> is flagged RED — usage is above normal. Consider scheduling an energy audit or checking HVAC schedules.")
        if per_building_anomalies.get(bid, 0) > 5:
            recommendations.append(f"<b>{bid}</b> had {per_building_anomalies[bid]} anomalies — review equipment schedules and sensor health.")

    if prev_total_kwh > 0:
        change = ((total_kwh - prev_total_kwh) / prev_total_kwh) * 100
        if change > 10:
            recommendations.append(f"Campus electricity consumption <b>increased by {change:.1f}%</b> compared to the previous period. Investigate the cause.")
        elif change < -10:
            recommendations.append(f"Campus electricity consumption <b>decreased by {abs(change):.1f}%</b> — great progress toward sustainability goals!")

    if not recommendations:
        recommendations.append("All buildings are within normal operating ranges. No immediate action required.")

    for i, rec in enumerate(recommendations, 1):
        story.append(Paragraph(f"{i}. {rec}", body_style))
        story.append(Spacer(1, 2*mm))

    story.append(Spacer(1, 10*mm))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#cccccc"), thickness=1))
    story.append(Spacer(1, 3*mm))
    story.append(Paragraph("Campus Digital Twin — Automated Sustainability Report", small_style))
    story.append(Paragraph(f"Generated on {datetime.now().strftime('%d %b %Y at %I:%M %p')}", small_style))

    doc.build(story)
    return file_path
