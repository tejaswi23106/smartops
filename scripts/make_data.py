"""Generate the fictional SmartOps corpus: 5 SOP PDFs and 2 operational tables.

Everything is deterministic (fixed seed), so the evaluation's expected answers never drift.
Run:  python scripts/make_data.py
"""

from __future__ import annotations

import csv
import random
from datetime import date, datetime, timedelta
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

ROOT = Path(__file__).resolve().parents[1]
SOPS = ROOT / "data" / "sops"
TABLES = ROOT / "data" / "tables"

# Each SOP is a list of pages; each page is a list of (heading, text) sections.
SOP_DOCS = {
    "SOP-01_Incident_Response": ("SOP-01: Incident Response", [
        [("1. Purpose and scope",
          "This procedure defines how Kestrel Cloud detects, classifies, responds to and learns from production "
          "incidents. It applies to every customer-facing service, including payments-api, auth, search, "
          "notifications and billing."),
         ("2. Severity levels",
          "SEV1: complete outage of a customer-facing service or confirmed data loss. "
          "SEV2: major degradation affecting more than 10% of customers, or loss of a critical feature with no workaround. "
          "SEV3: minor degradation with a workaround available. "
          "SEV4: cosmetic issue or internal-only impact with no customer effect.")],
        [("3. Response targets",
          "The on-call engineer must acknowledge a page within 5 minutes for SEV1, 15 minutes for SEV2, "
          "60 minutes for SEV3 and 1 business day for SEV4. "
          "Target time to resolve is 4 hours for SEV1 and 8 hours for SEV2. SEV3 and SEV4 are resolved in the "
          "normal sprint process."),
         ("4. Escalation",
          "If a SEV1 is not acknowledged within 5 minutes, the page escalates automatically to the secondary "
          "on-call engineer, and after 15 minutes to the engineering manager. A SEV1 always has a named "
          "incident commander who is not the person debugging.")],
        [("5. Communication",
          "For SEV1 incidents, the incident commander posts a status update in the #incident channel every "
          "30 minutes, and Customer Support updates the public status page within 15 minutes of declaration. "
          "For SEV2 incidents, updates are posted every 60 minutes."),
         ("6. Postmortems",
          "A blameless postmortem is mandatory for every SEV1 and SEV2 incident and must be published within "
          "5 business days of resolution. Postmortems are optional for SEV3 and not required for SEV4. Each "
          "postmortem lists the root cause, the timeline and at least one action item with an owner.")],
    ]),
    "SOP-02_Change_and_Deployment": ("SOP-02: Change and Deployment Management", [
        [("1. Change types",
          "A standard change is a pre-approved, low-risk change deployed through the CI/CD pipeline. "
          "An emergency change fixes an active SEV1 or SEV2 incident and may skip the normal approval queue, "
          "but it needs approval from the incident commander and must be reviewed within 2 business days."),
         ("2. Approvals",
          "Every production deployment needs one approving code review. Changes to payments-api or billing "
          "need two approvals, one of them from the owning team.")],
        [("3. Deployment windows",
          "Standard production deployments are allowed Tuesday to Thursday between 10:00 and 16:00 IST. "
          "No standard deployments are allowed on Fridays, weekends or public holidays."),
         ("4. Change freeze",
          "A change freeze applies from 20 December to 2 January every year and during the 48 hours before a "
          "major product launch. Only emergency changes are allowed during a freeze.")],
        [("5. Rollback criteria",
          "A deployment must be rolled back if the error rate stays above 2% for 5 minutes, if p95 latency "
          "doubles compared with the previous hour, or if any health check fails for 3 consecutive minutes. "
          "Rollbacks do not need approval."),
         ("6. Deployment metrics",
          "Each team reviews its change failure rate monthly. The target change failure rate, meaning "
          "deployments that are rolled back or fail, is below 15% per team per month.")],
    ]),
    "SOP-03_Access_Management": ("SOP-03: Access Management", [
        [("1. Principles",
          "Access follows least privilege. Every human account is tied to one named employee; shared accounts "
          "are not allowed except for documented break-glass accounts."),
         ("2. Requesting access",
          "Access is requested through the IT portal and approved by the requester's manager and the system "
          "owner. Standard access requests are fulfilled within 1 business day.")],
        [("3. Production access",
          "Production access is granted just-in-time for a maximum of 8 hours and must reference a ticket or "
          "incident ID. Break-glass accounts may be used only during a SEV1 and must be reported to Security "
          "within 24 hours."),
         ("4. Access reviews",
          "System owners review all access to their systems every quarter and remove access that is no longer "
          "needed. Privileged access is reviewed every month.")],
        [("5. Offboarding",
          "When an employee leaves, all access must be revoked within 4 hours of their last working time. "
          "For involuntary exits, access is revoked before the employee is informed."),
         ("6. Password and MFA",
          "Multi-factor authentication is mandatory for every account. Passwords must be at least 14 characters "
          "and are never shared over chat or email.")],
    ]),
    "SOP-04_Backup_and_Recovery": ("SOP-04: Backup and Disaster Recovery", [
        [("1. Service tiers",
          "Tier 1 services are payments-api, auth and billing. Tier 2 services are search and notifications. "
          "Tier 3 covers internal tools."),
         ("2. Recovery objectives",
          "Tier 1: recovery point objective (RPO) of 15 minutes and recovery time objective (RTO) of 1 hour. "
          "Tier 2: RPO of 4 hours and RTO of 8 hours. Tier 3: RPO of 24 hours and RTO of 3 business days.")],
        [("3. Backup schedule",
          "Tier 1 databases use continuous write-ahead-log archiving plus a full snapshot every 6 hours. Tier 2 "
          "databases take a snapshot every 4 hours. Backups are encrypted and stored in a second region."),
         ("4. Retention",
          "Daily backups are kept for 35 days and monthly backups for 13 months. Backups are never deleted "
          "manually; expiry is automatic.")],
        [("5. Restore drills",
          "Each Tier 1 service runs a restore drill every month, and each Tier 2 service every quarter. A drill "
          "passes only if the restore meets the tier's RTO and the restored data passes integrity checks."),
         ("6. Disaster declaration",
          "Only the VP of Engineering or the on-call incident commander for a SEV1 can declare a disaster and "
          "start a regional failover.")],
    ]),
    "SOP-05_On_Call": ("SOP-05: On-Call Policy", [
        [("1. Rotation",
          "Each team runs a weekly on-call rotation with a primary and a secondary engineer. Handoff happens "
          "every Monday at 10:00 IST with a written summary of open issues."),
         ("2. Eligibility",
          "Engineers join the rotation after 8 weeks at Kestrel Cloud and after shadowing one full rotation.")],
        [("3. Expectations",
          "The primary on-call engineer must be reachable at all times during the rotation and able to start "
          "work within 15 minutes of a page. No engineer should be primary on-call for more than one week in "
          "every four."),
         ("4. Fatigue limits",
          "If an engineer is paged more than 5 times between 22:00 and 07:00 in one week, the team lead must "
          "review the alerts and reduce noise before the next rotation.")],
        [("5. Compensation",
          "Engineers receive one day of time off in lieu for each week of primary on-call, and half a day for "
          "each week of secondary on-call."),
         ("6. Alert hygiene",
          "Every alert must link to a runbook. Alerts that fire without needing human action for two weeks "
          "in a row are reviewed and removed or tuned.")],
    ]),
}


def make_pdfs() -> None:
    SOPS.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    for stem, (title, pages) in SOP_DOCS.items():
        doc = SimpleDocTemplate(str(SOPS / f"{stem}.pdf"), pagesize=A4,
                                title=title, author="Kestrel Cloud Operations (fictional)")
        story = [Paragraph(title, styles["Title"]),
                 Paragraph("Kestrel Cloud is a fictional company. Version 3.2, owner: Operations.", styles["Italic"]),
                 Spacer(1, 12)]
        for i, page in enumerate(pages):
            if i:
                story.append(PageBreak())
            for heading, text in page:
                story += [Paragraph(heading, styles["Heading2"]), Paragraph(text, styles["BodyText"]), Spacer(1, 10)]
        doc.build(story)


SERVICES = ["payments-api", "auth", "search", "notifications", "billing"]
TEAMS = {"payments-api": "payments", "billing": "payments", "auth": "identity",
         "search": "discovery", "notifications": "platform"}
ACK_TARGET = {"SEV1": 5, "SEV2": 15, "SEV3": 60, "SEV4": 480}


def make_tables(seed: int = 20260701) -> None:
    rng = random.Random(seed)
    TABLES.mkdir(parents=True, exist_ok=True)
    start = datetime(2026, 7, 1, 0, 0)

    incidents = []
    for i in range(1, 121):
        sev = rng.choices(["SEV1", "SEV2", "SEV3", "SEV4"], weights=[8, 22, 45, 25])[0]
        service = rng.choice(SERVICES)
        opened = start + timedelta(minutes=rng.randrange(0, 153 * 24 * 60))
        target = ACK_TARGET[sev]
        ack = max(1, round(rng.uniform(0.3, 1.6) * target)) if sev != "SEV4" else rng.randrange(20, 900)
        resolve = {"SEV1": rng.randrange(40, 420), "SEV2": rng.randrange(60, 700),
                   "SEV3": rng.randrange(120, 3000), "SEV4": rng.randrange(300, 9000)}[sev]
        cause = rng.choices(["deploy", "config", "capacity", "dependency", "hardware"], weights=[35, 25, 15, 18, 7])[0]
        incidents.append({
            "incident_id": f"INC-{i:04d}", "opened_at": opened.strftime("%Y-%m-%d %H:%M"),
            "month": opened.strftime("%Y-%m"), "service": service, "team": TEAMS[service], "severity": sev,
            "detected_by": rng.choices(["alert", "customer", "engineer"], weights=[70, 18, 12])[0],
            "time_to_ack_min": ack, "time_to_resolve_min": resolve, "root_cause": cause,
            "customer_impact": sev in ("SEV1", "SEV2") or rng.random() < 0.3,
            "postmortem_done": (rng.random() < 0.85) if sev in ("SEV1", "SEV2") else (rng.random() < 0.2),
        })
    incidents.sort(key=lambda r: r["opened_at"])

    deployments = []
    d = date(2026, 7, 1)
    n = 0
    while d <= date(2026, 11, 30):
        for _ in range(rng.randrange(0, 5) if d.weekday() < 5 else rng.randrange(0, 2)):
            n += 1
            service = rng.choice(SERVICES)
            emergency = rng.random() < 0.07
            fail_p = {"payments": 0.10, "identity": 0.14, "discovery": 0.20, "platform": 0.12}[TEAMS[service]]
            r = rng.random()
            outcome = "rolled_back" if r < fail_p * 0.7 else ("failed" if r < fail_p else "success")
            deployments.append({
                "deploy_id": f"DEP-{n:04d}", "date": d.isoformat(), "month": d.strftime("%Y-%m"),
                "weekday": d.strftime("%A"), "service": service, "team": TEAMS[service],
                "change_type": "emergency" if emergency else "standard", "outcome": outcome,
                "duration_min": rng.randrange(4, 45),
            })
        d += timedelta(days=1)

    for name, rows in (("incidents", incidents), ("deployments", deployments)):
        with (TABLES / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"incidents: {len(incidents)} rows, deployments: {len(deployments)} rows")


if __name__ == "__main__":
    make_pdfs()
    make_tables()
    print("PDFs:", sorted(p.name for p in SOPS.glob("*.pdf")))
