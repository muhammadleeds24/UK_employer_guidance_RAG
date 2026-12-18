"""Paths and the list of GOV.UK guides used as the knowledge base."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
DOCS_PATH = PROCESSED_DIR / "documents.jsonl"
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"
INDEX_DIR = ROOT / "data" / "index"

GOVUK_API = "https://www.gov.uk/api/content/"

# Employer-facing GOV.UK guides (path after gov.uk/)
GUIDES = [
    "employing-staff",  # redirects to the step-by-step guide
    "employment-contracts-and-conditions",
    "employment-status",
    "check-job-applicant-right-to-work",
    "national-minimum-wage-rates",
    "paye-for-employers",
    "workplace-pensions-employers",
    "holiday-entitlement-rights",
    "maximum-weekly-working-hours",
    "rest-breaks-work",
    "flexible-working",
    "employers-sick-pay",
    "statutory-sick-pay",
    "employers-maternity-pay-leave",
    "employers-paternity-pay-leave",
    "employers-adoption-pay-leave",
    "shared-parental-leave-and-pay-employer-guide",
    "parental-bereavement-pay-leave",
    "time-off-for-dependants",
    "redundancy-your-rights",
    "dismiss-staff",
    "disciplinary-procedures-and-action-at-work",
    "agency-workers-your-rights",
    "whistleblowing",
    "solve-workplace-dispute",
    "workplace-temperatures",
]
