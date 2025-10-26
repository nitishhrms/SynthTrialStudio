# Constraints (copy-exact for generation & validation)

## Global / IDs / Visits
- `SubjectID`: RA###-### (e.g., RA001-001). Arm stays constant per subject.
- Each subject should have all scheduled visits (Screening, Day 1, Week 4, Week 12).
- Allow ≤1% missingness only if explicitly stated (default: none).

## Vitals (CSV)
Columns (exact): `SubjectID,VisitName,TreatmentArm,SystolicBP,DiastolicBP,HeartRate,Temperature`

Distributions & rules:
- SystolicBP (mmHg): Normal(mean=130, sd=10), **truncate [95, 200]**, integers
- DiastolicBP (mmHg): Normal(mean=80, sd=8), **truncate [55, 130]**, integers
- HeartRate (bpm): integers in **[60, 100]**; typical around 70–85
- Temperature (°C): Normal(mean=36.8, sd=0.3); **insert exactly 1–2 fever rows > 38.0**
- **Treatment effect (primary):** At **Week 12**, mean(SBP, Active) − mean(SBP, Placebo) ≈ **−5 mmHg**  
  - Acceptable tolerance for validation: **−7 ≤ effect ≤ −3**
- **Correlation rule:** If Temperature > 38.0 → increase HR on that row by **+7 to +10 bpm** from the subject’s typical range.

Output format:
- Single CSV code block with headers; no extra columns.

Validation acceptance:
- Columns present; ranges OK
- Fever count in {1, 2}
- For all fever rows, HR ≥ 67 bpm
- Week-12 SBP effect within [−7, −3] mmHg

## SDTM AE (TSV)
Columns (exact): `USUBJID  AETERM  AEBODSYS  AESER  AEREL  AEOUT`

Record targets:
- **20 total AE rows** for **≥15 distinct USUBJID**
- **Exactly 2** rows with `AESER='Y'` **and** `AEREL='Y'`
- **Exactly 1** row with `AEOUT='FATAL'`
- Remaining events: mild–moderate and plausible for a cardiac/autoimmune drug (e.g., Headache, Dizziness, Nausea, Palpitations, Hypertension, Syncope)
- Use realistic body systems: `Cardiac Disorders`, `Nervous System Disorders`, `Gastrointestinal Disorders`, `Vascular Disorders`, `General Disorders`
- Allowed outcomes: `RESOLVED`, `ONGOING`, `FATAL`

Validation acceptance:
- Column set exact
- Distinct USUBJID ≥ 15
- Counts match the exact serious/related and fatal constraints above

## Investigator / Site DB (Markdown)
Columns (exact):  
`InvestigatorName | SiteName | City | State | Affiliation | YearsExperience | TargetEnrollment | HistoricalScreenFailRate`

Distribution rules:
- 15 total rows; US cities **region-balanced** (Northeast, South, Midwest, West)
- `YearsExperience` in **[3, 20]**
- **Top performers (exactly 3 sites):** `TargetEnrollment > 10` **and** `HistoricalScreenFailRate < 20%`
- Remaining sites: TargetEnrollment 4–10; ScreenFail 20–40%
- Names look like US names; affiliations mix of University and Private Practice

## TMF — SIV Attendance Log (Markdown)
- 5–7 attendees with realistic roles: **PI, Sub-I, Study Coordinator, Pharmacist, CRA (Sponsor/CRO)**
- Columns: `Name | Role | Signature | Date/Time In | Date/Time Out`
- Signature field text: **"Synthetic Signature"**

## Acceptance (project-level)
- All validators pass on the latest generated datasets
- Streamlit demo can load, summarize, and show Week-12 effect & fever logic
- Repo is MIT-licensed and runs from clean install with the provided instructions
