# Scope

Project: Constraint-aware synthetic clinical-trial data & TMF generator
Track: Regeneron “Tech” Prize — Health/biomed

## Trial Scenario (Demo)
- Indication: Rheumatoid Arthritis (autoimmune)
- Phase: 3
- Design: Parallel, double-blind; 2 arms (Active vs Placebo)
- Sample Size: Pilot N=10 (for iteration); Final N=100 (50/arm)
- Visits: Screening, Day 1, Week 4, Week 12
- Primary Endpoint: Change from baseline Systolic BP at Week 12
- Secondary Endpoints: Heart Rate by visit, Fever incidence (>38.0 °C), AE counts & outcomes

## Deliverables (for judges)
- `data/pilot/vitals.csv` and `data/final/vitals.csv` (if scaled)
- `data/pilot/ae.tsv` (SDTM AE domain)
- `docs/SIV_log.md` (TMF artifact)
- `docs/investigator_db.md` (15-row US site list)
- `checks/validation_report.md` (pass/fail with summary stats)
- Streamlit demo for generate → validate → download

## Out of Scope
- Real PHI/EHR; restricted datasets requiring approvals
- Medical imaging generation (GAN/diffusion) for diagnostics
