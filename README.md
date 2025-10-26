# Synthetic Clinical Trial Generator — Cal Hacks 12 (Regeneron Tech Prize)

This starter kit gives you:
- A **pilot vitals CSV** and **SDTM AE TSV**
- A **pandas validator** to check constraints
- A tiny **Streamlit app** to view, validate, and download
- Docs and folder structure aligned to the judging rubric

## Quickstart
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

Outputs are in `data/`. All EDC/SDTM data here are **synthetic** (no PHI).

## Structure
```
app/                # Streamlit app
checks/             # Validation script
data/pilot          # Small sample datasets
data/final          # Room for scaled datasets
docs/               # Privacy, PRD, etc.
raw/                # Public registry metadata (optional)
schemas/            # Column specs
constraints.md      # Statistical & clinical rules
scope.md            # Trial scope (indication, phase, N, visits)
```

## Privacy
All data are synthetic. The sample metadata folders are placeholders for **public** registry data only.
