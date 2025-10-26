import pandas as pd
import sys

def validate_vitals(path: str) -> dict:
    df = pd.read_csv(path)
    report = {"file": path, "rows": len(df), "checks": []}
    required_cols = ["SubjectID","VisitName","TreatmentArm","SystolicBP","DiastolicBP","HeartRate","Temperature"]
    report["checks"].append(("columns_present", all(c in df.columns for c in required_cols)))
    # Ranges
    in_range = (
        df["SystolicBP"].between(95,200).all() and
        df["DiastolicBP"].between(55,130).all() and
        df["HeartRate"].between(50,120).all() and
        df["Temperature"].between(35.0,40.0).all()
    )
    report["checks"].append(("ranges_ok", in_range))
    # Fever count
    fevers = (df["Temperature"] > 38.0).sum()
    report["checks"].append(("fever_count_1_to_2", 1 <= fevers <= 2))
    # HR linkage: for fever rows, HR >= 67 (60 + 7)
    if fevers > 0:
        fever_hr_ok = df.loc[df["Temperature"] > 38.0, "HeartRate"].ge(67).all()
    else:
        fever_hr_ok = True
    report["checks"].append(("fever_hr_link_ok", fever_hr_ok))
    # Week 12 effect: mean SBP Active vs Placebo at Week 12
    wk12 = df[df["VisitName"] == "Week 12"]
    effect_ok = True
    effect = None
    if not wk12.empty and {"TreatmentArm","SystolicBP"}.issubset(wk12.columns):
        means = wk12.groupby("TreatmentArm")["SystolicBP"].mean().to_dict()
        if "Active" in means and "Placebo" in means:
            effect = means["Active"] - means["Placebo"]
            effect_ok = effect <= -3 and effect >= -7  # approx -5 ±2
    report["checks"].append(("week12_sbp_effect_approx_-5mmHg", effect_ok))
    report["week12_effect"] = effect
    return report

def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "data/pilot/vitals.csv"
    r = validate_vitals(path)
    print(r)

if __name__ == "__main__":
    main()
