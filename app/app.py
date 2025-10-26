# app/app.py
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from io import BytesIO, StringIO
from pathlib import Path
import zipfile
from datetime import datetime
import re
import os
from math import erf

# ---------- Torch (robust import) ----------
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except Exception as _torch_err:
    HAS_TORCH = False
    torch = None
    nn = None
    optim = None

# Optional SciPy (for exact Welch t-test); falls back to normal approx if missing
try:
    from scipy.stats import ttest_ind
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

# Optional YAML (for Rule Studio / RBQM)
try:
    import yaml
    HAS_YAML = True
except Exception:
    HAS_YAML = False

# ======================== App setup ========================
st.set_page_config(
    page_title="SynthTrial Studio — constraint-aware synthetic EDC with auto-repair, what-if efficacy, TMF, edit checks, RBQM & CSR.",
    layout="wide"
)
base = Path(__file__).resolve().parents[1]

# ======================== Session state ========================
if "vitals_df" not in st.session_state:
    st.session_state["vitals_df"] = None
if "ae_df" not in st.session_state:
    st.session_state["ae_df"] = None
if "vitals_noisy_df" not in st.session_state:
    st.session_state["vitals_noisy_df"] = None
if "rules_yaml" not in st.session_state:
    st.session_state["rules_yaml"] = None
# NEW: store generated docs
if "csr_draft_md" not in st.session_state:
    st.session_state["csr_draft_md"] = None
if "rbqm_md" not in st.session_state:
    st.session_state["rbqm_md"] = None

# ======================== Safe table renderer ========================
def show_df(df):
    if df is None:
        return
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    try:
        st.dataframe(df, use_container_width=True)
    except TypeError:
        st.dataframe(df)

# ======================== Generative (MVN) model ========================
NUM_COLS = ["SystolicBP","DiastolicBP","HeartRate","Temperature"]
VISITS = ["Screening","Day 1","Week 4","Week 12"]
ARMS = ["Active","Placebo"]

def _to_num_block(df_block: pd.DataFrame) -> pd.DataFrame:
    X = df_block[NUM_COLS].apply(pd.to_numeric, errors="coerce").dropna()
    return X

def fit_mvn_models(train_df: pd.DataFrame):
    """
    Fit mean + covariance for each (VisitName, TreatmentArm) block.
    Returns dict[(visit, arm)] = {"mu": np.array(4,), "cov": np.array(4x4)}
    Falls back to diagonal cov if too few rows.
    """
    models = {}
    for v in VISITS:
        for a in ARMS:
            blk = train_df[(train_df["VisitName"]==v) & (train_df["TreatmentArm"]==a)]
            X = _to_num_block(blk)
            if len(X) >= 8:
                mu = X.mean().to_numpy()
                cov = np.cov(X.to_numpy(), rowvar=False)
            else:
                # Fallback priors close to your rules
                mu = np.array([130, 80, 75, 36.8], dtype=float)
                cov = np.diag(np.array([10**2, 8**2, 8**2, 0.3**2], dtype=float))
            # Stabilize covariance
            cov = cov + 1e-6 * np.eye(len(NUM_COLS))
            models[(v,a)] = {"mu": mu, "cov": cov}
    return models

def generate_vitals_mvn(n_per_arm=50, target_effect=-5.0, seed=123,
                        train_source: str = "pilot", current_df: pd.DataFrame | None = None):
    """
    Sample per Visit×Arm from MVN learned on train_source.
    Enforce ranges, add 1–2 fevers (HR>=67), snap Week-12 effect to target.
    """
    rng = np.random.default_rng(seed)
    if train_source == "current" and isinstance(current_df, pd.DataFrame) and not current_df.empty:
        train_df = current_df.copy()
    else:
        train_df = load_pilot_vitals()

    models = fit_mvn_models(train_df)

    rows = []
    subj_active = [f"RA001-{i:03d}" for i in range(1, n_per_arm+1)]
    subj_placebo = [f"RA001-{i:03d}" for i in range(n_per_arm+1, 2*n_per_arm+1)]

    for arm, subjects in [("Active", subj_active), ("Placebo", subj_placebo)]:
        for sid in subjects:
            for visit in VISITS:
                m = models[(visit, arm)]
                x = np.random.default_rng(rng.integers(0, 2**31-1)).multivariate_normal(
                    mean=m["mu"], cov=m["cov"], size=1
                )[0]
                sbp, dbp, hr, temp = x.tolist()
                rows.append([
                    sid, visit, arm,
                    int(np.clip(round(sbp), 95, 200)),
                    int(np.clip(round(dbp), 55, 130)),
                    int(np.clip(round(hr), 50, 120)),
                    float(np.clip(temp, 35.0, 40.0)),
                ])

    df = pd.DataFrame(rows, columns=["SubjectID","VisitName","TreatmentArm"] + NUM_COLS)

    # Add 1–2 fever rows with HR >= 67
    k = int(rng.integers(1, 3))
    idx = rng.choice(df.index, size=k, replace=False)
    df.loc[idx, "Temperature"] = rng.uniform(38.1, 38.8, size=k)
    df.loc[idx, "HeartRate"] = np.maximum(df.loc[idx, "HeartRate"], 67)

    # Snap Week-12 effect exactly to target (adjust Active SBP at Week-12)
    wk12 = df["VisitName"] == "Week 12"
    means = df.loc[wk12].groupby("TreatmentArm")["SystolicBP"].mean().to_dict()
    if "Active" in means and "Placebo" in means:
        current = means["Active"] - means["Placebo"]
        adjust = target_effect - current
        mask = wk12 & (df["TreatmentArm"] == "Active")
        df.loc[mask, "SystolicBP"] = (
            df.loc[mask, "SystolicBP"] + adjust
        ).round().astype(int).clip(95, 200)

    return df

# # ======================== Diffusion (DDPM) tabular generator ========================
# # - Learns from vitals numeric columns, conditioned on VisitName + TreatmentArm
# # - Standard DDPM noise-prediction with a small MLP; fast enough for a short demo train.
# # - After sampling: clamp ranges, inject 1–2 fevers, snap Week-12 effect.

# VISIT_LIST = ["Screening","Day 1","Week 4","Week 12"]
# ARM_LIST   = ["Active","Placebo"]
# COND_DIM   = len(VISIT_LIST) + len(ARM_LIST)   # 4 + 2 = 6
# X_DIM      = len(NUM_COLS)                     # 4 vitals columns

# def _one_hot_visit_arm(visit: str, arm: str) -> np.ndarray:
#     v = np.zeros(len(VISIT_LIST), dtype=np.float32)
#     a = np.zeros(len(ARM_LIST), dtype=np.float32)
#     if visit in VISIT_LIST: v[VISIT_LIST.index(visit)] = 1.0
#     if arm in ARM_LIST:     a[ARM_LIST.index(arm)] = 1.0
#     return np.concatenate([v, a], axis=0)

# def _fit_standardizer(train_df: pd.DataFrame):
#     """Global mean/std on NUM_COLS; robust to non-numeric via coercion."""
#     X = train_df[NUM_COLS].apply(pd.to_numeric, errors="coerce").dropna()
#     mean = X.mean().to_numpy().astype(np.float32)
#     std  = X.std(ddof=0).replace(0, 1.0).to_numpy().astype(np.float32)
#     return {"mean": mean, "std": std}

# def _standardize(arr: np.ndarray, stz):
#     return (arr - stz["mean"]) / stz["std"]

# def _destandardize(arr: np.ndarray, stz):
#     return arr * stz["std"] + stz["mean"]

# if HAS_TORCH:
#     def _timestep_embedding(t, dim: int):
#         """Sinusoidal time embedding (like transformer positional). t is LongTensor [B]."""
#         device = t.device
#         half = dim // 2
#         freqs = torch.exp(
#             torch.arange(0, half, device=device, dtype=torch.float32)
#             * -(np.log(10000.0) / max(1, half-1))
#         )
#         args = t.float().unsqueeze(1) * freqs.unsqueeze(0)   # [B, half]
#         emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
#         if dim % 2 == 1:
#             emb = torch.nn.functional.pad(emb, (0,1))
#         return emb

#     class EpsMLP(nn.Module):
#         """Predicts noise epsilon given (x_t, t, cond)."""
#         def __init__(self, x_dim=X_DIM, cond_dim=COND_DIM, t_dim=64, hidden=128):
#             super().__init__()
#             self.t_proj   = nn.Sequential(nn.Linear(t_dim, hidden), nn.SiLU())
#             self.in_proj  = nn.Sequential(nn.Linear(x_dim + cond_dim + hidden, hidden), nn.SiLU())
#             self.body     = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU())
#             self.out_proj = nn.Linear(hidden, x_dim)

#         def forward(self, x_t, t, cond):
#             # x_t: [B, x_dim]; cond: [B, cond_dim]; t: [B] long
#             t_emb = _timestep_embedding(t, 64)         # [B, 64]
#             t_h   = self.t_proj(t_emb)                 # [B, H]
#             h     = torch.cat([x_t, cond, t_h], dim=-1)
#             h     = self.in_proj(h)
#             h     = self.body(h)
#             return self.out_proj(h)                    # [B, x_dim]

#     class DDPM:
#         def __init__(self, x_dim=X_DIM, cond_dim=COND_DIM, T=200, beta_start=1e-4, beta_end=2e-2, device="cpu"):
#             self.T = T
#             self.device = device
#             # linear beta schedule
#             betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float32)
#             alphas = 1.0 - betas
#             alpha_bar = torch.cumprod(alphas, dim=0)
#             self.register(betas=betas, alphas=alphas, alpha_bar=alpha_bar)

#         def register(self, **kwargs):
#             for k,v in kwargs.items():
#                 setattr(self, k, v)

#         def q_sample(self, x0, t, eps=None):
#             """x_t = sqrt(alpha_bar_t)*x0 + sqrt(1-alpha_bar_t)*eps"""
#             if eps is None:
#                 eps = torch.randn_like(x0)
#             a_bar = self.alpha_bar[t].unsqueeze(1)        # [B,1]
#             return torch.sqrt(a_bar)*x0 + torch.sqrt(1.0 - a_bar)*eps, eps

#         @torch.no_grad()
#         def sample(self, model, n, cond, stdizer):
#             """cond: [n, COND_DIM] torch.float32 on device"""
#             x_t = torch.randn(n, X_DIM, device=self.device)
#             for t_step in reversed(range(self.T)):
#                 t = torch.full((n,), t_step, device=self.device, dtype=torch.long)
#                 eps_theta = model(x_t, t, cond)               # predict noise
#                 a_t   = self.alphas[t].unsqueeze(1)           # [B,1]
#                 a_bar = self.alpha_bar[t].unsqueeze(1)
#                 # x0 estimate
#                 x0_hat = (x_t - torch.sqrt(1 - a_bar)*eps_theta) / torch.sqrt(a_bar)
#                 # posterior mean (equivalent “denoise” step)
#                 mean = torch.sqrt(a_t) * x0_hat + torch.sqrt(1 - a_t) * eps_theta
#                 if t_step > 0:
#                     z = torch.randn_like(x_t)
#                     x_t = mean + torch.sqrt(self.betas[t]).unsqueeze(1) * z
#                 else:
#                     x_t = mean
#             x0 = x_t.detach().cpu().numpy()                  # standardized
#             x0 = _destandardize(x0, stdizer)                 # back to original scale
#             return x0

# def ddpm_prepare_data(train_df: pd.DataFrame):
#     """Return standardized X (N,4) and cond (N,6) as tensors."""
#     if not HAS_TORCH:
#         raise RuntimeError("PyTorch not installed. `pip install torch`")
#     stz = _fit_standardizer(train_df)
#     X_raw = train_df[NUM_COLS].apply(pd.to_numeric, errors="coerce").dropna()
#     idx = X_raw.index
#     X_std = _standardize(X_raw.to_numpy().astype(np.float32), stz)
#     C = []
#     for i in idx:
#         r = train_df.loc[i]
#         C.append(_one_hot_visit_arm(str(r["VisitName"]), str(r["TreatmentArm"])))
#     C = np.stack(C, axis=0).astype(np.float32)
#     return torch.from_numpy(X_std), torch.from_numpy(C), stz

# def ddpm_train(train_df: pd.DataFrame, T=200, epochs=50, batch_size=256, lr=1e-3, seed=7, device=None):
#     if not HAS_TORCH:
#         raise RuntimeError("PyTorch not installed. `pip install torch`")

#     torch.manual_seed(seed); np.random.seed(seed)
#     device = device or ("cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu")
#     X, C, stdizer = ddpm_prepare_data(train_df)
#     X = X.to(device); C = C.to(device)

#     model = EpsMLP().to(device)
#     ddpm  = DDPM(T=T, device=device)
#     opt   = optim.AdamW(model.parameters(), lr=lr)
#     n = X.shape[0]

#     for ep in range(epochs):
#         perm = torch.randperm(n, device=device)
#         for i in range(0, n, batch_size):
#             idx = perm[i:i+batch_size]
#             x0  = X[idx]
#             cond= C[idx]
#             t   = torch.randint(0, ddpm.T, (x0.size(0),), device=device, dtype=torch.long)
#             x_t, eps = ddpm.q_sample(x0, t)           # forward diffuse
#             eps_pred = model(x_t, t, cond)            # predict noise
#             loss = torch.mean((eps - eps_pred)**2)
#             opt.zero_grad(); loss.backward(); opt.step()

#     return model, ddpm, stdizer, device

# def ddpm_generate_vitals(model, ddpm_obj, stdizer, n_per_arm=50, target_effect=-5.0, seed=123):
#     if not HAS_TORCH:
#         raise RuntimeError("PyTorch not installed. `pip install torch`")
#     rng = np.random.default_rng(seed)
#     rows = []
#     subj_active = [f"RA001-{i:03d}" for i in range(1, n_per_arm+1)]
#     subj_placebo= [f"RA001-{i:03d}" for i in range(n_per_arm+1, 2*n_per_arm+1)]

#     all_subjects = [("Active", subj_active), ("Placebo", subj_placebo)]
#     with torch.no_grad():
#         for arm, subjects in all_subjects:
#             for sid in subjects:
#                 for visit in VISIT_LIST:
#                     c = _one_hot_visit_arm(visit, arm).astype(np.float32)
#                     c_t = torch.from_numpy(c).unsqueeze(0).to(ddpm_obj.device)
#                     x = ddpm_obj.sample(model, n=1, cond=c_t, stdizer=stdizer)[0]  # [4]
#                     sbp, dbp, hr, temp = x.tolist()
#                     rows.append([
#                         sid, visit, arm,
#                         int(np.clip(round(sbp), 95, 200)),
#                         int(np.clip(round(dbp), 55, 130)),
#                         int(np.clip(round(hr), 50, 120)),
#                         float(np.clip(temp, 35.0, 40.0)),
#                     ])

#     df = pd.DataFrame(rows, columns=["SubjectID","VisitName","TreatmentArm"] + NUM_COLS)

#     # Inject 1–2 fever rows (Temp>38, HR>=67)
#     k = int(rng.integers(1, 3))
#     idx = rng.choice(df.index, size=k, replace=False)
#     df.loc[idx, "Temperature"] = rng.uniform(38.1, 38.8, size=k)
#     df.loc[idx, "HeartRate"] = np.maximum(df.loc[idx, "HeartRate"], 67)

#     # Snap Week-12 effect to target
#     wk12 = df["VisitName"] == "Week 12"
#     means = df.loc[wk12].groupby("TreatmentArm")["SystolicBP"].mean().to_dict()
#     if "Active" in means and "Placebo" in means:
#         current = means["Active"] - means["Placebo"]
#         adjust = target_effect - current
#         mask = wk12 & (df["TreatmentArm"] == "Active")
#         df.loc[mask, "SystolicBP"] = (df.loc[mask, "SystolicBP"] + adjust).round().astype(int).clip(95, 200)
#     return df

# ======================== Synthetic-only guardrails ========================
SYNTHETIC_ONLY = True
SUSPECT_COL_KEYS = {
    "name","first","last","middle","patient","dob","birth","ssn","phone","email",
    "address","street","city","state","zip","mrn","member","insurance","device","ip"
}
VALUE_PATTERNS = [
    ("email", re.compile(r"\b[^@\s]+@[^@\s]+\.[^@\s]+\b", re.I)),
    ("phone", re.compile(r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b")),
    ("ssn",   re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("dob",   re.compile(r"\b(19|20)\d{2}[-/]\d{2}[-/]\d{2}\b")),
]
def lint_for_phi(df: pd.DataFrame):
    findings = []
    bad_cols = [c for c in df.columns if set(re.findall(r"[a-z]+", c.lower())) & SUSPECT_COL_KEYS]
    if bad_cols:
        findings.append(f"suspicious columns: {bad_cols}")
    for c in df.columns:
        try:
            series = df[c].astype(str).head(200)
        except Exception:
            continue
        for label, pat in VALUE_PATTERNS:
            try:
                hit = series.str.contains(pat).any()  # <-- fix: str.contains (not str_contains)
            except Exception:
                hit = False
            if hit:
                findings.append(f"values in '{c}' look like {label}")
    return len(findings) == 0, findings

# ======================== Load pilot ========================
def load_pilot_vitals():
    return pd.read_csv(base / "data" / "pilot" / "vitals.csv")
def load_pilot_ae():
    return pd.read_csv(base / "data" / "pilot" / "ae.tsv", sep="\t")

# ======================== Validation & repair ========================
def validate_vitals(df: pd.DataFrame):
    report = {"rows": int(len(df) if df is not None else 0), "checks": []}
    if df is None or df.empty:
        report["checks"] = [
            ("columns_present", False),
            ("ranges_ok", False),
            ("fever_count_1_to_2", False),
            ("fever_hr_link_ok", False),
            ("week12_sbp_effect_approx_-5mmHg", False),
        ]
        report["week12_effect"] = None
        report["fever_count"] = 0
        return report

    required = ["SubjectID","VisitName","TreatmentArm","SystolicBP","DiastolicBP","HeartRate","Temperature"]
    report["checks"].append(("columns_present", all(c in df.columns for c in required)))

    in_range = (
        pd.to_numeric(df["SystolicBP"], errors="coerce").between(95,200).all() and
        pd.to_numeric(df["DiastolicBP"], errors="coerce").between(55,130).all() and
        pd.to_numeric(df["HeartRate"], errors="coerce").between(50,120).all() and
        pd.to_numeric(df["Temperature"], errors="coerce").between(35.0,40.0).all()
    )
    report["checks"].append(("ranges_ok", bool(in_range)))

    fevers = int((pd.to_numeric(df["Temperature"], errors="coerce") > 38.0).sum())
    report["checks"].append(("fever_count_1_to_2", 1 <= fevers <= 2))

    fever_hr_ok = True
    if fevers > 0:
        fever_rows = df.loc[pd.to_numeric(df["Temperature"], errors="coerce") > 38.0, "HeartRate"]
        fever_hr_ok = bool(pd.to_numeric(fever_rows, errors="coerce").ge(67).all())
    report["checks"].append(("fever_hr_link_ok", fever_hr_ok))

    wk12 = df[df["VisitName"] == "Week 12"].copy()
    effect_ok, effect = True, None
    if not wk12.empty:
        wk12["SystolicBP"] = pd.to_numeric(wk12["SystolicBP"], errors="coerce")
        means = wk12.groupby("TreatmentArm")["SystolicBP"].mean().to_dict()
        if "Active" in means and "Placebo" in means:
            effect = float(means["Active"] - means["Placebo"])
            effect_ok = (-7 <= effect <= -3)  # target ≈ -5
    report["checks"].append(("week12_sbp_effect_approx_-5mmHg", effect_ok))
    report["week12_effect"] = effect
    report["fever_count"] = fevers
    return report

def auto_repair_vitals(df: pd.DataFrame):
    if df is None or df.empty:
        return df
    df = df.copy()
    df["SystolicBP"] = pd.to_numeric(df["SystolicBP"], errors="coerce").clip(95, 200).round().astype(int)
    df["DiastolicBP"] = pd.to_numeric(df["DiastolicBP"], errors="coerce").clip(55, 130).round().astype(int)
    df["HeartRate"] = pd.to_numeric(df["HeartRate"], errors="coerce").clip(50, 120).round().astype(int)
    df["Temperature"] = pd.to_numeric(df["Temperature"], errors="coerce").clip(35.0, 40.0)

    # ensure at least 1 fever row
    if (df["Temperature"] > 38.0).sum() == 0:
        idx = df.index[(df["VisitName"].eq("Week 4")) & (df["TreatmentArm"].eq("Active"))]
        if len(idx) == 0:
            idx = df.index[:1]
        df.loc[idx[0], "Temperature"] = 38.2
        if df.loc[idx[0], "HeartRate"] < 67:
            df.loc[idx[0], "HeartRate"] = 67

    # fever rows must have HR >= 67
    fever_idx = df.index[df["Temperature"] > 38.0]
    df.loc[fever_idx, "HeartRate"] = df.loc[fever_idx, "HeartRate"].clip(lower=67)

    # enforce Week-12 effect ≈ -5 on Active
    wk12 = df["VisitName"] == "Week 12"
    if wk12.any():
        means = df.loc[wk12].groupby("TreatmentArm")["SystolicBP"].mean().to_dict()
        if "Active" in means and "Placebo" in means:
            current = means["Active"] - means["Placebo"]
            adjust = -5.0 - current
            mask = wk12 & (df["TreatmentArm"] == "Active")
            df.loc[mask, "SystolicBP"] = (df.loc[mask, "SystolicBP"] + adjust).round().astype(int).clip(95, 200)
    return df

def effect_shift(df: pd.DataFrame, target_effect: float):
    if df is None or df.empty:
        return df
    out = df.copy()
    out["SystolicBP"] = pd.to_numeric(out["SystolicBP"], errors="coerce")
    wk12 = out["VisitName"] == "Week 12"
    if not wk12.any():
        return out
    means = out.loc[wk12].groupby("TreatmentArm")["SystolicBP"].mean().to_dict()
    if "Active" in means and "Placebo" in means:
        current = means["Active"] - means["Placebo"]
        adjust = target_effect - current
        mask = wk12 & (out["TreatmentArm"] == "Active")
        out.loc[mask, "SystolicBP"] = (out.loc[mask, "SystolicBP"] + adjust).round().astype(int).clip(95, 200)
    return out

# ======================== Quick stats helpers (p-value etc.) ========================
def _phi(x: float) -> float:
    return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))

def quick_ttest_active_minus_placebo(x_active: np.ndarray, x_placebo: np.ndarray):
    x_active = np.asarray(x_active, dtype=float); x_placebo = np.asarray(x_placebo, dtype=float)
    n1, n2 = x_active.size, x_placebo.size
    m1 = x_active.mean() if n1 else np.nan
    m2 = x_placebo.mean() if n2 else np.nan
    s1 = x_active.std(ddof=1) if n1 > 1 else np.nan
    s2 = x_placebo.std(ddof=1) if n2 > 1 else np.nan
    diff = m1 - m2
    se = np.sqrt((s1**2)/n1 + (s2**2)/n2) if (n1 > 1 and n2 > 1) else np.nan
    if HAS_SCIPY and n1 > 1 and n2 > 1:
        p = float(ttest_ind(x_active, x_placebo, equal_var=False).pvalue)
    else:
        z = diff / se if (se and np.isfinite(se)) else np.nan
        p = 2.0 * (1.0 - _phi(abs(z))) if np.isfinite(z) else np.nan
    return dict(n_active=int(n1), n_placebo=int(n2),
                mean_active=float(m1), mean_placebo=float(m2),
                sd_active=float(s1) if np.isfinite(s1) else np.nan,
                sd_placebo=float(s2) if np.isfinite(s2) else np.nan,
                diff_active_minus_placebo=float(diff),
                se=float(se) if np.isfinite(se) else np.nan,
                p_value_two_sided=float(p) if np.isfinite(p) else np.nan)

def ks_distance(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    if len(x) == 0 or len(y) == 0: return np.nan
    xs = np.sort(np.concatenate([x, y]))
    fx = np.searchsorted(np.sort(x), xs, side="right") / len(x)
    fy = np.searchsorted(np.sort(y), xs, side="right") / len(y)
    return float(np.max(np.abs(fx - fy)))

# ---------- Oncology helpers: RECIST + ORR ----------
def simulate_recist_from_vitals(df: pd.DataFrame, p_active=0.35, p_placebo=0.20, seed=777):
    """
    Make a tiny RECIST table at Week 12 only.
    CR/PR are 'responders'; SD/PD are 'non-responders'.
    """
    rng = np.random.default_rng(seed)
    wk12 = df[df["VisitName"] == "Week 12"].copy()
    if wk12.empty or wk12["TreatmentArm"].nunique() < 2:
        return pd.DataFrame(columns=["SubjectID","TreatmentArm","RECIST"])

    def draw_label(p):
        # responders split CR:PR ≈ 1:3 for variety
        if rng.random() < p:
            return "CR" if rng.random() < 0.25 else "PR"
        return "SD" if rng.random() < 0.5 else "PD"

    rows = []
    for _, r in wk12.iterrows():
        p = p_active if r["TreatmentArm"] == "Active" else p_placebo
        rows.append([r["SubjectID"], r["TreatmentArm"], draw_label(p)])
    return pd.DataFrame(rows, columns=["SubjectID","TreatmentArm","RECIST"])

def two_prop_ztest(x1, n1, x2, n2):
    """
    Simple two-proportion z-test (two-sided). Returns p-value.
    """
    p1 = x1 / max(n1, 1e-9)
    p2 = x2 / max(n2, 1e-9)
    p  = (x1 + x2) / max(n1 + n2, 1e-9)
    se = np.sqrt(p * (1 - p) * (1.0/n1 + 1.0/n2)) if n1 and n2 else np.nan
    if not np.isfinite(se) or se == 0:
        return np.nan
    z = (p1 - p2) / se
    return 2.0 * (1.0 - _phi(abs(z)))

# ======================== Charts ========================
def chart_line(df):
    try:
        if df is not None and {"SystolicBP","VisitName","TreatmentArm"}.issubset(df.columns):
            return alt.Chart(df).mark_line(point=True).encode(
                x="VisitName:N", y="SystolicBP:Q", color="TreatmentArm:N"
            ).properties(height=280)
    except Exception:
        return None
    return None

def chart_hist(df):
    try:
        if df is not None and "SystolicBP" in df.columns:
            return alt.Chart(df).mark_bar().encode(
                x=alt.X("SystolicBP:Q", bin=alt.Bin(maxbins=25)),
                y="count()"
            ).properties(height=200)
    except Exception:
        return None
    return None

# ======================== Export helpers ========================
def make_validation_md(report: dict):
    lines = []
    lines.append(f"# Validation Report — {datetime.utcnow().isoformat()}Z")
    lines.append(f"- Rows: **{report.get('rows','?')}**")
    if report.get("week12_effect") is not None:
        lines.append(f"- Week-12 effect (Active - Placebo): **{report['week12_effect']:.2f} mmHg**")
    lines.append(f"- Fever rows: **{report.get('fever_count',0)}**")
    lines.append("")
    lines.append("## Checks")
    for name, ok in report["checks"]:
        emoji = "✅" if bool(ok) else "⚠️"
        lines.append(f"- {emoji} {name}")
    return "\n".join(lines)

def make_dataset_card(df: pd.DataFrame, report: dict):
    lines = []
    lines.append("# Dataset Card — Vitals")
    lines.append("**Schema:** SubjectID, VisitName, TreatmentArm, SystolicBP, DiastolicBP, HeartRate, Temperature")
    lines.append("**Intended Use:** EDC/SDTM mock data for planning, analysis pipelines, and demos (no PHI).")
    lines.append("**Generation:** rules/LLM + auto-repair to enforce constraints.")
    if report.get("week12_effect") is not None:
        lines.append(f"**Key Effect:** Week-12 (Active - Placebo) = {report['week12_effect']:.2f} mmHg (target ≈ -5)")
    lines.append("**Limitations:** Not real patients; distributions simplified; do not use for clinical decisions.")
    return "\n".join(lines)

# ---------- NEW: CSR & RBQM doc makers ----------
def make_csr_draft_md(stats: dict, ae_df: pd.DataFrame|None, n_rows: int) -> str:
    pval = stats.get("p_value_two_sided")
    ptxt = f"{pval:.3g}" if pval==pval else "n/a"
    fatal = int((ae_df["AEOUT"]=="FATAL").sum()) if isinstance(ae_df, pd.DataFrame) and "AEOUT" in ae_df.columns else 0
    sr = int(((ae_df["AESER"]=="Y") & (ae_df["AEREL"]=="Y")).sum()) if isinstance(ae_df, pd.DataFrame) and set(["AESER","AEREL"]).issubset(ae_df.columns) else 0

    lines = []
    lines.append(f"# CSR Draft (Auto) — {datetime.utcnow().date().isoformat()}")
    lines.append("")
    lines.append("## 9. Efficacy — Primary Endpoint")
    lines.append("**Endpoint:** Systolic Blood Pressure at Week 12 (Active − Placebo).")
    lines.append(f"**Analysis set:** N≈{n_rows} rows of vitals across visits; Week-12 subsets: n(Active)={stats.get('n_active')}, n(Placebo)={stats.get('n_placebo')}.")
    lines.append(f"**Results:** mean(SBP)_Active={stats.get('mean_active'):.1f} mmHg; mean(SBP)_Placebo={stats.get('mean_placebo'):.1f} mmHg.")
    lines.append(f"**Effect:** {stats.get('diff_active_minus_placebo'):+.2f} mmHg (SE={stats.get('se'):.2f}); **p**={ptxt} (Welch t-test or normal approx).")
    lines.append("")
    lines.append("## 10. Safety")
    lines.append(f"Serious & related AEs: **{sr}**; Fatal outcomes: **{fatal}**.")
    lines.append("Common events included constitutional symptoms and laboratory abnormalities consistent with the therapeutic area. No unexpected safety signals were observed in this synthetic demonstration dataset.")
    lines.append("")
    lines.append("## 11. Data Handling & Quality")
    lines.append("- Edit checks enforced: value ranges, visit completeness, SubjectID regex, treatment-arm constancy, unique SubjectID+VisitName.")
    lines.append("- Auto-repair applied for mild violations (clipping ranges, enforcing fever HR link, Week-12 effect alignment).")
    lines.append("- Dataset validated post-repair; see `checks/validation_report.md`.")
    lines.append("")
    lines.append("> **Note:** Dataset is synthetic for development/demo only; not for clinical decision-making.")
    return "\n".join(lines)

def subject_to_site(subject_id: str, site_size:int=20) -> str:
    """
    Derive a pseudo SiteID from SubjectID RA001-### by bucketing every `site_size` subjects.
    """
    try:
        num = int(str(subject_id).split("-")[-1])
        idx = (num-1)//site_size + 1
        return f"S{idx:02d}"
    except Exception:
        return "S00"

def make_rbqm_summary_md(q_df: pd.DataFrame, vitals_df: pd.DataFrame, ae_df: pd.DataFrame|None,
                         thresholds: dict, site_size:int) -> tuple[str, pd.DataFrame]:
    # Overall counters
    total_rows = len(vitals_df) if isinstance(vitals_df, pd.DataFrame) else 0
    total_q = len(q_df) if isinstance(q_df, pd.DataFrame) else 0
    q_rate = (100.0*total_q/total_rows) if total_rows else 0.0

    # Buckets
    def count_check(prefix):
        if q_df is None or q_df.empty: return 0
        return int(q_df["CheckID"].astype(str).str.startswith(prefix).sum())
    out_of_range = sum(count_check(cid) for cid in ["VS001","VS002","VS003","VS004"])

    missing_visit_subjects = 0
    arm_change_subjects = 0
    duplicates = 0
    if isinstance(q_df, pd.DataFrame) and not q_df.empty:
        missing_visit_subjects = q_df.loc[q_df["CheckID"]=="VS011","SubjectID"].nunique()
        arm_change_subjects = q_df.loc[q_df["CheckID"]=="VS010","SubjectID"].nunique()
        duplicates = int((q_df["CheckID"]=="VS012").sum())

    # AE KRIs
    fatal = int((ae_df["AEOUT"]=="FATAL").sum()) if isinstance(ae_df, pd.DataFrame) and "AEOUT" in ae_df.columns else 0
    sr = int(((ae_df["AESER"]=="Y") & (ae_df["AEREL"]=="Y")).sum()) if isinstance(ae_df, pd.DataFrame) and set(["AESER","AEREL"]).issubset(ae_df.columns) else 0

    # Site roll-up
    v = vitals_df.copy()
    v["SiteID"] = v["SubjectID"].apply(lambda s: subject_to_site(s, site_size=site_size))
    if q_df is not None and not q_df.empty:
        q_df = q_df.copy()
        q_df["SiteID"] = q_df["SubjectID"].apply(lambda s: subject_to_site(s, site_size=site_size))
        site_q = q_df.groupby("SiteID").size().rename("queries").reset_index()
    else:
        site_q = pd.DataFrame(columns=["SiteID","queries"])
    site_rows = v.groupby("SiteID").size().rename("rows").reset_index()
    site_summary = site_rows.merge(site_q, on="SiteID", how="left").fillna({"queries":0})
    site_summary["queries_per_100"] = site_summary.apply(lambda r: (100.0*r["queries"]/r["rows"]) if r["rows"] else 0.0, axis=1)
    site_summary["QTL_flag"] = site_summary["queries_per_100"] > float(thresholds.get("q_rate_site", 6.0))

    # Markdown summary
    lines = []
    lines.append(f"# RBQM Summary — {datetime.utcnow().date().isoformat()}")
    lines.append("")
    lines.append("## Key Risk Indicators (KRIs)")
    lines.append(f"- Total edit queries: **{total_q}**  ({q_rate:.1f} per 100 rows)")
    lines.append(f"- Out-of-range values (VS001–VS004): **{out_of_range}**")
    lines.append(f"- Subjects missing required visits (VS011): **{missing_visit_subjects}**")
    lines.append(f"- Treatment arm changes (VS010): **{arm_change_subjects}**")
    lines.append(f"- Duplicate SubjectID+VisitName (VS012): **{duplicates}**")
    lines.append(f"- Serious+related AEs: **{sr}**   |   Fatal AEs: **{fatal}**")
    lines.append("")
    lines.append("## Quality Tolerance Limits (QTL) — Example thresholds")
    lines.append(f"- Site query rate > **{float(thresholds.get('q_rate_site',6.0)):.1f}** per 100 rows → Flag")
    lines.append(f"- Missing visits subjects > **{int(thresholds.get('missing_subj', 3))}** → Flag")
    lines.append(f"- Serious+related AEs > **{int(thresholds.get('serious_related', 5))}** → Flag")
    lines.append("")
    # Oncology notes (demo)
    lines.append("### Oncology QTL notes (demo)")
    lines.append("- Example: **Site rate of serious+related AEs > 3** → review")
    lines.append("- Example: Grade ≥3 neutropenia > 15% or ALT >3×ULN incidence > 10% → flag (if labs tracked).")
    lines.append("")
    over = site_summary[site_summary["QTL_flag"]]
    if not over.empty:
        lines.append("### Sites exceeding QTL (queries per 100 rows)")
        for _, r in over.sort_values("queries_per_100", ascending=False).iterrows():
            lines.append(f"- {r['SiteID']}: {r['queries_per_100']:.1f}")
    else:
        lines.append("No sites exceed the site-level QTL in this run.")
    lines.append("")
    lines.append("_Note: RBQM signals computed on synthetic demo data using YAML edit checks. For production, integrate with live EDC feeds and monitoring._")
    return "\n".join(lines), site_summary

def zip_export(vitals_df: pd.DataFrame, ae_df: pd.DataFrame|None, report: dict):
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("data/vitals_current.csv", (vitals_df if vitals_df is not None else pd.DataFrame()).to_csv(index=False))
        if ae_df is not None:
            z.writestr("data/ae.tsv", ae_df.to_csv(index=False, sep="\t"))
        for p in ["docs/PRD.md","docs/privacy.md","docs/SIV_log.md","docs/investigator_db.md","constraints.md","scope.md","README.md","LICENSE"]:
            fp = base / p
            if fp.exists():
                z.write(fp, arcname=p)
        z.writestr("checks/validation_report.md", make_validation_md(report))
        z.writestr("docs/dataset_card.md", make_dataset_card(vitals_df, report))
        # NEW: include generated helpers if present
        if st.session_state.get("csr_draft_md"):
            z.writestr("docs/csr_draft.md", st.session_state["csr_draft_md"])
        if st.session_state.get("rbqm_md"):
            z.writestr("docs/rbqm_summary.md", st.session_state["rbqm_md"])
    buffer.seek(0)
    return buffer

def badge(ok: bool):
    return ":green[PASS]" if ok else ":orange[Pending]"

def compute_rubric_status(report: dict):
    files_ok = all((base / p).exists() for p in [
        "README.md","LICENSE","docs/PRD.md","docs/privacy.md","docs/SIV_log.md","docs/investigator_db.md"
    ])
    validation_ok = all(bool(v) for _, v in report["checks"])
    availability_ok = files_ok
    packaging_ok = files_ok
    readiness_ok = validation_ok and files_ok
    try:
        scope_txt = (base / "scope.md").read_text().lower()
        relevant_terms = ["rheumatoid", "oncology", "cancer", "immunology", "ophthalm", "hematology"]
        relevance_ok = any(t in scope_txt for t in relevant_terms)
    except Exception:
        relevance_ok = False
    design_ok = True
    return {
        "Utility": validation_ok,
        "Design": design_ok,
        "Relevance": relevance_ok,
        "Availability": availability_ok,
        "Packaging": packaging_ok,
        "Readiness": readiness_ok
    }

# ======================== Rules-based generator ========================
def generate_vitals(n_per_arm=50, target_effect=-5.0, seed=42):
    rng = np.random.default_rng(seed)
    visits = ["Screening", "Day 1", "Week 4", "Week 12"]
    arms = (["Active"] * n_per_arm) + (["Placebo"] * n_per_arm)
    subs = [f"RA001-{i:03d}" for i in range(1, 2 * n_per_arm + 1)]

    rows = []
    for sid, arm in zip(subs, arms):
        base_val = rng.normal(130, 10)
        for v in visits:
            sbp = rng.normal(base_val, 6)
            if v == "Week 12" and arm == "Active":
                sbp += target_effect  # negative lowers Active
            dbp = rng.normal(80, 8)
            hr = int(rng.integers(60, 101))
            temp = rng.normal(36.8, 0.3)
            rows.append([
                sid, v, arm,
                int(np.clip(round(sbp), 95, 200)),
                int(np.clip(round(dbp), 55, 130)),
                int(np.clip(hr, 50, 120)),
                float(np.clip(temp, 35.0, 40.0)),
            ])

    df = pd.DataFrame(rows, columns=[
        "SubjectID","VisitName","TreatmentArm","SystolicBP","DiastolicBP","HeartRate","Temperature"
    ])

    # Add 1–2 fever rows w/ HR ≥ 67
    k = int(rng.integers(1, 3))
    idx = rng.choice(df.index, size=k, replace=False)
    df.loc[idx, "Temperature"] = rng.uniform(38.1, 38.8, size=k)
    df.loc[idx, "HeartRate"] = np.maximum(df.loc[idx, "HeartRate"], 67)

    # Snap Week-12 effect precisely
    df["SystolicBP"] = pd.to_numeric(df["SystolicBP"], errors="coerce")
    wk12 = df["VisitName"] == "Week 12"
    means = df.loc[wk12].groupby("TreatmentArm")["SystolicBP"].mean().to_dict()
    if "Active" in means and "Placebo" in means:
        current = means["Active"] - means["Placebo"]
        adjust = target_effect - current
        mask = wk12 & (df["TreatmentArm"] == "Active")
        df.loc[mask, "SystolicBP"] = (df.loc[mask, "SystolicBP"] + adjust).round().astype(int).clip(95, 200)
    return df

# ======================== LLM generator (two-pass, user-prompt aware) ========================
def _openai_chat(prompt: str, api_key: str, model: str = "gpt-4o-mini") -> str:
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError("OpenAI SDK not installed. `pip install openai`") from e
    if not api_key:
        raise RuntimeError("Missing OpenAI API key.")
    client = OpenAI(api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role":"user","content":prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content

def call_llm(prompt: str, provider: str = "openai", api_key: str = None, model: str = "gpt-4o-mini") -> str:
    if provider == "openai":
        return _openai_chat(prompt, api_key=api_key or os.environ.get("OPENAI_API_KEY"), model=model)
    raise RuntimeError(f"LLM provider '{provider}' not supported in this demo.")

LLM_SYSTEM_PREFIX = """You are a meticulous biostatistician. You MUST obey the following output rules:
1) Output ONLY a single CSV code block (markdown fenced), nothing else.
2) Include EXACT headers: SubjectID,VisitName,TreatmentArm,SystolicBP,DiastolicBP,HeartRate,Temperature
3) Do NOT add commentary, units in cells, or extra columns.
"""

DEFAULT_CSV_PROMPT_TEMPLATE = """Generate a VITALS CSV for a Phase 3 {indication} trial.
Arms: Active vs Placebo. Subjects per arm: {n_per_arm}.
Visits: Screening, Day 1, Week 4, Week 12.

Constraints:
- SystolicBP ~ N(130,10), clamp [95,200], integers
- DiastolicBP ~ N(80,8), clamp [55,130], integers
- HeartRate in [60,100], integers
- Temperature ~ N(36.8,0.3); include 1–2 rows with Temp > 38.0°C; for those rows, HeartRate >= 67
- Week 12 treatment effect: mean(SBP, Active) - mean(SBP, Placebo) ≈ {target_effect} mmHg (acceptable range -7..-3 if target is -5)
"""

def build_llm_prompt(indication, n_per_arm, target_effect, prompt_template=None, extra_instructions=""):
    tpl = prompt_template or DEFAULT_CSV_PROMPT_TEMPLATE
    body = tpl.format(indication=indication, n_per_arm=n_per_arm, target_effect=target_effect)
    if extra_instructions:
        body += "\n\nAdditional instructions (must still obey schema & CSV-only):\n" + extra_instructions.strip()
    body += "\n\nOutput: ONLY a single CSV code block with headers and no prose."
    return LLM_SYSTEM_PREFIX + "\n\n" + body

def extract_csv_block(text: str) -> str:
    m = re.search(r"```(?:csv)?\s*(.*?)```", text, re.S|re.I)
    return m.group(1).strip() if m else text.strip()

def generate_vitals_llm(indication="Solid Tumor (Immuno-Oncology)", n_per_arm=50, target_effect=-5.0,
                        api_key=None, model="gpt-4o-mini",
                        prompt_template=None, extra_instructions=""):
    prompt = build_llm_prompt(indication, n_per_arm, target_effect, prompt_template, extra_instructions)
    content = call_llm(prompt, api_key=api_key, model=model)
    csv_text = extract_csv_block(content)
    df = pd.read_csv(StringIO(csv_text))
    return df, prompt

def llm_generate_with_repair(indication, n_per_arm, target_effect,
                             api_key=None, model="gpt-4o-mini",
                             prompt_template=None, extra_instructions="",
                             max_iters=2):
    df, used_prompt = generate_vitals_llm(indication, n_per_arm, target_effect, api_key, model,
                                          prompt_template, extra_instructions)
    rep = validate_vitals(df)
    for _ in range(max_iters):
        if all(bool(v) for _, v in rep["checks"]):
            break
        fail_notes = [name for name, ok in rep["checks"] if not bool(ok)]
        fb = f"\nRegenerate. The following checks failed: {fail_notes}. Keep schema EXACT. Keep N per arm {n_per_arm}. Target effect {target_effect}."
        content = call_llm(used_prompt + fb, api_key=api_key, model=model)
        df = pd.read_csv(StringIO(extract_csv_block(content)))
        rep = validate_vitals(df)
    return df, rep, used_prompt

# ======================== YAML Rule Studio + Edit Check engine + Noise ========================
DEFAULT_RULES_YAML = """
rules:
  - id: VS001
    severity: Major
    type: range
    field: SystolicBP
    min: 95
    max: 200
    message: "SystolicBP out of [95,200] mmHg"

  - id: VS002
    severity: Major
    type: range
    field: DiastolicBP
    min: 55
    max: 130
    message: "DiastolicBP out of [55,130] mmHg"

  - id: VS003
    severity: Major
    type: range
    field: HeartRate
    min: 50
    max: 120
    message: "HeartRate out of [50,120] bpm"

  - id: VS004
    severity: Major
    type: range
    field: Temperature
    min: 35.0
    max: 40.0
    message: "Temperature out of [35.0,40.0] °C (check °F vs °C)"

  - id: VS005
    severity: Major
    type: diff_at_least
    larger: SystolicBP
    smaller: DiastolicBP
    delta: 5
    message: "SystolicBP should exceed DiastolicBP by ≥5 mmHg"

  - id: VS007
    severity: Major
    type: allowed_values
    field: VisitName
    values: ["Screening","Day 1","Week 4","Week 12"]
    message: "VisitName not allowed"

  - id: VS008
    severity: Major
    type: allowed_values
    field: TreatmentArm
    values: ["Active","Placebo"]
    message: "TreatmentArm must be Active or Placebo"

  - id: VS009
    severity: Minor
    type: regex
    field: SubjectID
    pattern: '^RA\\d{3}-\\d{3}$'
    message: "SubjectID format should be RA###-###"

  - id: VS010
    severity: Critical
    type: constant_within_subject
    field: TreatmentArm
    message: "TreatmentArm changes across visits"

  - id: VS011
    severity: Major
    type: required_visits
    visits: ["Screening","Day 1","Week 4","Week 12"]
    message: "Missing required visits"

  - id: VS012
    severity: Major
    type: unique_combo
    fields: ["SubjectID","VisitName"]
    message: "Duplicate SubjectID+VisitName row"

  # --- Oncology examples (commented; enable if you add these columns) ---
  # - id: ONC001
  #   severity: Major
  #   type: allowed_values
  #   field: RECIST
  #   values: ["CR","PR","SD","PD"]
  #   message: "RECIST must be CR/PR/SD/PD"
  #
  # - id: ONC002
  #   severity: Major
  #   type: range
  #   field: ANC
  #   min: 0.0
  #   max: 10.0
  #   message: "ANC out of [0,10] ×10^9/L"
  #
  # - id: ONC003
  #   severity: Critical
  #   type: range
  #   field: ALT
  #   min: 0
  #   max: 500
  #   message: "ALT suspiciously high/low; check units"
"""

def load_rules_yaml():
    fp = base / "docs" / "edit_checks.yaml"
    if fp.exists():
        try:
            return fp.read_text(encoding="utf-8")
        except Exception:
            pass
    return DEFAULT_RULES_YAML

def run_edit_checks_yaml(df: pd.DataFrame, rules_yaml: str) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["CheckID","Severity","Message","SubjectID","VisitName","Field","Value"])
    if not HAS_YAML:
        raise RuntimeError("pyyaml not installed. `pip install pyyaml` to use Rule Studio.")
    spec = yaml.safe_load(rules_yaml) or {}
    rules = spec.get("rules", [])
    queries = []
    def add_q(rid, sev, msg, subj, visit, field, value):
        queries.append({"CheckID": rid, "Severity": sev, "Message": msg,
                        "SubjectID": subj, "VisitName": visit, "Field": field, "Value": value})
    per_subj = df.groupby("SubjectID")
    for rule in rules:
        t = rule.get("type"); rid = rule.get("id","RULE"); sev = rule.get("severity","Major"); msg = rule.get("message","")
        if t == "range":
            f, lo, hi = rule["field"], rule["min"], rule["max"]
            x = pd.to_numeric(df[f], errors="coerce")
            mask = ~x.between(lo, hi)
            for _, r in df[mask].iterrows():
                add_q(rid, sev, msg, r.SubjectID, r.VisitName, f, r[f])
        elif t == "diff_at_least":
            a, b, d = rule["larger"], rule["smaller"], float(rule["delta"])
            xa = pd.to_numeric(df[a], errors="coerce")
            xb = pd.to_numeric(df[b], errors="coerce")
            mask = (xa < xb + d)
            for _, r in df[mask].iterrows():
                add_q(rid, sev, msg, r.SubjectID, r.VisitName, f"{a}/{b}", f"{r[a]}/{r[b]}")
        elif t == "allowed_values":
            f, vals = rule["field"], set(rule["values"])
            mask = ~df[f].isin(vals)
            for _, r in df[mask].iterrows():
                add_q(rid, sev, msg, r.SubjectID, r.VisitName, f, r[f])
        elif t == "regex":
            import re as _re
            f, pat = rule["field"], _re.compile(rule["pattern"])
            mask = ~df[f].astype(str).str.match(pat)
            for _, r in df[mask].iterrows():
                add_q(rid, sev, msg, r.SubjectID, r.VisitName, f, r[f])
        elif t == "constant_within_subject":
            f = rule["field"]
            bad = per_subj[f].nunique()
            bad = bad[bad > 1].index
            for subj in bad:
                add_q(rid, sev, msg, subj, "", f, "")
        elif t == "required_visits":
            visits = set(rule["visits"])
            seen = per_subj["VisitName"].apply(set)
            for subj, s in seen.items():
                missing = sorted(list(visits - s))
                if missing:
                    add_q(rid, sev, f"{msg}: {', '.join(missing)}", subj, "", "VisitName", "")
        elif t == "unique_combo":
            fields = rule["fields"]
            dup_mask = df.duplicated(subset=fields, keep=False)
            for _, r in df[dup_mask].iterrows():
                add_q(rid, sev, msg, r.SubjectID, r.VisitName, "+".join(fields), "")
    return pd.DataFrame(queries)

def simulate_entry_noise(df: pd.DataFrame, typo_rate=0.02, temp_unit_flip_rate=0.01, seed=123):
    rng = np.random.default_rng(seed)
    out = df.copy()
    for col in ["SystolicBP","DiastolicBP","HeartRate"]:
        mask = rng.random(len(out)) < float(typo_rate)
        jitter = np.where(rng.random(len(out)) < 0.5, 1, -1)
        out.loc[mask, col] = pd.to_numeric(out.loc[mask, col], errors="coerce").fillna(0).astype(int) + jitter[mask]
    for col in ["SystolicBP","DiastolicBP"]:
        mask = rng.random(len(out)) < float(typo_rate/2.0)
        scale = np.where(rng.random(len(out)) < 0.5, 1.10, 0.90)
        out.loc[mask, col] = np.rint(pd.to_numeric(out.loc[mask, col], errors="coerce").fillna(0) * scale[mask]).astype(int)
    if temp_unit_flip_rate > 0:
        mask = rng.random(len(out)) < float(temp_unit_flip_rate)
        out.loc[mask, "Temperature"] = pd.to_numeric(out.loc[mask, "Temperature"], errors="coerce").fillna(36.8) * 9.0/5.0 + 32.0  # C→F mis-entry
    return out

# ======================== Oncology AE preset + SDTM VS export ========================
def generate_oncology_ae(n_subjects=30, seed=7):
    rng = np.random.default_rng(seed)
    subjects = [f"ONC{idx:03d}" for idx in range(1, n_subjects+1)]
    terms = [
        ("Neutropenia","Blood and lymphatic system disorders"),
        ("Nausea","Gastrointestinal disorders"),
        ("Anemia","Blood and lymphatic system disorders"),
        ("Fatigue","General disorders and administration site conditions"),
        ("Elevated ALT","Hepatobiliary disorders"),
    ]
    rows=[]
    # Guarantee 2 serious+related and 1 fatal
    rows.append([rng.choice(subjects),"Myelosuppression","Blood and lymphatic system disorders","Y","Y","ONGOING"])
    rows.append([rng.choice(subjects),"Hepatic failure","Hepatobiliary disorders","Y","Y","FATAL"])
    for _ in range(max(20, n_subjects)):
        subj = rng.choice(subjects)
        term, bod = terms[rng.integers(0, len(terms))]
        ser = "Y" if term in ("Neutropenia","Anemia") and rng.random()<0.2 else "N"
        rel = "Y" if rng.random()<0.6 else "N"
        out = "RESOLVED" if rng.random()<0.8 else "ONGOING"
        rows.append([subj, term, bod, ser, rel, out])
    return pd.DataFrame(rows, columns=["USUBJID","AETERM","AEBODSYS","AESER","AEREL","AEOUT"])

def export_sdtm_vs(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty: return pd.DataFrame()
    rows=[]
    for _, r in df.iterrows():
        usubjid = str(r["SubjectID"]).replace("RA001","RASTUDY")
        for src, code, unit in [("SystolicBP","SYSBP","mmHg"),("DiastolicBP","DIABP","mmHg"),("HeartRate","HR","bpm"),("Temperature","TEMP","C")]:
            rows.append({"STUDYID":"RASTUDY","USUBJID":usubjid,"VISIT":r["VisitName"],
                         "VSTESTCD":code,"VSORRES":r[src],"VSORRESU":unit})
    return pd.DataFrame(rows, columns=["STUDYID","USUBJID","VISIT","VSTESTCD","VSORRES","VSORRESU"])

# ======================== Sidebar / Nav ========================
st.sidebar.title("SynthTrial Studio")
page = st.sidebar.radio(
    "Navigate",
    ["Home", "Generate / Load", "Validate & Repair", "What-If Simulator", "Edit Checks", "RBQM Dashboard", "Investigator DB", "SIV Log", "Judge Mode", "About / Privacy"]
)

# ======================== Pages ========================
if page == "Home":
    st.title("SynthTrial Studio")
    st.caption("Cal Hacks 12 — Regeneron Tech Prize")
    if HAS_TORCH:
        st.caption(f"PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    else:
        st.caption("PyTorch not available; Diffusion tab will be disabled.")

    colL, colR = st.columns([1.1, 1])
    with colL:
        st.subheader("Clinical bottlenecks we address")
        st.markdown("""
- ✅ **Synthetic EDC** under clinical constraints (schema-locked CSV)  
- ✅ **Edit-Check Simulator** with YAML rules (EDC-style queries)  
- ✅ **Auto-repair** to enforce ranges, fever logic, Week-12 effect  
- ✅ **What-If efficacy** slider with stats tiles (means, effect, p-value)  
- ✅ **TMF helpers** (SIV log & Investigator DB)  
- ✅ **RBQM** KRIs/QTLs and site risk roll-ups  
- ✅ **CSR Draft** generator from validation stats  
**Default demo preset: Solid Tumor (Immuno-Oncology) with oncology AEs & ORR (RECIST) helper.**
        """)
        st.info("All data here is **synthetic-only**. Uploads are blocked if PHI is detected.")
    with colR:
        st.subheader("Quick start")
        st.markdown("1) Generate/Load → 2) Edit Checks → 3) Validate/Repair (+ CSR) → 4) What-If → 5) RBQM → 6) Export ZIP")
        st.success("Tip: Deploy to Streamlit Cloud and put the link in your README for judges.")

elif page == "Generate / Load":
    st.header("Generate / Load Data")
    confirm = st.checkbox("I confirm any uploaded file is synthetic or fully de-identified (no PHI).", key="confirm_synth")

    tabs = st.tabs([
        "Rules (built-in)",
        "LLM (constraint-aware)",
        "Generative (model)",
        "Diffusion (prototype)"
    ])

    # -------- Tab 0: Rules --------
    with tabs[0]:
        c1, c2, c3 = st.columns(3)
        with c1:
            n_per_arm = st.number_input("Subjects per arm", 5, 500, 50, step=5, key="rules_n_per_arm")
        with c2:
            target_eff = st.slider("Week-12 effect (Active - Placebo, mmHg)", -10.0, 2.0, -5.0, 0.5, key="rules_week12_effect")
        with c3:
            seed = st.number_input("Seed", 0, 999999, 42, step=1, key="rules_seed")
        if st.button("Generate Vitals (rules)", key="btn_rules_generate"):
            gen = generate_vitals(int(n_per_arm), float(target_eff), int(seed))
            st.session_state["vitals_df"] = gen
            st.success(f"Generated {len(gen)} vitals rows.")
            show_df(gen.head(20))

    # -------- Tab 1: LLM --------
    with tabs[1]:
        st.info("Uses your LLM API (OpenAI example). Set key & model below.")
        col1, col2, col3 = st.columns(3)
        with col1:
            llm_n = st.number_input("Subjects per arm", 5, 500, 50, 5, key="llm_n_per_arm")
        with col2:
            llm_target = st.slider("Week-12 effect", -10.0, 2.0, -5.0, 0.5, key="llm_week12_effect")
        with col3:
            indication = st.text_input("Indication", "Solid Tumor (Immuno-Oncology)", key="llm_indication")

        col4, col5 = st.columns(2)
        with col4:
            llm_model = st.text_input("LLM model", "gpt-4o-mini", key="llm_model")
        with col5:
            llm_key = st.text_input("OpenAI API key (not stored)", type="password", key="llm_api_key")

        st.markdown("**Custom prompt (optional)** — edit the template. Use placeholders: `{indication}`, `{n_per_arm}`, `{target_effect}`.")
        use_custom = st.checkbox("Use custom prompt template", value=False, key="llm_use_custom")
        custom_tpl = None
        if use_custom:
            custom_tpl = st.text_area(
                "Prompt template",
                value=DEFAULT_CSV_PROMPT_TEMPLATE,
                height=220,
                key="llm_custom_tpl"
            )
        extra = st.text_area("Additional instructions (optional)", placeholder="e.g., Slightly higher HR at Week 4; 5% missing Week 4 temperature.", key="llm_extra")

        if st.button("Generate via LLM", key="btn_llm_generate"):
            try:
                df_llm, rep, preview_prompt = llm_generate_with_repair(
                    indication, int(llm_n), float(llm_target),
                    api_key=llm_key or os.environ.get("OPENAI_API_KEY"), model=llm_model,
                    prompt_template=custom_tpl, extra_instructions=extra, max_iters=2
                )
                st.session_state["vitals_df"] = df_llm
                st.success("Generated with LLM and validated.")
                with st.expander("Prompt preview used (exact):", expanded=False):
                    st.code(preview_prompt)
                show_df(pd.DataFrame(rep["checks"], columns=["check","pass"]))
                show_df(df_llm.head(20))
            except Exception as e:
                st.error(f"LLM generation unavailable or failed: {e}")
                st.info("Install `pip install openai`, set an API key, or use the Rules tab.")

    # -------- Tab 2: Generative (MVN) --------
    with tabs[2]:
        st.info("Learns mean/covariance per Visit×Arm from pilot or current data, then samples new rows (no Torch).")
        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            gen_n = st.number_input("Subjects per arm", 5, 500, 50, 5, key="gen_n_per_arm")
        with cc2:
            gen_eff = st.slider("Week-12 effect (Active - Placebo, mmHg)", -10.0, 2.0, -5.0, 0.5, key="gen_week12_effect")
        with cc3:
            gen_seed = st.number_input("Seed", 0, 999999, 123, 1, key="gen_seed")

        train_source = st.radio("Training data", ["pilot", "current (if loaded)"], horizontal=True, key="gen_train_source")

        if st.button("Generate Vitals (generative model)", key="btn_gen_mvn"):
            cur = st.session_state.get("vitals_df")
            src = "current" if train_source.startswith("current") else "pilot"
            df_gen = generate_vitals_mvn(int(gen_n), float(gen_eff), int(gen_seed), train_source=src, current_df=cur)
            st.session_state["vitals_df"] = df_gen
            rep = validate_vitals(df_gen)
            st.success(f"Generated {len(df_gen)} vitals rows with generative model.")
            show_df(pd.DataFrame(rep["checks"], columns=["check","pass"]))
            show_df(df_gen.head(20))

        # Optional: quick download
        if st.session_state.get("vitals_df") is not None:
            st.download_button("⬇️ Download current vitals CSV",
                            st.session_state["vitals_df"].to_csv(index=False).encode("utf-8"),
                            file_name="vitals_current.csv", mime="text/csv",
                            key="dl_vitals_gen_model")

   

    # ---------- (Outside all tabs) Upload & previews ----------
    st.subheader("Vitals CSV")
    up_vitals = st.file_uploader(
        "Upload vitals CSV (SubjectID,VisitName,TreatmentArm,SystolicBP,DiastolicBP,HeartRate,Temperature)",
        type=["csv"],
        key="upload_vitals"
    )
    st.caption("Privacy: files are processed in-session only; no server-side storage. Synthetic-only; PHI lint blocks common identifiers.")
    if up_vitals:
        if not confirm and SYNTHETIC_ONLY:
            st.warning("Please check the confirmation box to proceed.")
        else:
            try:
                df_v = pd.read_csv(up_vitals)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
                df_v = None
            if df_v is not None and df_v.shape[1] > 0:
                ok, findings = lint_for_phi(df_v) if SYNTHETIC_ONLY else (True, [])
                if not ok:
                    st.error("Upload blocked (possible PHI detected): " + "; ".join(findings))
                else:
                    st.session_state["vitals_df"] = df_v
                    st.success(f"Loaded {len(df_v)} rows (synthetic/de-identified).")
            else:
                st.warning("The uploaded file parsed to 0 columns. Check delimiter/format.")
    elif st.button("Use pilot vitals", key="btn_use_pilot_vitals"):
        st.session_state["vitals_df"] = load_pilot_vitals()

    df = st.session_state.get("vitals_df")
    if df is not None:
        show_df(df)
        line = chart_line(df); hist = chart_hist(df)
        if line is not None: st.altair_chart(line, use_container_width=True)
        if hist is not None: st.altair_chart(hist, use_container_width=True)
        st.download_button("⬇️ Download current vitals CSV",
                        df.to_csv(index=False).encode("utf-8"),
                        file_name="vitals_current.csv", mime="text/csv",
                        key="dl_vitals_genload")

    st.subheader("SDTM AE (TSV)")
    up_ae = st.file_uploader(
        "Upload AE TSV (USUBJID AETERM AEBODSYS AESER AEREL AEOUT)",
        type=["tsv"],
        key="upload_ae"
    )
    st.caption("Privacy: files are processed in-session only; no server-side storage. Synthetic-only; PHI lint blocks common identifiers.")
    if up_ae:
        if not confirm and SYNTHETIC_ONLY:
            st.warning("Please check the confirmation box to proceed.")
        else:
            try:
                df_ae = pd.read_csv(up_ae, sep="\t")
            except Exception as e:
                st.error(f"Could not read TSV: {e}")
                df_ae = None
            if df_ae is not None and df_ae.shape[1] > 0:
                ok, findings = lint_for_phi(df_ae) if SYNTHETIC_ONLY else (True, [])
                if not ok:
                    st.error("Upload blocked (possible PHI detected): " + "; ".join(findings))
                else:
                    st.session_state["ae_df"] = df_ae
                    st.success(f"Loaded {len(df_ae)} AE rows (synthetic/de-identified).")
            else:
                st.warning("The uploaded file parsed to 0 columns. Check delimiter/format.")
    cols_ae = st.columns(2)
    with cols_ae[0]:
        if st.button("Use pilot AE", key="btn_use_pilot_ae"):
            st.session_state["ae_df"] = load_pilot_ae()
    with cols_ae[1]:
        if st.button("Use oncology AE preset", key="btn_onc_ae"):
            st.session_state["ae_df"] = generate_oncology_ae()
            st.success("Loaded oncology AE preset (with serious/related and fatal examples).")

    ae_df = st.session_state.get("ae_df")
    if ae_df is not None:
        show_df(ae_df)
        st.write("Counts by seriousness/relatedness/outcome")
        show_df(ae_df.groupby(["AESER","AEREL","AEOUT"]).size().reset_index(name="n"))
    else:
        st.info("No AE data loaded yet. Upload a TSV or click **Use pilot AE** / **Use oncology AE preset**.")

elif page == "Validate & Repair":
    st.header("Validate & Repair — Vitals")
    df = st.session_state.get("vitals_df")
    if df is None:
        st.info("Loading pilot vitals for you.")
        df = load_pilot_vitals()
        st.session_state["vitals_df"] = df

    report = validate_vitals(df)
    st.subheader("Validation Results")
    show_df(pd.DataFrame(report["checks"], columns=["check", "pass"]))
    if report.get("week12_effect") is not None:
        st.write(f"Week-12 effect (Active - Placebo): **{report['week12_effect']:.2f} mmHg**")
    all_ok = all(bool(v) for _, v in report["checks"])
    if all_ok:
        st.success("All checks passed ✅")
    else:
        st.warning("Some checks failed. Use Auto-Repair.")

    if st.button("Auto-Repair", key="btn_auto_repair"):
        repaired = auto_repair_vitals(df)
        st.session_state["vitals_df"] = repaired
        new_report = validate_vitals(repaired)
        st.write("Re-validated after repair:")
        show_df(pd.DataFrame(new_report["checks"], columns=["check", "pass"]))
        if new_report.get("week12_effect") is not None:
            st.write(f"Week-12 effect (Active - Placebo): **{new_report['week12_effect']:.2f} mmHg**")
        if all(bool(v) for _, v in new_report["checks"]):
            st.success("All checks passed after repair ✅")
        else:
            st.warning("Some checks still failing; consider re-generating Week-12 or fever rows.")
        show_df(repaired)

    st.markdown('---')
    st.subheader("Power / Stats helper (Week-12, Systolic BP)")
    wk12 = df[df["VisitName"] == "Week 12"].copy()
    stats = None
    if wk12.empty or wk12["TreatmentArm"].nunique() < 2:
        st.warning("Need Week-12 data for both arms to compute stats.")
    else:
        # Robust numeric coercion
        a = pd.to_numeric(wk12[wk12["TreatmentArm"] == "Active"]["SystolicBP"], errors="coerce").dropna().to_numpy()
        p = pd.to_numeric(wk12[wk12["TreatmentArm"] == "Placebo"]["SystolicBP"], errors="coerce").dropna().to_numpy()
        stats = quick_ttest_active_minus_placebo(a, p)

        m1, m2 = stats["mean_active"], stats["mean_placebo"]
        diff, se, pval = stats["diff_active_minus_placebo"], stats["se"], stats["p_value_two_sided"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Week-12 mean SBP (Active)", f"{m1:.1f} mmHg", help=f"n={stats['n_active']}, sd={stats['sd_active']:.1f}")
        c2.metric("Week-12 mean SBP (Placebo)", f"{m2:.1f} mmHg", help=f"n={stats['n_placebo']}, sd={stats['sd_placebo']:.1f}")
        c3.metric("Effect (Active − Placebo)", f"{diff:+.2f} mmHg", help=f"SE={se:.2f}")
        c4.metric("p-value (rough)", f"{pval:.3g}", help="Welch t-test if SciPy; else normal approx.")

        # Optional: Cohen's d
        if stats['n_active']>1 and stats['n_placebo']>1 and np.isfinite(stats['sd_active']) and np.isfinite(stats['sd_placebo']):
            pooled_sd = np.sqrt(((stats['sd_active']**2)*(stats['n_active']-1) + (stats['sd_placebo']**2)*(stats['n_placebo']-1)) / (stats['n_active']+stats['n_placebo']-2))
            if np.isfinite(pooled_sd) and pooled_sd>0:
                d = (m1 - m2) / pooled_sd
                st.metric("Effect size (Cohen’s d)", f"{d:+.2f}")

    # Oncology ORR (RECIST) helper
    with st.expander("Oncology: ORR (RECIST) at Week 12", expanded=False):
        recist_df = simulate_recist_from_vitals(df)  # defaults: Active~35%, Placebo~20%
        if recist_df.empty:
            st.info("Need Week-12 rows for both arms to compute ORR.")
        else:
            recist_df["is_resp"] = recist_df["RECIST"].isin(["CR","PR"])
            grp = recist_df.groupby("TreatmentArm")["is_resp"].agg(["sum","count"]).rename(columns={"sum":"responders","count":"n"})
            a_resp = int(grp.loc["Active","responders"]) if "Active" in grp.index else 0
            a_n    = int(grp.loc["Active","n"])          if "Active" in grp.index else 0
            p_resp = int(grp.loc["Placebo","responders"]) if "Placebo" in grp.index else 0
            p_n    = int(grp.loc["Placebo","n"])          if "Placebo" in grp.index else 0
            pval_or = two_prop_ztest(a_resp, a_n, p_resp, p_n)

            c1, c2, c3 = st.columns(3)
            c1.metric("ORR Active", f"{(a_resp/max(a_n,1))*100:.1f}%", help=f"{a_resp}/{a_n} responders (CR/PR)")
            c2.metric("ORR Placebo", f"{(p_resp/max(p_n,1))*100:.1f}%", help=f"{p_resp}/{p_n} responders (CR/PR)")
            c3.metric("Δ ORR (A–P)", f"{((a_resp/max(a_n,1)) - (p_resp/max(p_n,1)))*100:+.1f} pp", help=f"p≈{pval_or:.3g}" if np.isfinite(pval_or) else "p=n/a")
            show_df(recist_df.head(20))

    # Distribution comparison vs pilot (KS & QQ)
    with st.expander("Distribution comparison vs pilot (KS & QQ)"):
        pilot = load_pilot_vitals()

        def to_num_vals(series):
            return pd.to_numeric(series, errors="coerce").dropna().to_numpy()

        ks_rows = []
        for v in ["Screening","Day 1","Week 4","Week 12"]:
            for a_arm in ["Active","Placebo"]:
                cur_vals = to_num_vals(df[(df["VisitName"]==v) & (df["TreatmentArm"]==a_arm)]["SystolicBP"])
                baseline_arr = to_num_vals(pilot[(pilot["VisitName"]==v) & (pilot["TreatmentArm"]==a_arm)]["SystolicBP"])
                dks = ks_distance(cur_vals, baseline_arr)
                ks_rows.append([v, a_arm, dks])
        ksdf = pd.DataFrame(ks_rows, columns=["Visit","Arm","KS_distance"]).sort_values(["Visit","Arm"])
        st.write("Lower KS is better (0 = identical ECDFs).")
        show_df(ksdf)

        try:
            vsel = st.selectbox("QQ plot visit", ["Screening","Day 1","Week 4","Week 12"], key="qq_visit")
            asel = st.selectbox("QQ plot arm", ["Active","Placebo"], key="qq_arm")
            cur_vals = to_num_vals(df[(df["VisitName"]==vsel) & (df["TreatmentArm"]==asel)]["SystolicBP"])
            baseline_arr = to_num_vals(pilot[(pilot["VisitName"]==vsel) & (pilot["TreatmentArm"]==asel)]["SystolicBP"])
            n = min(len(cur_vals), len(baseline_arr))
            if n >= 5:
                qq = pd.DataFrame({"baseline": baseline_arr[:n], "current": cur_vals[:n]})
                chart = alt.Chart(qq).mark_point().encode(x="baseline:Q", y="current:Q").properties(height=240)
                st.altair_chart(chart, use_container_width=True)
            else:
                st.info("Not enough rows for QQ plot at this block.")
        except Exception:
            pass

    # NEW: CSR Draft Helper
    st.markdown('---')
    st.subheader("CSR Draft Helper")
    if stats is None:
        st.info("Generate stats above first (need Week-12 data for both arms).")
    else:
        sec_opts = st.multiselect(
            "Include sections",
            ["Efficacy - Primary Endpoint", "Safety - Adverse Events", "Data Handling & Edit Checks"],
            default=["Efficacy - Primary Endpoint", "Safety - Adverse Events", "Data Handling & Edit Checks"],
            key="csr_sections"
        )
        if st.button("Generate CSR Draft (Markdown)", key="btn_csr_gen"):
            ae_df = st.session_state.get("ae_df")
            md = make_csr_draft_md(stats, ae_df, len(df))
            # lightweight section filter
            if "Safety - Adverse Events" not in sec_opts:
                md = re.sub(r"## 10\. Safety[\s\S]*?(?=\n##|\Z)", "", md, flags=re.M)
            if "Data Handling & Quality" not in " ".join(sec_opts):
                md = re.sub(r"## 11\. Data Handling & Quality[\s\S]*?(?=\n##|\Z)", "", md, flags=re.M)
            st.session_state["csr_draft_md"] = md
            st.success("CSR draft generated.")
        if st.session_state.get("csr_draft_md"):
            st.text_area("CSR Draft (editable)", value=st.session_state["csr_draft_md"], height=380, key="csr_draft_editor")
            st.download_button("⬇️ Download CSR Draft (md)",
                               st.session_state["csr_draft_md"].encode("utf-8"),
                               file_name="csr_draft.md", mime="text/markdown",
                               key="btn_dl_csr_md")

    # Additional export (SDTM VS)
    vs = export_sdtm_vs(st.session_state.get("vitals_df"))
    if not vs.empty:
        st.download_button("⬇️ Download SDTM VS (TSV)",
                           vs.to_csv(index=False, sep="\t").encode("utf-8"),
                           file_name="sdtm_vs.tsv", mime="text/tab-separated-values",
                           key="btn_dl_sdtm_vs")

    # Existing ZIP export
    st.subheader("Export")
    buffer = zip_export(st.session_state.get("vitals_df"), st.session_state.get("ae_df"), report)
    st.download_button("⬇️ Download Submission ZIP", buffer.getvalue(),
                       file_name="synthtrial_submission.zip", mime="application/zip", key="btn_download_zip")

elif page == "What-If Simulator":
    st.header("What-If Simulator — Tune Week-12 Effect")
    df = st.session_state.get("vitals_df")
    if df is None:
        st.info("Loading pilot vitals for you.")
        df = load_pilot_vitals()
        st.session_state["vitals_df"] = df

    current_report = validate_vitals(df)
    current_eff = current_report.get("week12_effect")
    if current_eff is not None:
        st.write(f"Current Week-12 effect (Active - Placebo): **{current_eff:.2f} mmHg**")
    else:
        st.write("Week-12 effect unavailable (no Week 12 rows).")

    target = st.slider("Target effect (mmHg)", min_value=-10.0, max_value=2.0, value=-5.0, step=0.5, key="whatif_target")
    preview = effect_shift(df, target)
    prev_report = validate_vitals(preview)

    col1, col2 = st.columns(2)
    with col1:
        st.write("**Preview (shifted)** — validation")
        show_df(pd.DataFrame(prev_report["checks"], columns=["check", "pass"]))
        line = chart_line(preview)
        if line is not None: st.altair_chart(line, use_container_width=True)
    with col2:
        st.write("**Original** — validation")
        show_df(pd.DataFrame(current_report["checks"], columns=["check", "pass"]))
        line0 = chart_line(df)
        if line0 is not None: st.altair_chart(line0, use_container_width=True)

    if st.button("Apply Target Effect to Current Data", key="btn_apply_target"):
        st.session_state["vitals_df"] = preview
        st.success("Applied target effect and updated current dataset.")

elif page == "Edit Checks":
    st.header("Edit Check Simulator — Vitals")

    # Source data
    df_src = st.session_state.get("vitals_df")
    if df_src is None or (isinstance(df_src, pd.DataFrame) and df_src.empty):
        st.info("No current vitals loaded — using pilot vitals.")
        df_src = load_pilot_vitals()

    # Noise controls
    c1, c2, c3 = st.columns(3)
    with c1:
        typo_rate = st.slider("Numeric typo rate", 0.0, 0.10, 0.02, 0.01, key="ec_typo")
    with c2:
        temp_flip = st.slider("Temp °C→°F mis-entry rate", 0.0, 0.05, 0.01, 0.005, key="ec_tempflip")
    with c3:
        seed = st.number_input("Noise seed", 0, 999999, 123, key="ec_seed")

    st.markdown("Create a **noisy copy** to simulate data entry, then run YAML edit checks.")
    colA, colB = st.columns(2)
    with colA:
        if st.button("Create noisy copy", key="btn_make_noisy"):
            st.session_state["vitals_noisy_df"] = simulate_entry_noise(df_src, typo_rate, temp_flip, seed)
            st.success("Noisy copy created (session-only).")
    with colB:
        if st.button("Reset noisy copy", key="btn_reset_noisy"):
            st.session_state["vitals_noisy_df"] = None
            st.info("Noisy copy cleared.")

    df_noisy = st.session_state.get("vitals_noisy_df")
    use_noisy = st.checkbox("Use noisy copy for checks", value=bool(df_noisy is not None), key="ec_use_noisy")
    df_check = df_noisy if (use_noisy and df_noisy is not None) else df_src

    # Rule Studio (YAML)
    st.subheader("Rule Studio (YAML)")
    if not HAS_YAML:
        st.error("YAML editor requires `pyyaml`. Install with:  pip install pyyaml")
    rules_yaml_text = st.session_state.get("rules_yaml") or load_rules_yaml()
    rules_yaml_text = st.text_area("Edit checks (YAML)", value=rules_yaml_text, height=320, key="yaml_rules_editor")
    if st.button("Apply YAML rules", key="btn_apply_yaml"):
        st.session_state["rules_yaml"] = rules_yaml_text
        st.success("YAML rules applied.")

    if st.button("Run checks from YAML", key="btn_run_yaml"):
        try:
            q = run_edit_checks_yaml(df_check, st.session_state.get("rules_yaml") or rules_yaml_text)
            if q.empty:
                st.success("No queries raised — clean dataset.")
            else:
                total = len(q)
                by_id = q.groupby("CheckID").size().sort_values(ascending=False)
                by_sev = q.groupby("Severity").size().sort_values(ascending=False)

                c1, c2, c3 = st.columns(3)
                c1.metric("Total queries", total)
                c2.metric("Critical/Major", int(by_sev.get("Critical",0) + by_sev.get("Major",0)))
                c3.metric("Minor", int(by_sev.get("Minor",0)))

                # Coverage tiles
                try:
                    rules_defined = len((yaml.safe_load(st.session_state.get("rules_yaml") or rules_yaml_text) or {}).get("rules", [])) if HAS_YAML else None
                except Exception:
                    rules_defined = None
                subjects_flagged = q["SubjectID"].nunique()
                c4, c5 = st.columns(2)
                c4.metric("Subjects flagged", subjects_flagged)
                c5.metric("Rules triggered / defined", f"{q['CheckID'].nunique()} / {rules_defined if rules_defined is not None else 'n/a'}")

                st.write("**By CheckID**")
                show_df(by_id.reset_index(name="count"))

                st.write("**Query listing** (downloadable)")
                show_df(q.head(200))
                st.download_button("⬇️ Download queries CSV",
                                   q.to_csv(index=False).encode("utf-8"),
                                   file_name="edc_queries.csv", mime="text/csv",
                                   key="btn_dl_queries_yaml")
        except Exception as e:
            st.error(f"YAML run failed: {e}")

elif page == "RBQM Dashboard":
    st.header("RBQM Dashboard — KRIs & QTLs")
    df_v = st.session_state.get("vitals_df")
    if df_v is None or (isinstance(df_v, pd.DataFrame) and df_v.empty):
        st.info("No current vitals loaded — using pilot vitals.")
        df_v = load_pilot_vitals()
    ae_df = st.session_state.get("ae_df")

    # Controls
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        site_size = st.number_input("Subjects per site (bucket)", 5, 100, 20, 5, key="rbqm_site_size")
    with c2:
        qtl_site_rate = st.number_input("Site QTL: queries / 100 rows", 1.0, 50.0, 6.0, 0.5, key="rbqm_qtl_rate")
    with c3:
        qtl_missing_subj = st.number_input("QTL: missing required visits (subjects)", 0, 50, 3, 1, key="rbqm_qtl_missing")
    with c4:
        qtl_sr = st.number_input("QTL: serious + related AEs", 0, 100, 5, 1, key="rbqm_qtl_sr")

    thresholds = {"q_rate_site": qtl_site_rate, "missing_subj": qtl_missing_subj, "serious_related": qtl_sr}

    if not HAS_YAML:
        st.error("RBQM metrics use the YAML edit checks. Install with:  pip install pyyaml")
    else:
        # Run queries on the current (clean) vitals, not noisy
        rules_text = st.session_state.get("rules_yaml") or load_rules_yaml()
        try:
            q_all = run_edit_checks_yaml(df_v, rules_text)
        except Exception as e:
            st.error(f"Failed to run edit checks: {e}")
            q_all = pd.DataFrame(columns=["CheckID","Severity","Message","SubjectID","VisitName","Field","Value"])

        rbqm_md, site_summary = make_rbqm_summary_md(q_all, df_v, ae_df, thresholds, site_size)
        st.session_state["rbqm_md"] = rbqm_md

        # Top tiles
        total_q = len(q_all)
        total_rows = len(df_v)
        q_rate = (100.0*total_q/total_rows) if total_rows else 0.0
        by_sev = q_all.groupby("Severity").size() if not q_all.empty else pd.Series(dtype=int)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total queries", total_q)
        c2.metric("Queries / 100 rows", f"{q_rate:.1f}")
        c3.metric("Critical/Major", int(by_sev.get("Critical",0) + by_sev.get("Major",0)))
        c4.metric("Minor", int(by_sev.get("Minor",0)))

        # Site bar chart
        if not site_summary.empty:
            st.markdown("**Site query rates (per 100 rows)**")
            chart = alt.Chart(site_summary).mark_bar().encode(
                x="SiteID:N", y="queries_per_100:Q", tooltip=["SiteID","rows","queries","queries_per_100"]
            ).properties(height=280)
            st.altair_chart(chart, use_container_width=True)
            show_df(site_summary.sort_values("queries_per_100", ascending=False))
        else:
            st.info("No site summary available.")

        st.markdown("**RBQM Summary (Markdown)**")
        st.text_area("RBQM summary", value=rbqm_md, height=280, key="rbqm_md_editor")
        st.download_button("⬇️ Download RBQM Summary (md)",
                           rbqm_md.encode("utf-8"),
                           file_name="rbqm_summary.md", mime="text/markdown",
                           key="btn_dl_rbqm_md")

elif page == "Investigator DB":
    st.header("Investigator / Site Database")
    try:
        st.markdown((base / "docs" / "investigator_db.md").read_text())
    except Exception as e:
        st.info("investigator_db.md not found.")
        st.exception(e)

elif page == "SIV Log":
    st.header("SIV Attendance Log (TMF)")
    try:
        st.markdown((base / "docs" / "SIV_log.md").read_text())
    except Exception as e:
        st.info("SIV_log.md not found.")
        st.exception(e)

elif page == "Judge Mode":
    st.header("Judge Mode — Rubric Alignment")
    df = st.session_state.get("vitals_df")
    if df is None or (isinstance(df, pd.DataFrame) and df.empty):
        df = load_pilot_vitals()
        st.session_state["vitals_df"] = df
    report = validate_vitals(df)
    status = compute_rubric_status(report)

    st.write("| Criteria | Status |")
    st.write("|---|---|")
    for k, v in status.items():
        st.write(f"| {k} | {badge(v)} |")

    st.info("Tips: Make your GitHub repo public (MIT), add a 3–4 min demo video link, and commit your slides.pdf.")

elif page == "About / Privacy":
    st.header("About this Demo")
    try:
        st.markdown((base / "README.md").read_text())
    except Exception:
        st.info("README.md not found.")
    st.header("Privacy & Ethics")
    try:
        st.markdown((base / "docs" / "privacy.md").read_text())
    except Exception:
        st.info("docs/privacy.md not found.")
