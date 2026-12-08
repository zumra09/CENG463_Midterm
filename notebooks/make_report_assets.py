"""Build LaTeX tables, copy figures and record the computing environment for the report.

Run from the notebooks/ folder (with the .venv active):
    python make_report_assets.py

Output (inside the project's report/ folder):
    report/tables/*.tex      one LaTeX table per results CSV
    report/figures/*.png     copies of all result figures
    report/environment.tex   hardware / software summary
Re-run it whenever a results CSV changes (e.g., after Q5 cells 4 and 5).
"""
import importlib
import os
import platform
import shutil
import sys

import pandas as pd

from config import ROOT, TABLES, FIGURES

REPORT = ROOT / "report"
OUT_T = REPORT / "tables"
OUT_F = REPORT / "figures"
OUT_T.mkdir(parents=True, exist_ok=True)
OUT_F.mkdir(parents=True, exist_ok=True)

LATEX_ESCAPE = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
    "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}",
    "−": "-", "≥": r"$\geq$", "≤": r"$\leq$",
}


def esc(x):
    return "".join(LATEX_ESCAPE.get(c, c) for c in str(x))


def fmt(v):
    if isinstance(v, float):
        if pd.isna(v):
            return "--"
        if abs(v) >= 1000:
            return f"{v:,.0f}"
        return f"{v:.4f}"
    return esc(v)


def write_table(csv, name, caption, label, index=True, fit=False, wrap=None,
                select=None, size="small"):
    """Convert results/tables/<csv> into report/tables/<name>.tex (booktabs style)."""
    path = TABLES / csv
    if not path.exists():
        print(f"  - skipped {csv} (not found yet)")
        return
    df = pd.read_csv(path, index_col=0 if index else None)
    if select is not None:
        df = select(df)
    if index:
        df = df.reset_index()
    df.columns = ["" if str(c).startswith("Unnamed") or c == "index" else c for c in df.columns]
    wrap = wrap or {}
    spec = "".join(
        f"p{{{wrap[c]}}}" if c in wrap else ("r" if pd.api.types.is_numeric_dtype(df[c]) else "l")
        for c in df.columns)

    body = [r"\begin{tabular}{%s}" % spec, r"\toprule",
            " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    body += [" & ".join(fmt(v) for v in row) + r" \\" for row in df.itertuples(index=False)]
    body += [r"\bottomrule", r"\end{tabular}"]
    if fit:
        body = [r"\resizebox{\textwidth}{!}{%"] + body + ["}"]

    lines = [r"\begin{table}[H]", r"\centering", "\\" + size,
             r"\caption{%s}" % caption, r"\label{%s}" % label] + body + [r"\end{table}"]
    (OUT_T / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  + {name}.tex")


def five_fp_five_fn(df):
    return pd.concat([df[df["error"] == "FP"].head(5), df[df["error"] == "FN"].head(5)])


print("Tables:")
# ---------- Q1 ----------
write_table("q1_dataset_audit.csv", "q1_audit", "Dataset audit of Adult Income (all 48,842 rows).", "tab:q1_audit")
write_table("q1_split_sizes.csv", "q1_split", "Final stratified split (seed 42).", "tab:q1_split")
write_table("q1_strat_vs_random.csv", "q1_strat", "Absolute deviation (percentage points) of the positive-class rate from the overall rate, stratified vs.\\ random sampling, 100 seeds per setting.", "tab:q1_strat", index=False)
write_table("q1_leakage_demo.csv", "q1_leak", "Controlled leakage demonstration: valid pipelines vs.\\ deliberately INVALID procedures (5-fold CV on train and held-out validation).", "tab:q1_leak", fit=True)
write_table("q1_scaling_check.csv", "q1_scaling", "Leakage check: scaled features on train vs.\\ validation.", "tab:q1_scaling", index=False)
# ---------- Q2 ----------
write_table("q2_best_params.csv", "q2_best", "Q2 tuning results (5-fold stratified CV on train, Macro-F1).", "tab:q2_best", wrap={"best_params": "6.5cm"}, fit=True)
write_table("q2_val_metrics.csv", "q2_val", "Q2 validation metrics of the tuned classifiers.", "tab:q2_val")
write_table("q2_val_per_class.csv", "q2_perclass", "Q2 per-class precision, recall and F1 on validation.", "tab:q2_perclass", index=False)
write_table("q2_imbalance_intervention.csv", "q2_imb", "Controlled class-imbalance intervention (Logistic Regression, only class\\_weight changed). For the ALL rows: recall column = accuracy, f1 column = Macro-F1.", "tab:q2_imb", index=False)
write_table("q2_misclassified_val.csv", "q2_errors", "Examples of confidently misclassified validation cases of the finalized candidate (5 FP and 5 FN shown; full list in the CSV).", "tab:q2_errors", fit=True, select=five_fp_five_fn)
# ---------- Q3 ----------
write_table("q3_describe.csv", "q3_describe", "California Housing: descriptive statistics.", "tab:q3_describe", fit=True)
write_table("q3_high_corr_pairs.csv", "q3_corr", "Highly correlated predictor pairs ($|r| > 0.5$).", "tab:q3_corr", index=False)
write_table("q3_complexity_tree.csv", "q3_tree", "Decision-tree regressor: train vs.\\ validation RMSE by depth.", "tab:q3_tree", index=False, size="footnotesize")
write_table("q3_complexity_poly.csv", "q3_poly", "Polynomial linear regression: train vs.\\ validation RMSE by degree.", "tab:q3_poly", index=False)
write_table("q3_coefficients.csv", "q3_coef", "Standardized coefficients: OLS, CV-tuned Ridge and Lasso, and a strong Lasso.", "tab:q3_coef", fit=True)
write_table("q3_val_metrics.csv", "q3_val", "Q3 validation metrics (target in units of \\$100,000).", "tab:q3_val", fit=True)
write_table("q3_largest_residuals.csv", "q3_resid", "Largest validation residuals of the best regression model.", "tab:q3_resid", fit=True)
write_table("q3_test_metrics_FINAL.csv", "q3_test", "Q3 one-time final evaluation on the regression test set.", "tab:q3_test", fit=True)
# ---------- Q4 ----------
write_table("q4_best_params.csv", "q4_best", "Q4 tuning results (same protocol as Q2).", "tab:q4_best", wrap={"best_params": "6.5cm"}, fit=True)
write_table("q4_dt_criterion.csv", "q4_crit", "Decision tree: Gini vs.\\ entropy.", "tab:q4_crit")
write_table("q4_dt_effect_max_depth.csv", "q4_depth", "Decision tree: effect of max\\_depth (best train / CV Macro-F1).", "tab:q4_depth")
write_table("q4_dt_effect_min_samples_leaf.csv", "q4_leaf", "Decision tree: effect of min\\_samples\\_leaf.", "tab:q4_leaf")
write_table("q4_dt_effect_ccp_alpha.csv", "q4_ccp", "Decision tree: effect of ccp\\_alpha (pruning).", "tab:q4_ccp")
write_table("q4_rf_train_vs_cv.csv", "q4_rf", "Random Forest: train vs.\\ CV Macro-F1.", "tab:q4_rf", index=False, size="footnotesize")
write_table("q4_rf_tree_correlation.csv", "q4_rfcorr", "Random Forest: tree correlation vs.\\ max\\_features (100 trees, validation).", "tab:q4_rfcorr", index=False, fit=True)
write_table("q4_boosting_stages.csv", "q4_boost", "Boosting: validation Macro-F1 by number of estimators and learning rate.", "tab:q4_boost", index=False, fit=True)
write_table("q4_comparison.csv", "q4_cmp", "Q4 comparison with the Q2 reference (validation, timing).", "tab:q4_cmp", fit=True)
write_table("q4_importance_rf.csv", "q4_imp_rf", "Random Forest: built-in vs.\\ permutation importance (validation).", "tab:q4_imp_rf", size="footnotesize")
write_table("q4_importance_gb.csv", "q4_imp_gb", "Gradient Boosting: built-in vs.\\ permutation importance (validation).", "tab:q4_imp_gb", size="footnotesize")
# ---------- Q5 ----------
write_table("q5_cv_summary.csv", "q5_cv", "Q5 candidates: CV Macro-F1 across the same 5 folds.", "tab:q5_cv", fit=True)
write_table("q5_robustness_summary.csv", "q5_rob", "Robustness: validation Macro-F1 vs.\\ fraction of missing feature values (mean of 3 masks).", "tab:q5_rob", fit=True)
write_table("q5_bootstrap_ci.csv", "q5_boot", "Paired bootstrap 95\\% confidence intervals of Macro-F1 differences (validation).", "tab:q5_boot", index=False, fit=True)
write_table("q5_multicriteria.csv", "q5_mc", "Multi-criteria selection table.", "tab:q5_mc", fit=True)
write_table("q5_sensitivity_one_at_a_time.csv", "q5_sens1", "Weight sensitivity: one weight changed at a time.", "tab:q5_sens1", index=False)
write_table("q5_sensitivity_random.csv", "q5_sens2", "Weight sensitivity: share of 5,000 random weightings won by each model.", "tab:q5_sens2")
write_table("q5_test_metrics_FINAL.csv", "q5_test", "Q5 one-time final evaluation of all frozen candidates on the test set.", "tab:q5_test", fit=True)

print("\nFigures:")
for png in sorted(FIGURES.glob("*.png")):
    shutil.copy2(png, OUT_F / png.name)
    print(f"  + {png.name}")

print("\nEnvironment:")
versions = {}
for mod in ["numpy", "pandas", "sklearn", "matplotlib", "seaborn"]:
    try:
        versions[mod] = importlib.import_module(mod).__version__
    except Exception:
        versions[mod] = "n/a"
env = [r"\begin{itemize}",
       rf"\item Operating system: {esc(platform.platform())}",
       rf"\item Processor: {esc(platform.machine())} ({os.cpu_count()} logical cores)",
       rf"\item Python: {esc(sys.version.split()[0])}"]
env += [rf"\item {esc('scikit-learn' if m == 'sklearn' else m)}: {esc(v)}" for m, v in versions.items()]
env += [r"\end{itemize}"]
(REPORT / "environment.tex").write_text("\n".join(env) + "\n", encoding="utf-8")
print("  + environment.tex")
print("\nDone. Upload the report/ folder (main.tex, tables/, figures/, environment.tex) to Overleaf.")