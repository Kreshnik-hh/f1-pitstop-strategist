"""
Statistical significance tests for strategy improvement and model comparison.
Produces:
  - Shapiro-Wilk normality test on paired differences
  - Paired t-test OR Wilcoxon signed-rank test (whichever fits)
  - 95% confidence interval of mean delta
  - Cohen's d effect size
  - Per-race table (for appendix)
"""
import sys, os
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy import stats

os.makedirs('outputs', exist_ok=True)

# ───────────────────────────────────────────────────────────
# 1) Strategy improvement: paired baseline vs recommended
# ───────────────────────────────────────────────────────────
df = pd.read_csv('outputs/Tabela_3_raw.csv')

# Delta = baseline - recommended  (positive = improvement)
deltas = (df['Baseline_s'] - df['Recommended_s']).values
n = len(deltas)
mean_d = deltas.mean()
sd_d   = deltas.std(ddof=1)
sem_d  = sd_d / np.sqrt(n)

print("=" * 65)
print("STRATEGY IMPROVEMENT — STATISTICAL TEST")
print("=" * 65)
print(f"Races tested           : {n}")
print(f"Mean delta             : {mean_d:+.3f} s  (positive = improvement)")
print(f"Std deviation          : {sd_d:.3f} s")
print(f"Std error of the mean  : {sem_d:.3f} s")
print()

# Normality
sw_stat, sw_p = stats.shapiro(deltas)
print(f"Shapiro-Wilk normality : W = {sw_stat:.4f}, p = {sw_p:.4f}")
normal = sw_p > 0.05

# Test selection
if normal:
    t_stat, p_val = stats.ttest_rel(df['Baseline_s'], df['Recommended_s'])
    test_name = "Paired t-test (two-sided)"
    df_used = n - 1
    crit = stats.t.ppf(0.975, df_used)
    ci_lo, ci_hi = mean_d - crit * sem_d, mean_d + crit * sem_d
else:
    stat, p_val = stats.wilcoxon(df['Baseline_s'], df['Recommended_s'],
                                  alternative='two-sided')
    t_stat = stat
    test_name = "Wilcoxon signed-rank (two-sided)"
    # Bootstrap 95% CI for the mean
    rng = np.random.default_rng(42)
    boots = [deltas[rng.integers(0, n, n)].mean() for _ in range(10_000)]
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])

print(f"{test_name}: stat = {t_stat:.4f}, p = {p_val:.4f}")
print(f"95% CI of mean delta   : [{ci_lo:+.3f}, {ci_hi:+.3f}] s")

# Cohen's d (paired): mean_delta / sd_delta
cohen_d = mean_d / sd_d if sd_d > 0 else float('inf')
interp = (
    "negligible" if abs(cohen_d) < 0.2 else
    "small" if abs(cohen_d) < 0.5 else
    "medium" if abs(cohen_d) < 0.8 else
    "large"
)
print(f"Cohen's d (paired)     : {cohen_d:+.3f}  ({interp} effect)")
print(f"Conclusion             : " +
      ("SIGNIFICANT at α=0.05" if p_val < 0.05 else "NOT significant at α=0.05"))
print()

# Save results for the thesis
with open('outputs/statistical_results.txt', 'w', encoding='utf-8') as f:
    f.write(f"n = {n}\n")
    f.write(f"Mean delta = {mean_d:+.3f} s\n")
    f.write(f"Std dev = {sd_d:.3f} s\n")
    f.write(f"Test = {test_name}\n")
    f.write(f"Test statistic = {t_stat:.4f}\n")
    f.write(f"p-value = {p_val:.4f}\n")
    f.write(f"95% CI = [{ci_lo:+.3f}, {ci_hi:+.3f}] s\n")
    f.write(f"Cohen's d = {cohen_d:+.3f} ({interp})\n")

# ───────────────────────────────────────────────────────────
# 2) Model comparison: Linear vs RF vs XGBoost (paired residuals)
# ───────────────────────────────────────────────────────────
print("=" * 65)
print("MODEL COMPARISON — PAIRED RESIDUAL TESTS")
print("=" * 65)

import joblib
from sklearn.metrics import mean_squared_error
from src.features.feature_engineer import (
    clean_raw_laps, create_advanced_features, prepare_X_y
)

df_raw  = pd.read_csv('data/f1_lap_data_train_full.csv')
df_feat = create_advanced_features(clean_raw_laps(df_raw))
X, y    = prepare_X_y(df_feat)
test_mask = df_feat['Year'] >= 2024
X_test, y_test = X[test_mask], y[test_mask].values

scaler = joblib.load('models_saved/scaler.pkl')
X_test_scaled = scaler.transform(X_test)

preds = {
    'LinearRegression': joblib.load('models_saved/LinearRegression.pkl').predict(X_test_scaled),
    'RandomForest':     joblib.load('models_saved/RandomForest.pkl').predict(X_test),
    'XGBoost':          joblib.load('models_saved/XGBoost.pkl').predict(X_test),
}
# Absolute errors per row — paired test compares |residual| distributions
errors = {name: np.abs(y_test - pred) for name, pred in preds.items()}

pairs = [
    ('LinearRegression', 'RandomForest'),
    ('LinearRegression', 'XGBoost'),
    ('RandomForest',     'XGBoost'),
]
for a, b in pairs:
    diff = errors[a] - errors[b]  # positive => model b better
    stat, p = stats.wilcoxon(errors[a], errors[b], alternative='two-sided')
    print(f"{a} vs {b}: mean|err| diff = {diff.mean():+.3f} s, "
          f"Wilcoxon W = {stat:.1f}, p = {p:.3e}")

print()
print("Interpretation:")
print("- A positive mean|err| difference means the SECOND model has lower average error.")
print("- p < 0.05 indicates the difference is statistically significant.")
