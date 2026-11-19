"""
Generates Tabela B.1 — Statistical comparison of prediction models.
Wilcoxon signed-rank tests on absolute errors across all 22,076 test laps.
"""
import sys, os
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import joblib
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.features.feature_engineer import (
    clean_raw_laps, create_advanced_features, prepare_X_y
)

os.makedirs('outputs', exist_ok=True)

# ─── Load data ───
df_raw  = pd.read_csv('data/f1_lap_data_train_full.csv')
df_feat = create_advanced_features(clean_raw_laps(df_raw))
X, y    = prepare_X_y(df_feat)
test_mask = df_feat['Year'] >= 2024
X_test, y_test = X[test_mask], y[test_mask].values

# ─── Predictions from all three models ───
scaler = joblib.load('models_saved/scaler.pkl')
X_test_scaled = scaler.transform(X_test)

models = {
    'Regresioni Linear':  joblib.load('models_saved/LinearRegression.pkl'),
    'Random Forest':      joblib.load('models_saved/RandomForest.pkl'),
    'XGBoost':            joblib.load('models_saved/XGBoost.pkl'),
}
preds = {
    name: (m.predict(X_test_scaled) if name == 'Regresioni Linear' else m.predict(X_test))
    for name, m in models.items()
}

# ─── Absolute errors per lap ───
errors = {name: np.abs(y_test - pred) for name, pred in preds.items()}

# ─── Wilcoxon signed-rank tests (paired) ───
def interpret_p(p):
    if p < 0.001:  return "p < 0.001 ***"
    if p < 0.01:   return f"p = {p:.3f} **"
    if p < 0.05:   return f"p = {p:.3f} *"
    return f"p = {p:.3f} (ns)"

pairs = [
    ('Regresioni Linear', 'Random Forest'),
    ('Regresioni Linear', 'XGBoost'),
    ('Random Forest',     'XGBoost'),
]

rows = []
for a, b in pairs:
    diff = errors[a] - errors[b]      # positive → model b better
    stat, p = stats.wilcoxon(errors[a], errors[b], alternative='two-sided')
    rows.append({
        'Krahasimi': f'{a} vs {b}',
        'Diferenca mesatare |gabim| (s)': f'{diff.mean():+.3f}',
        'Testi Wilcoxon (W)': f'{stat:,.0f}',
        'p-value': interpret_p(p),
        'Konkluzion': (
            f'{b} dukshëm më i mirë' if (diff.mean() > 0 and p < 0.05)
            else f'{a} dukshëm më i mirë' if (diff.mean() < 0 and p < 0.05)
            else 'Diferencë jo statistikisht domethënëse'
        )
    })

df_tbl = pd.DataFrame(rows)

# ─── Print ───
print("=" * 90)
print("TABELA B.1 — KRAHASIMI STATISTIKOR I MODELEVE (testi Wilcoxon mbi gabimet absolute)")
print("=" * 90)
print(f"Mostra test: {len(y_test):,} xhiro  |  Ndarja: 2024–2025\n")
print(df_tbl.to_string(index=False))

# ─── Save ───
df_tbl.to_csv('outputs/Tabela_B1.csv', index=False)
print("\n→ Saved to outputs/Tabela_B1.csv")

# ─── Bonus: descriptive stats table for context ───
print("\n" + "=" * 90)
print("TABELA B.1a — METRIKAT PËRSHKRUESE TË MODELEVE")
print("=" * 90)
desc = []
for name, pred in preds.items():
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    mae  = mean_absolute_error(y_test, pred)
    r2   = r2_score(y_test, pred)
    desc.append({
        'Modeli': name,
        'RMSE (s)': f'{rmse:.3f}',
        'MAE (s)':  f'{mae:.3f}',
        'R²':       f'{r2:.3f}',
    })
df_desc = pd.DataFrame(desc)
print(df_desc.to_string(index=False))
df_desc.to_csv('outputs/Tabela_B1a.csv', index=False)
print("\n→ Saved to outputs/Tabela_B1a.csv")
