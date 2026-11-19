"""
Figura 5 — Krahasimi i kohës së parashikuar vs. aktuale (XGBoost).
Gjeneron një figurë 2×2 me:
  (TL) scatter parashikim vs aktual
  (TR) dendësi 2D
  (BL) histogram i residualeve
  (BR) buckets saktësie
"""
import sys
import os
from pathlib import Path

# ─── Shto rrënjën e projektit në sys.path ───
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.features.feature_engineer import (
    clean_raw_laps, create_advanced_features, prepare_X_y,
)

# Krijo dosjen outputs/ nëse nuk ekziston
os.makedirs('outputs', exist_ok=True)

# ─── Ngarko dhe përgatit të dhënat ───
print("Duke ngarkuar dhe përgatitur të dhënat...")
df = pd.read_csv('data/f1_lap_data_train_full.csv')
df = create_advanced_features(clean_raw_laps(df))
X, y = prepare_X_y(df)

test_mask = df['Year'] >= 2024
X_test, y_test = X[test_mask], y[test_mask]

if len(y_test) == 0:
    raise SystemExit(
        "⚠️ Nuk ka të dhëna për 2024–2025. "
        "Kontrollo që f1_lap_data_train_full.csv përmban sezonet e reja."
    )

# ─── Parashikim ───
model = joblib.load('models_saved/XGBoost.pkl')
y_pred = model.predict(X_test)

# ─── Metrikat ───
rmse = mean_squared_error(y_test, y_pred, squared=False)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)
print(f"RMSE={rmse:.3f}s  MAE={mae:.3f}s  R²={r2:.3f}  N={len(y_test)}")

# ─── Figura 2×2 ───
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]

# (top-left) Parashikim vs Aktual
axes[0, 0].scatter(y_test, y_pred, s=4, alpha=0.4, c='steelblue')
axes[0, 0].plot(lims, lims, 'k--', lw=1, label='Ideal (y = x)')
axes[0, 0].set_xlabel('Koha aktuale (s)')
axes[0, 0].set_ylabel('Koha e parashikuar (s)')
axes[0, 0].set_title(f'Parashikim vs Aktual\nRMSE={rmse:.3f}s | R²={r2:.3f}')
axes[0, 0].legend(loc='upper left')

# (top-right) Dendësi 2D
hb = axes[0, 1].hist2d(y_test, y_pred, bins=80, cmap='YlOrRd')
axes[0, 1].plot(lims, lims, 'k--', lw=1)
axes[0, 1].set_xlabel('Koha aktuale (s)')
axes[0, 1].set_ylabel('Koha e parashikuar (s)')
axes[0, 1].set_title(f'Dendësia e parashikimeve\nMAE={mae:.3f}s | Mostra={len(y_test)}')
plt.colorbar(hb[3], ax=axes[0, 1], label='Numri i xhirove')

# (bottom-left) Residualet
res = y_test.values - y_pred
axes[1, 0].hist(res, bins=80, color='green', alpha=0.7)
axes[1, 0].axvline(res.mean(), color='red', linestyle='--',
                   label=f'Mesatarja = {res.mean():.3f}s')
axes[1, 0].axvline(0, color='black', linestyle=':', lw=1)
axes[1, 0].set_xlabel('Residual (Aktual − Parashikim) në sekonda')
axes[1, 0].set_ylabel('Numri i xhirove')
axes[1, 0].set_title(f'Shpërndarja e gabimeve\nσ = {res.std():.3f}s')
axes[1, 0].legend()

# (bottom-right) Buckets saktësie
buckets = pd.cut(
    np.abs(res),
    [0, 0.1, 0.3, 0.5, 1.0, 2.0, np.inf],
    labels=['<0.1s', '0.1–0.3s', '0.3–0.5s', '0.5–1s', '1–2s', '>2s'],
)
counts = buckets.value_counts().sort_index()
colors = ['#2ca02c', '#98df8a', '#ffbb78', '#ff7f0e', '#d62728', '#8c564b']
axes[1, 1].barh(counts.index.astype(str), counts.values, color=colors)
axes[1, 1].set_xlabel('Numri i parashikimeve')
axes[1, 1].set_ylabel('Gabimi absolut')
axes[1, 1].set_title('Shpërndarja e saktësisë')
for i, v in enumerate(counts.values):
    pct = 100 * v / counts.sum()
    axes[1, 1].text(v, i, f'  {v} ({pct:.1f}%)', va='center')

plt.tight_layout()
plt.savefig('outputs/Figura_5_pred_vs_actual.png', dpi=300)
print("✅ Figura u ruajt: outputs/Figura_5_pred_vs_actual.png")