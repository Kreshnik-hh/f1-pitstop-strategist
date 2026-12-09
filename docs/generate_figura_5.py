"""
Gjeneron Figurën 5: Krahasimi i kohës së parashikuar vs. kohës aktuale
për modelin RANDOM FOREST (Test Set Kronologjik 2024-2025).
Ekzekuto: python scripts\generate_figura_5_RF.py
"""
import sys, os
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))
os.chdir(_PROJECT_ROOT)

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.features.feature_engineer import (
    clean_raw_laps,
    create_advanced_features,
    prepare_X_y,
)

# ═══════════════════════════════════════════════════════════════
# 1. NGARKO TË DHËNAT DHE NDARJA KRONOLOGJIKE
# ═══════════════════════════════════════════════════════════════
print("Duke ngarkuar të dhënat...")
df_raw = pd.read_csv('data/f1_lap_data_train_full.csv')
df_clean = clean_raw_laps(df_raw)
df_features = create_advanced_features(df_clean)

# Ndarja kronologjike identike me train_script.py
train_mask = df_features['Year'] <= 2022
test_mask  = df_features['Year'] >= 2024

# ✅ KORRIGJIMI: Përdor prepare_X_y PA train_mask
# Kjo përputhet saktësisht me metodologjinë e export_model_comparison_table.py
# dhe prodhon metrikat e Tabelës B.1a (RMSE=5.062, MAE=2.757, R²=0.819)
X, y = prepare_X_y(df_features)
X_test, y_test = X[test_mask], y[test_mask]

print(f"Test set (2024-2025): {len(X_test):,} mostra")

# ═══════════════════════════════════════════════════════════════
# 2. NGARKO MODELIN RANDOM FOREST
# ═══════════════════════════════════════════════════════════════
print("Duke ngarkuar modelin Random Forest...")
model = joblib.load('models_saved/RandomForest.pkl')

# ═══════════════════════════════════════════════════════════════
# 3. PARASHIKO DHE LLOGARIT METRIKAT
# ═══════════════════════════════════════════════════════════════
y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMetrikat e performancës (Random Forest):")
print(f"  RMSE: {rmse:.3f} sekonda")
print(f"  MAE:  {mae:.3f} sekonda")
print(f"  R²:   {r2:.3f}")

# ═══════════════════════════════════════════════════════════════
# 4. PËRGATIT TË DHËNAT PËR GRAFIK
# ═══════════════════════════════════════════════════════════════
y_test_arr = np.array(y_test)
y_pred_arr = np.array(y_pred)

sample_size = min(3000, len(y_test_arr))
np.random.seed(42)
sample_idx = np.random.choice(len(y_test_arr), size=sample_size, replace=False)
y_test_sample = y_test_arr[sample_idx]
y_pred_sample = y_pred_arr[sample_idx]

residuals = y_test_arr - y_pred_arr
abs_errors = np.abs(residuals)

# ═══════════════════════════════════════════════════════════════
# 5. KRIJO FIGURËN (2x2 Layout)
# ═══════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(2, 2, height_ratios=[3, 2], hspace=0.35, wspace=0.25)

# ─────────────────────────────────────────────────────────────
# GRAFIKU 1 (Lart-Majtas): Scatter Predicted vs Actual
# ─────────────────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_test_sample, y_pred_sample, alpha=0.3, s=15, c='#0090FF', edgecolors='none', label='Parashikimet')

min_val = min(y_test_arr.min(), y_pred_arr.min()) - 1
max_val = max(y_test_arr.max(), y_pred_arr.max()) + 1

ax1.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label='Vija ideale (y = x)')

z = np.polyfit(y_test_sample, y_pred_sample, 1)
p = np.poly1d(z)
x_line = np.linspace(min_val, max_val, 100)
ax1.plot(x_line, p(x_line), color='#FF1801', linewidth=2.5, label=f'Regresioni (y = {z[0]:.3f}x + {z[1]:.2f})')

ax1.fill_between([min_val, max_val], [min_val - 1, max_val - 1], [min_val + 1, max_val + 1],
                 color='#00A650', alpha=0.1, label='Zona ±1s tolerancë')

ax1.set_xlabel('Koha aktuale e xhiros (sekonda)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Koha e parashikuar (sekonda)', fontsize=12, fontweight='bold')
ax1.set_title(f'Parashikim vs Aktual\nRMSE = {rmse:.3f}s | R² = {r2:.3f}', fontsize=13, fontweight='bold')
ax1.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(min_val, max_val)
ax1.set_ylim(min_val, max_val)
ax1.set_aspect('equal', adjustable='box')

# ─────────────────────────────────────────────────────────────
# GRAFIKU 2 (Lart-Djathtas): Hexbin plot
# ─────────────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
hb = ax2.hexbin(y_test_arr, y_pred_arr, gridsize=50, cmap='YlOrRd', mincnt=1, edgecolors='none')
ax2.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label='Vija ideale')

ax2.set_xlabel('Koha aktuale e xhiros (sekonda)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Koha e parashikuar (sekonda)', fontsize=12, fontweight='bold')
ax2.set_title(f'Densiteti i parashikimeve\nMAE = {mae:.3f}s | Mostra = {len(y_test_arr):,}', fontsize=13, fontweight='bold')
ax2.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(min_val, max_val)
ax2.set_ylim(min_val, max_val)

cbar = plt.colorbar(hb, ax=ax2, shrink=0.8)
cbar.set_label('Numri i pikave', fontsize=10)

# ─────────────────────────────────────────────────────────────
# GRAFIKU 3 (Poshtë-Majtas): Histogrami i residualeve
# ─────────────────────────────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
ax3.hist(residuals, bins=80, color='#00A650', edgecolor='black', alpha=0.75)

mean_res = np.mean(residuals)
ax3.axvline(mean_res, color='#FF1801', linestyle='--', linewidth=2.5, label=f'Mesatarja = {mean_res:.3f}s')
ax3.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)

std_res = np.std(residuals)
ax3.axvspan(mean_res - std_res, mean_res + std_res, alpha=0.15, color='#FFD700', label=f'±1σ = {std_res:.3f}s')

ax3.set_xlabel('Residual (Aktual − Parashikim) në sekonda', fontsize=12, fontweight='bold')
ax3.set_ylabel('Frekuenca', fontsize=12, fontweight='bold')
ax3.set_title(f'Shpërndarja e Gabimeve\nMesatarja = {mean_res:.3f}s | σ = {std_res:.3f}s', fontsize=13, fontweight='bold')
ax3.legend(loc='upper right', fontsize=10, framealpha=0.9)
ax3.grid(True, alpha=0.3, axis='y')

# ─────────────────────────────────────────────────────────────
# GRAFIKU 4 (Poshtë-Djathtas): Shpërndarja e saktësisë
# ─────────────────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])

error_bins = [
    ('< 0.1s\n(shumë saktë)', np.sum(abs_errors < 0.1)),
    ('0.1–0.3s\n(saktë)', np.sum((abs_errors >= 0.1) & (abs_errors < 0.3))),
    ('0.3–0.5s\n(mirë)', np.sum((abs_errors >= 0.3) & (abs_errors < 0.5))),
    ('0.5–1.0s\n(dobët)', np.sum((abs_errors >= 0.5) & (abs_errors < 1.0))),
    ('> 1.0s\n(gabim i madh)', np.sum(abs_errors >= 1.0)),
]

categories = [b[0] for b in error_bins]
counts = [b[1] for b in error_bins]
percentages = [c / len(abs_errors) * 100 for c in counts]

colors = ['#00A650', '#7FD620', '#FFD700', '#FF8C00', '#FF1801']

bars = ax4.barh(categories, counts, color=colors, edgecolor='black', linewidth=1.5)

for bar, count, pct in zip(bars, counts, percentages):
    ax4.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
             f'{count:,} ({pct:.1f}%)', va='center', fontsize=10, fontweight='bold')

ax4.set_xlabel('Numri i parashikimeve', fontsize=12, fontweight='bold')
ax4.set_title(f'Shpërndarja e Saktësisë\n{percentages[0] + percentages[1]:.1f}% brenda ±0.3s', fontsize=13, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='x')
ax4.invert_yaxis()

# ═══════════════════════════════════════════════════════════════
# TITULLI KRYESOR
# ═══════════════════════════════════════════════════════════════
plt.suptitle(
    f'Figura 5. Krahasimi i Kohës së Parashikuar vs. Kohës Aktuale për Modelin Random Forest\n'
    f'RMSE = {rmse:.3f}s | MAE = {mae:.3f}s | R² = {r2:.3f} | Mostra = {len(y_test_arr):,}',
    fontsize=14, fontweight='bold', y=1.00
)

plt.tight_layout()

# ═══════════════════════════════════════════════════════════════
# 6. RUAJ FIGURËN
# ═══════════════════════════════════════════════════════════════
os.makedirs('outputs', exist_ok=True)
output_path = 'outputs/Figura_5_RandomForest.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✅ Figura u ruajt në {output_path}")

# ═══════════════════════════════════════════════════════════════
# OUTPUT FINAL NË FORMATIN E KËRKUAR
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print(f"REZULTATI FINAL (përputhet me Tabelën B.1a):")
print("=" * 60)
print(f"Random Forest\t{rmse:.3f}\t{mae:.3f}\t{r2:.3f}")
print("=" * 60)