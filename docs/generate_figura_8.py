"""
Gjeneron Figurën 8: Krahasimi i kohës së parashikuar vs. kohës aktuale
për modelin XGBoost.
Ekzekuto nga dosja kryesore: python docs/generate_figura_8.py
"""
import sys
import os

# ═══════════════════════════════════════════════════════════════
# ✅ SHPJEGIMI: Shto dosjen kryesore të projektit në sys.path
# Kjo lejon importin e moduleve nga src/
# ═══════════════════════════════════════════════════════════════
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)

# Ndrysho drejtorinë e punës në rrënjën e projektit
# (në mënyrë që paths relative si 'data/...' dhe 'models_saved/...' të punojnë)
os.chdir(PROJECT_ROOT)

# ═══════════════════════════════════════════════════════════════
# Tani mund të importosh nga src/
# ═══════════════════════════════════════════════════════════════
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.features.feature_engineer import (
    clean_raw_laps,
    create_advanced_features,
    prepare_X_y,
)

# ═══════════════════════════════════════════════════════════════
# 1. NGARKO TË DHËNAT DHE MODELIN
# ═══════════════════════════════════════════════════════════════
print("Duke ngarkuar të dhënat...")
df_raw = pd.read_csv('data/f1_lap_data_train_full.csv')
df_clean = clean_raw_laps(df_raw)
df_features = create_advanced_features(df_clean)
X, y = prepare_X_y(df_features)

# Ndarja identike me train_script.py për konsistencë
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Test set: {len(X_test)} mostra")

# ═══════════════════════════════════════════════════════════════
# 2. NGARKO MODELIN E TRAJNUAR
# ═══════════════════════════════════════════════════════════════
print("Duke ngarkuar modelin XGBoost...")
model = joblib.load('models_saved/XGBoost.pkl')

# ═══════════════════════════════════════════════════════════════
# 3. PARASHIKO KOHËT
# ═══════════════════════════════════════════════════════════════
y_pred = model.predict(X_test)

# Metrikat
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMetrikat e performancës:")
print(f"  RMSE: {rmse:.4f} sekonda")
print(f"  MAE:  {mae:.4f} sekonda")
print(f"  R²:   {r2:.4f}")

# ═══════════════════════════════════════════════════════════════
# 4. PËRGATIT TË DHËNAT PËR GRAFIK
# ═══════════════════════════════════════════════════════════════
y_test_arr = np.array(y_test)
y_pred_arr = np.array(y_pred)

# Nën-mostër për vizualizim
sample_size = min(3000, len(y_test_arr))
np.random.seed(42)
sample_idx = np.random.choice(len(y_test_arr), size=sample_size, replace=False)

y_test_sample = y_test_arr[sample_idx]
y_pred_sample = y_pred_arr[sample_idx]

# Residuals
residuals = y_test_arr - y_pred_arr

# ═══════════════════════════════════════════════════════════════
# 5. KRIJO FIGURËN
# ═══════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 10))

gs = fig.add_gridspec(2, 2, height_ratios=[3, 2],
                      hspace=0.35, wspace=0.25)

# ═══════════════════════════════════════════════════════════════
# GRAFIKU 1 (Lart-Majtas): Scatter Predicted vs Actual
# ═══════════════════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[0, 0])

scatter = ax1.scatter(
    y_test_sample, y_pred_sample,
    alpha=0.3, s=15, c='#0090FF',
    edgecolors='none', label='Parashikimet'
)

min_val = min(y_test_arr.min(), y_pred_arr.min()) - 1
max_val = max(y_test_arr.max(), y_pred_arr.max()) + 1

ax1.plot(
    [min_val, max_val], [min_val, max_val],
    'k--', linewidth=2, label='Vija ideale (y = x)'
)

z = np.polyfit(y_test_sample, y_pred_sample, 1)
p = np.poly1d(z)
x_line = np.linspace(min_val, max_val, 100)
ax1.plot(
    x_line, p(x_line),
    color='#FF1801', linewidth=2.5,
    label=f'Regresioni (y = {z[0]:.3f}x + {z[1]:.2f})'
)

ax1.fill_between(
    [min_val, max_val],
    [min_val - 1, max_val - 1],
    [min_val + 1, max_val + 1],
    color='#00A650', alpha=0.1,
    label='Zona ±1s tolerancë'
)

ax1.set_xlabel('Koha aktuale e xhiros (sekonda)',
               fontsize=12, fontweight='bold')
ax1.set_ylabel('Koha e parashikuar (sekonda)',
               fontsize=12, fontweight='bold')
ax1.set_title(f'Parashikuar vs. Aktual\nRMSE = {rmse:.3f}s | R² = {r2:.3f}',
              fontsize=13, fontweight='bold')
ax1.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(min_val, max_val)
ax1.set_ylim(min_val, max_val)
ax1.set_aspect('equal', adjustable='box')

# ═══════════════════════════════════════════════════════════════
# GRAFIKU 2 (Lart-Djathtas): Hexbin plot
# ═══════════════════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[0, 1])

hb = ax2.hexbin(
    y_test_arr, y_pred_arr,
    gridsize=50, cmap='YlOrRd',
    mincnt=1, edgecolors='none'
)

ax2.plot(
    [min_val, max_val], [min_val, max_val],
    'k--', linewidth=2, label='Vija ideale'
)

ax2.set_xlabel('Koha aktuale e xhiros (sekonda)',
               fontsize=12, fontweight='bold')
ax2.set_ylabel('Koha e parashikuar (sekonda)',
               fontsize=12, fontweight='bold')
ax2.set_title(f'Densiteti i Parashikimeve\nMAE = {mae:.3f}s | Mostra = {len(y_test_arr)}',
              fontsize=13, fontweight='bold')
ax2.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(min_val, max_val)
ax2.set_ylim(min_val, max_val)

cbar = plt.colorbar(hb, ax=ax2, shrink=0.8)
cbar.set_label('Numri i pikave', fontsize=10)

# ═══════════════════════════════════════════════════════════════
# GRAFIKU 3 (Poshtë-Majtas): Histogrami i residualeve
# ═══════════════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[1, 0])

ax3.hist(
    residuals,
    bins=80, color='#00A650',
    edgecolor='black', alpha=0.75
)

mean_res = np.mean(residuals)
ax3.axvline(
    mean_res, color='#FF1801',
    linestyle='--', linewidth=2.5,
    label=f'Mesatarja = {mean_res:.4f}s'
)

ax3.axvline(0, color='black', linestyle='-',
            linewidth=1, alpha=0.5)

std_res = np.std(residuals)
ax3.axvspan(
    mean_res - std_res, mean_res + std_res,
    alpha=0.15, color='#FFD700',
    label=f'±1σ = {std_res:.3f}s'
)

ax3.set_xlabel('Residuali (Aktual − Parashikuar) në sekonda',
               fontsize=12, fontweight='bold')
ax3.set_ylabel('Frekuenca', fontsize=12, fontweight='bold')
ax3.set_title(f'Shpërndarja e Gabimeve\n'
              f'Mesatarja = {mean_res:.4f}s | σ = {std_res:.4f}s',
              fontsize=13, fontweight='bold')
ax3.legend(loc='upper right', fontsize=10, framealpha=0.9)
ax3.grid(True, alpha=0.3, axis='y')
ax3.set_xlim(-3, 3)

# ═══════════════════════════════════════════════════════════════
# GRAFIKU 4 (Poshtë-Djathtas): Box plot i gabimeve
# ═══════════════════════════════════════════════════════════════
ax4 = fig.add_subplot(gs[1, 1])

abs_errors = np.abs(residuals)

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

bars = ax4.barh(categories, counts, color=colors,
                edgecolor='black', linewidth=1.5)

for bar, count, pct in zip(bars, counts, percentages):
    ax4.text(
        bar.get_width() + max(counts) * 0.01,
        bar.get_y() + bar.get_height() / 2,
        f'{count:,} ({pct:.1f}%)',
        va='center', fontsize=10, fontweight='bold'
    )

ax4.set_xlabel('Numri i parashikimeve', fontsize=12, fontweight='bold')
ax4.set_title(f'Shpërndarja e Saktësisë\n'
              f'{percentages[0] + percentages[1]:.1f}% brenda ±0.3s',
              fontsize=13, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='x')
ax4.invert_yaxis()

# ═══════════════════════════════════════════════════════════════
# TITULLI KRYESOR
# ═══════════════════════════════════════════════════════════════
plt.suptitle(
    'Figura 8. Krahasimi i Kohës së Parashikuar vs. Kohës Aktuale '
    'për Modelin XGBoost',
    fontsize=15, fontweight='bold', y=0.995
)

plt.tight_layout()

# ═══════════════════════════════════════════════════════════════
# RUAJ FIGURËN
# ═══════════════════════════════════════════════════════════════
os.makedirs('docs/figures', exist_ok=True)
output_path = 'docs/figures/figura_8_predicted_vs_actual.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"\n✅ Figura u ruajt në {output_path}")

# ═══════════════════════════════════════════════════════════════
# STATISTIKA SHTESË PËR TEZË
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("STATISTIKA TË DETAJUARA PËR TEZË")
print("=" * 65)

within_01 = np.mean(abs_errors < 0.1) * 100
within_03 = np.mean(abs_errors < 0.3) * 100
within_05 = np.mean(abs_errors < 0.5) * 100
within_10 = np.mean(abs_errors < 1.0) * 100

print(f"\n📊 SAKTËSIA E PARASHIKIMIT:")
print(f"   Brenda ±0.1s: {within_01:.2f}%")
print(f"   Brenda ±0.3s: {within_03:.2f}%")
print(f"   Brenda ±0.5s: {within_05:.2f}%")
print(f"   Brenda ±1.0s: {within_10:.2f}%")

print(f"\n📈 METRIKAT KRYESORE:")
print(f"   RMSE: {rmse:.4f} sekonda")
print(f"   MAE:  {mae:.4f} sekonda")
print(f"   R²:   {r2:.4f}")

print(f"\n📉 RESIDUALËT:")
print(f"   Mesatarja:  {mean_res:+.4f}s")
print(f"   Dev. std:   {std_res:.4f}s")
print(f"   Minimumi:   {np.min(residuals):+.4f}s")
print(f"   Maksimumi:  {np.max(residuals):+.4f}s")

print("\n" + "=" * 65)
# ═══════════════════════════════════════════════════════════════
# 1. NGARKO TË DHËNAT DHE MODELIN
# ═══════════════════════════════════════════════════════════════
print("Duke ngarkuar të dhënat...")
df_raw = pd.read_csv('data/f1_lap_data_train_full.csv')
df_clean = clean_raw_laps(df_raw)
df_features = create_advanced_features(df_clean)
X, y = prepare_X_y(df_features)

# Ndarja identike me train_script.py për konsistencë
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Test set: {len(X_test)} mostra")

# ═══════════════════════════════════════════════════════════════
# 2. NGARKO MODELIN E TRAJNUAR
# ═══════════════════════════════════════════════════════════════
print("Duke ngarkuar modelin XGBoost...")
model = joblib.load('models_saved/XGBoost.pkl')

# ═══════════════════════════════════════════════════════════════
# 3. PARASHIKO KOHËT
# ═══════════════════════════════════════════════════════════════
y_pred = model.predict(X_test)

# Metrikat
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMetrikat e performancës:")
print(f"  RMSE: {rmse:.4f} sekonda")
print(f"  MAE:  {mae:.4f} sekonda")
print(f"  R²:   {r2:.4f}")

# ═══════════════════════════════════════════════════════════════
# 4. PËRGATIT TË DHËNAT PËR GRAFIK
# ═══════════════════════════════════════════════════════════════
y_test_arr = np.array(y_test)
y_pred_arr = np.array(y_pred)

# Krijo një nën-mostër për vizualizim (për të mos mbingarkuar grafikun)
sample_size = min(3000, len(y_test_arr))
np.random.seed(42)
sample_idx = np.random.choice(len(y_test_arr), size=sample_size, replace=False)

y_test_sample = y_test_arr[sample_idx]
y_pred_sample = y_pred_arr[sample_idx]

# Residuals
residuals = y_test_arr - y_pred_arr

# ═══════════════════════════════════════════════════════════════
# 5. KRIJO FIGURËN
# ═══════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 10))

# Layout me GridSpec: 2 rreshta, 2 kolona
gs = fig.add_gridspec(2, 2, height_ratios=[3, 2],
                      hspace=0.35, wspace=0.25)

# ═══════════════════════════════════════════════════════════════
# GRAFIKU 1 (Lart-Majtas): Scatter Predicted vs Actual
# ═══════════════════════════════════════════════════════════════
ax1 = fig.add_subplot(gs[0, 0])

# Scatter me transparencë
scatter = ax1.scatter(
    y_test_sample, y_pred_sample,
    alpha=0.3, s=15, c='#0090FF',
    edgecolors='none', label='Parashikimet'
)

# Vija ideale (y = x) — perfekte
min_val = min(y_test_arr.min(), y_pred_arr.min()) - 1
max_val = max(y_test_arr.max(), y_pred_arr.max()) + 1

ax1.plot(
    [min_val, max_val], [min_val, max_val],
    'k--', linewidth=2, label='Vija ideale (y = x)'
)

# Vija e regresionit
z = np.polyfit(y_test_sample, y_pred_sample, 1)
p = np.poly1d(z)
x_line = np.linspace(min_val, max_val, 100)
ax1.plot(
    x_line, p(x_line),
    color='#FF1801', linewidth=2.5,
    label=f'Regresioni (y = {z[0]:.3f}x + {z[1]:.2f})'
)

# Zona ±1 sekondë (toleranca)
ax1.fill_between(
    [min_val, max_val],
    [min_val - 1, max_val - 1],
    [min_val + 1, max_val + 1],
    color='#00A650', alpha=0.1,
    label='Zona ±1s tolerancë'
)

ax1.set_xlabel('Koha aktuale e xhiros (sekonda)',
               fontsize=12, fontweight='bold')
ax1.set_ylabel('Koha e parashikuar (sekonda)',
               fontsize=12, fontweight='bold')
ax1.set_title(f'Parashikuar vs. Aktual\nRMSE = {rmse:.3f}s | R² = {r2:.3f}',
              fontsize=13, fontweight='bold')
ax1.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(min_val, max_val)
ax1.set_ylim(min_val, max_val)

# Rendi i boshteve të barabartë
ax1.set_aspect('equal', adjustable='box')

# ═══════════════════════════════════════════════════════════════
# GRAFIKU 2 (Lart-Djathtas): Hexbin plot (densiteti)
# ═══════════════════════════════════════════════════════════════
ax2 = fig.add_subplot(gs[0, 1])

hb = ax2.hexbin(
    y_test_arr, y_pred_arr,
    gridsize=50, cmap='YlOrRd',
    mincnt=1, edgecolors='none'
)

ax2.plot(
    [min_val, max_val], [min_val, max_val],
    'k--', linewidth=2, label='Vija ideale'
)

ax2.set_xlabel('Koha aktuale e xhiros (sekonda)',
               fontsize=12, fontweight='bold')
ax2.set_ylabel('Koha e parashikuar (sekonda)',
               fontsize=12, fontweight='bold')
ax2.set_title(f'Densiteti i Parashikimeve\nMAE = {mae:.3f}s | Mostra = {len(y_test_arr)}',
              fontsize=13, fontweight='bold')
ax2.legend(loc='upper left', fontsize=10, framealpha=0.9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(min_val, max_val)
ax2.set_ylim(min_val, max_val)

cbar = plt.colorbar(hb, ax=ax2, shrink=0.8)
cbar.set_label('Numri i pikave', fontsize=10)

# ═══════════════════════════════════════════════════════════════
# GRAFIKU 3 (Poshtë-Majtas): Histogrami i residualeve
# ═══════════════════════════════════════════════════════════════
ax3 = fig.add_subplot(gs[1, 0])

ax3.hist(
    residuals,
    bins=80, color='#00A650',
    edgecolor='black', alpha=0.75
)

# Vija mesatare
mean_res = np.mean(residuals)
ax3.axvline(
    mean_res, color='#FF1801',
    linestyle='--', linewidth=2.5,
    label=f'Mesatarja = {mean_res:.4f}s'
)

# Vija zero
ax3.axvline(0, color='black', linestyle='-',
            linewidth=1, alpha=0.5)

# Shënim për devijimin standard
std_res = np.std(residuals)
ax3.axvspan(
    mean_res - std_res, mean_res + std_res,
    alpha=0.15, color='#FFD700',
    label=f'±1σ = {std_res:.3f}s'
)

ax3.set_xlabel('Residuali (Aktual − Parashikuar) në sekonda',
               fontsize=12, fontweight='bold')
ax3.set_ylabel('Frekuenca', fontsize=12, fontweight='bold')
ax3.set_title(f'Shpërndarja e Gabimeve\n'
              f'Mesatarja = {mean_res:.4f}s | σ = {std_res:.4f}s',
              fontsize=13, fontweight='bold')
ax3.legend(loc='upper right', fontsize=10, framealpha=0.9)
ax3.grid(True, alpha=0.3, axis='y')
ax3.set_xlim(-3, 3)

# ═══════════════════════════════════════════════════════════════
# GRAFIKU 4 (Poshtë-Djathtas): Box plot i gabimeve
# ═══════════════════════════════════════════════════════════════
ax4 = fig.add_subplot(gs[1, 1])

abs_errors = np.abs(residuals)

# Krijo kategori për saktësinë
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

bars = ax4.barh(categories, counts, color=colors,
                edgecolor='black', linewidth=1.5)

# Shfaq përqindjet
for bar, count, pct in zip(bars, counts, percentages):
    ax4.text(
        bar.get_width() + max(counts) * 0.01,
        bar.get_y() + bar.get_height() / 2,
        f'{count:,} ({pct:.1f}%)',
        va='center', fontsize=10, fontweight='bold'
    )

ax4.set_xlabel('Numri i parashikimeve', fontsize=12, fontweight='bold')
ax4.set_title(f'Shpërndarja e Saktësisë\n'
              f'{percentages[0] + percentages[1]:.1f}% brenda ±0.3s',
              fontsize=13, fontweight='bold')
ax4.grid(True, alpha=0.3, axis='x')
ax4.invert_yaxis()

# ═══════════════════════════════════════════════════════════════
# TITULLI KRYESOR
# ═══════════════════════════════════════════════════════════════
plt.suptitle(
    'Figura 8. Krahasimi i Kohës së Parashikuar vs. Kohës Aktuale '
    'për Modelin XGBoost',
    fontsize=15, fontweight='bold', y=0.995
)

plt.tight_layout()

# ═══════════════════════════════════════════════════════════════
# RUAJ FIGURËN
# ═══════════════════════════════════════════════════════════════
os.makedirs('docs/figures', exist_ok=True)
output_path = 'docs/figures/figura_8_predicted_vs_actual.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"\n✅ Figura u ruajt në {output_path}")

# ═══════════════════════════════════════════════════════════════
# STATISTIKA SHTESË PËR TEZË
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("STATISTIKA TË DETAJUARA PËR TEZË")
print("=" * 65)

# Brenda tolerancës
within_01 = np.mean(abs_errors < 0.1) * 100
within_03 = np.mean(abs_errors < 0.3) * 100
within_05 = np.mean(abs_errors < 0.5) * 100
within_10 = np.mean(abs_errors < 1.0) * 100

print(f"\n📊 SAKTËSIA E PARASHIKIMIT:")
print(f"   Brenda ±0.1s: {within_01:.2f}%")
print(f"   Brenda ±0.3s: {within_03:.2f}%")
print(f"   Brenda ±0.5s: {within_05:.2f}%")
print(f"   Brenda ±1.0s: {within_10:.2f}%")

print(f"\n📈 METRIKAT KRYESORE:")
print(f"   RMSE: {rmse:.4f} sekonda")
print(f"   MAE:  {mae:.4f} sekonda")
print(f"   R²:   {r2:.4f}")

print(f"\n📉 RESIDUALËT:")
print(f"   Mesatarja:  {mean_res:+.4f}s")
print(f"   Dev. std:   {std_res:.4f}s")
print(f"   Minimumi:   {np.min(residuals):+.4f}s")
print(f"   Maksimumi:  {np.max(residuals):+.4f}s")

print("\n" + "=" * 65)