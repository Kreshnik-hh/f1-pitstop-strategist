"""
Gjeneron Figurën 2: Rëndësia e Karakteristikave për Modelin Random Forest.
Kombinon BAR CHART (majtas) dhe PIE CHART (djathtas) në NJË imazh.
Ekzekuto: python docs/generate_figura_2.py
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

# ═══════════════════════════════════════════════════════════════
# 1. NGARKO MODELIN RANDOM FOREST
# ═══════════════════════════════════════════════════════════════
print("Duke ngarkuar modelin Random Forest...")
model = joblib.load('models_saved/RandomForest.pkl')
feature_names = joblib.load('models_saved/feature_columns.pkl')

# ═══════════════════════════════════════════════════════════════
# 2. NXIRR RËNDËSINË
# ═══════════════════════════════════════════════════════════════
importances = model.feature_importances_
df_imp = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
})

# ═══════════════════════════════════════════════════════════════
# 3. BASHKO TË GJITHA PËRBËRJET E GOMAVE NË NJË GRUP
# ═══════════════════════════════════════════════════════════════
tyre_features = [f for f in df_imp['Feature'] if f.startswith('Tyre_')]
total_tyre_importance = df_imp.loc[df_imp['Feature'].isin(tyre_features), 'Importance'].sum()

# Fshij gomat individuale dhe shto një rresht të vetëm
df_imp = df_imp[~df_imp['Feature'].isin(tyre_features)].copy()
new_row = pd.DataFrame({'Feature': ['Tyre_GROUPED'], 'Importance': [total_tyre_importance]})
df_imp = pd.concat([df_imp, new_row], ignore_index=True)

# Sorto dhe rillogarit përqindjet
df_imp = df_imp.sort_values('Importance', ascending=False).reset_index(drop=True)
df_imp['Percentage'] = (df_imp['Importance'] / df_imp['Importance'].sum()) * 100

# ═══════════════════════════════════════════════════════════════
# 4. PËRKTHIMET (aplikohen PARA se të bëhet df_plot)
# ═══════════════════════════════════════════════════════════════
translations = {
    'LapNumber': 'Numri i Xhiros',
    'LapNumber_Squared': 'Xhiroja²',
    'TyreAge': 'Mosha e Gomës',
    'Position': 'Pozicioni',
    'Position_Normalized': 'Pozicioni (norm.)',
    'TrackTemp': 'Temperatura e Asfaltit',
    'FuelLoad': 'Karburanti',
    'TyreDegradation': 'Degradimi i Gomës',
    'PitStopCount': 'Nr. Pit-Stopeve',
    'StintBaselinePace': 'Ritmi Bazë i Stintit',
    'SafetyCar': 'SafetyCar',
    'Tyre_GROUPED': 'Përbërja e Gomave',
}

# ✅ KORRIGJIMI: apliko 'Label' në df_imp, jo vetëm në df_plot
df_imp['Label'] = df_imp['Feature'].map(translations).fillna(df_imp['Feature'])

# Merr top 15 (tani përmban edhe 'Label')
df_plot = df_imp.head(15).copy()

# ═══════════════════════════════════════════════════════════════
# 5. KRIJO FIGURËN
# ═══════════════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8),
                                gridspec_kw={'width_ratios': [2, 1]})

# ─────────────────────────────────────────────────────────────
# GRAFIKU I MAJTË: Bar Chart
# ─────────────────────────────────────────────────────────────
bar_colors = []
for feat in df_plot['Feature']:
    if feat == 'Tyre_GROUPED':
        bar_colors.append('#8B4513')  # Kafe për gomat
    else:
        bar_colors.append('#0090FF')  # Blu për të tjerat

bars = ax1.barh(range(len(df_plot)), df_plot['Percentage'],
                color=bar_colors, edgecolor='black', linewidth=1.2)

ax1.set_yticks(range(len(df_plot)))
ax1.set_yticklabels(df_plot['Label'], fontsize=11)
ax1.invert_yaxis()
ax1.set_xlabel('Rëndësia relative (%)', fontsize=12, fontweight='bold')
ax1.set_title('Top 15 Karakteristika më të Rëndësishme\n(Modeli Random Forest)',
              fontsize=13, fontweight='bold')

# Vlerat mbi bare
for i, (bar, val) in enumerate(zip(bars, df_plot['Percentage'])):
    ax1.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
             f'{val:.2f}%', va='center', fontsize=10, fontweight='bold')

ax1.grid(True, axis='x', alpha=0.3)

# ─────────────────────────────────────────────────────────────
# GRAFIKU I DJATHTË: Pie Chart
# ─────────────────────────────────────────────────────────────
def categorize(f):
    if f in ['TyreAge', 'TyreDegradation']:
        return 'Gomat'
    if f == 'FuelLoad':
        return 'Karburanti'
    if f in ['LapNumber', 'LapNumber_Squared']:
        return 'Evolucioni i Pistës'
    if f in ['Position', 'Position_Normalized']:
        return 'Pozicioni'
    if f == 'TrackTemp':
        return 'Kushtet e Motit'
    if f == 'PitStopCount':
        return 'Strategjia'
    if f == 'StintBaselinePace':
        return 'Ritmi Bazë'
    if f == 'SafetyCar':
        return 'Ngjarjet'
    if f == 'Tyre_GROUPED':
        return 'Përbërja e Gomave'
    return 'Të tjera'

df_imp['Category'] = df_imp['Feature'].apply(categorize)
cat_totals = df_imp.groupby('Category')['Percentage'].sum().sort_values(ascending=False)

cat_colors = ['#FF1801', '#FFD700', '#00A650', '#0090FF',
              '#FF8C00', '#8B4513', '#34495E', '#95A5A6', '#DC143C']
wedges, texts, autotexts = ax2.pie(
    cat_totals.values,
    labels=cat_totals.index,
    autopct='%1.1f%%',
    startangle=90,
    colors=cat_colors[:len(cat_totals)],
    textprops={'fontsize': 10, 'fontweight': 'bold'},
    wedgeprops={'edgecolor': 'black', 'linewidth': 1.5}
)

for at in autotexts:
    at.set_color('white')
    at.set_fontweight('bold')
    at.set_fontsize(10)

ax2.set_title('Rëndësia e Grupuar\nsipas Kategorive',
              fontsize=13, fontweight='bold')

# ─────────────────────────────────────────────────────────────
# Titulli kryesor
# ─────────────────────────────────────────────────────────────
plt.suptitle(
    'Figura 2. Rëndësia e Karakteristikave për Modelin Random Forest',
    fontsize=14, fontweight='bold', y=1.02
)

plt.tight_layout()

# ═══════════════════════════════════════════════════════════════
# 6. RUAJ FIGURËN
# ═══════════════════════════════════════════════════════════════
os.makedirs('outputs', exist_ok=True)
output_path = 'outputs/Figura_2_RandomForest.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✅ Figura u ruajt në {output_path}")
print("\n📋 PËRDOR KËTË SKEDAR PËR FIGURËN 2 NË WORD:")
print(f"   📁 {output_path}")

# ═══════════════════════════════════════════════════════════════
# 7. PRINTO VLERAT E SAKTA (për §7.2 në tezë)
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("VLERAT E SAKTA PËR TEZË (§7.2):")
print("=" * 65)
print(f"{'#':<4} {'Karakteristika':<30} {'Rëndësia':<12}")
print("-" * 65)

# ✅ KORRIGJIMI: iteroni mbi df_plot (që ka 'Label'), jo df_imp.head(15)
for i, row in df_plot.iterrows():
    print(f"{i+1:<4} {row['Label']:<30} {row['Percentage']:>8.2f}%")

print("=" * 65)