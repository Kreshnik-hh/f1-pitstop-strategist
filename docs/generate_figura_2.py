"""
Gjeneron Figurën 2: Rëndësia e karakteristikave për modelin XGBoost.
TË GJITHA PËRBËRJET E GOMAVE (SOFT, MEDIUM, HARD) bashkohen në NJË grup
të vetëm "Përbërja e Gomave", edhe në bar chart edhe në pie chart.
Ekzekuto: python docs/generate_figura_2.py
"""
import sys
import os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ═══════════════════════════════════════════════════════════════
# 1. NGARKO MODELIN
# ═══════════════════════════════════════════════════════════════
print("Duke ngarkuar modelin XGBoost...")
model = joblib.load('models_saved/XGBoost.pkl')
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
# Të gjitha features që fillojnë me "Tyre_" bashkohen në "Përbërja e Gomave"
# ═══════════════════════════════════════════════════════════════

# Gjej të gjitha features e gomave
tyre_features = [f for f in df_imp['Feature'] if f.startswith('Tyre_')]

print(f"\n🔧 Duke bashkuar {len(tyre_features)} përbërje gomash:")
for f in tyre_features:
    imp = df_imp.loc[df_imp['Feature'] == f, 'Importance'].values[0]
    print(f"   - {f} (importance: {imp:.4f})")

# Llogarit rëndësinë totale të të gjitha gomave
total_tyre_importance = df_imp.loc[
    df_imp['Feature'].isin(tyre_features), 'Importance'
].sum()

# Fshij të gjitha features e gomave individuale
df_imp = df_imp[~df_imp['Feature'].isin(tyre_features)].copy()

# Shto NJË rresht të vetëm për "Përbërja e Gomave"
new_row = pd.DataFrame({
    'Feature': ['Tyre_GROUPED'],
    'Importance': [total_tyre_importance]
})
df_imp = pd.concat([df_imp, new_row], ignore_index=True)

print(f"\n✅ U bashkuan në 'Përbërja e Gomave' (importance totale: {total_tyre_importance:.4f})")

# Ri-rendit dhe rillogarit përqindjet
df_imp = df_imp.sort_values('Importance', ascending=False).reset_index(drop=True)
df_imp['Percentage'] = (df_imp['Importance'] / df_imp['Importance'].sum()) * 100

# Merr top 15 (ose sa ka)
df_plot = df_imp.head(15).copy()

# ═══════════════════════════════════════════════════════════════
# 4. PËRKTHIMET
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
    'Tyre_GROUPED': 'Përbërja e Gomave',
}
df_plot['Label'] = df_plot['Feature'].map(translations).fillna(df_plot['Feature'])

# ═══════════════════════════════════════════════════════════════
# 5. KRIJO FIGURËN
# ═══════════════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8),
                                gridspec_kw={'width_ratios': [2, 1]})

# ─────────────────────────────────────────────────────────────
# GRAFIKU I MAJTË: Bar chart
# ─────────────────────────────────────────────────────────────
# Cakto ngjyra të veçanta për "Përbërja e Gomave"
bar_colors = []
for feat in df_plot['Feature']:
    if feat == 'Tyre_GROUPED':
        bar_colors.append('#8B4513')  # Kafe për gomat
    else:
        bar_colors.append('#0090FF')  # Blu për karakteristikat e tjera

bars = ax1.barh(range(len(df_plot)), df_plot['Percentage'],
                color=bar_colors, edgecolor='black', linewidth=1.2)

ax1.set_yticks(range(len(df_plot)))
ax1.set_yticklabels(df_plot['Label'], fontsize=11)
ax1.invert_yaxis()
ax1.set_xlabel('Rëndësia relative (%)', fontsize=12, fontweight='bold')
ax1.set_title('Top 15 Karakteristika më të Rëndësishme\n(Modeli XGBoost)',
              fontsize=13, fontweight='bold')

for i, (bar, val) in enumerate(zip(bars, df_plot['Percentage'])):
    ax1.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
             f'{val:.2f}%', va='center', fontsize=10, fontweight='bold')

ax1.grid(True, axis='x', alpha=0.3)

# ─────────────────────────────────────────────────────────────
# GRAFIKU I DJATHTË: Pie chart i grupeve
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
    if f == 'Tyre_GROUPED':
        return 'Përbërja e Gomave'
    return 'Të tjera'

df_imp['Category'] = df_imp['Feature'].apply(categorize)
cat_totals = df_imp.groupby('Category')['Percentage'].sum().sort_values(ascending=False)

cat_colors = ['#FF1801', '#FFD700', '#00A650', '#0090FF',
              '#FF8C00', '#8B4513', '#34495E', '#95A5A6']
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
    'Figura 2. Rëndësia e Karakteristikave për Modelin XGBoost',
    fontsize=14, fontweight='bold', y=1.02
)

plt.tight_layout()

# ═══════════════════════════════════════════════════════════════
# 6. RUAJ FIGURËN
# ═══════════════════════════════════════════════════════════════
os.makedirs('docs/figures', exist_ok=True)
output_path = 'docs/figures/figura_2_feature_importance.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.show()

print(f"\n✅ Figura u ruajt në {output_path}")

# ═══════════════════════════════════════════════════════════════
# 7. PRINTO VLERAT E SAKTA PËR TEZË
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("VLERAT E SAKTA PËR TEZË (§6.2 dhe §7.2):")
print("=" * 65)
print(f"{'#':<4} {'Karakteristika':<32} {'Rëndësia':<12}")
print("-" * 65)
for i, row in df_imp.head(15).iterrows():
    print(f"{i+1:<4} {row['Label']:<32} {row['Percentage']:>8.2f}%")
print("=" * 65)

# Statistika shtesë
print("\n📊 RËNDËSIA SIPAS KATEGORIVE:")
print("-" * 65)
for cat, pct in cat_totals.items():
    print(f"   {cat:<25} {pct:>8.2f}%")
print("=" * 65)