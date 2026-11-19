"""
Gjeneron Figurën 7: Rëndësia e karakteristikave për modelin XGBoost.
Ekzekuto: python docs/generate_figura_7.py
"""
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ═══════════════════════════════════════════════════════════════
# 1. NGARKO MODELIN E TRAJNUAR
# ═══════════════════════════════════════════════════════════════
print("Duke ngarkuar modelin XGBoost...")

try:
    model = joblib.load('models_saved/XGBoost.pkl')
    feature_names = joblib.load('models_saved/feature_columns.pkl')
    print(f"✅ Modeli u ngarkua. {len(feature_names)} karakteristika.")
except FileNotFoundError as e:
    print(f"❌ Gabim: {e}")
    print("Ekzekuto 'python train_script.py' fillimisht.")
    exit(1)

# ═══════════════════════════════════════════════════════════════
# 2. NXJER RËNDËSINË E KARAKTERISTIKAVE
# ═══════════════════════════════════════════════════════════════
importances = model.feature_importances_

# Krijo DataFrame dhe rendit
df_imp = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values('Importance', ascending=False).reset_index(drop=True)

# Normalizo në përqindje
df_imp['Percentage'] = (df_imp['Importance'] / df_imp['Importance'].sum()) * 100

# Përkthe emrat për qartësi
feature_labels = {
    'LapNumber': 'Numri i Xhiros',
    'LapNumber_Squared': 'Xhiroja² (evolucioni)',
    'TyreAge': 'Mosha e Gomës',
    'Position': 'Pozicioni në Garë',
    'Position_Normalized': 'Pozicioni (normalizuar)',
    'TrackTemp': 'Temperatura e Asfaltit',
    'FuelLoad': 'Ngarkesa e Karburantit',
    'TyreDegradation': 'Degradimi i Gomës',
    'PitStopCount': 'Numri i Pit-Stopeve',
    'Tyre_SOFT': 'Goma SOFT',
    'Tyre_MEDIUM': 'Goma MEDIUM',
    'Tyre_HARD': 'Goma HARD',
    'Tyre_INTERMEDIATE': 'Goma INTERMEDIATE',
    'Tyre_WET': 'Goma WET',
    'Tyre_SUPERSOFT': 'Goma SUPERSOFT',
    'Tyre_ULTRASOFT': 'Goma ULTRASOFT',
    'Tyre_HYPERSOFT': 'Goma HYPERSOFT',
}

df_imp['Label'] = df_imp['Feature'].map(feature_labels).fillna(df_imp['Feature'])

# Merr top 15 (ose të gjitha nëse janë më pak)
df_plot = df_imp.head(15).copy()

# ═══════════════════════════════════════════════════════════════
# 3. KRIJO FIGURËN
# ═══════════════════════════════════════════════════════════════
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8),
                                gridspec_kw={'width_ratios': [2, 1]})

# ─────────────────────────────────────────────────────────────
# GRAFIKU I MAJTË: Horizontal bar chart
# ─────────────────────────────────────────────────────────────
colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.9, len(df_plot)))

bars = ax1.barh(
    range(len(df_plot)),
    df_plot['Percentage'],
    color=colors,
    edgecolor='black',
    linewidth=1.2
)

# Etiketat
ax1.set_yticks(range(len(df_plot)))
ax1.set_yticklabels(df_plot['Label'], fontsize=11)
ax1.invert_yaxis()
ax1.set_xlabel('Rëndësia relative (%)', fontsize=12, fontweight='bold')
ax1.set_title('Top 15 Karakteristika më të Rëndësishme\npër Modelin XGBoost',
              fontsize=13, fontweight='bold')

# Vlerat mbi baret
for i, (bar, val) in enumerate(zip(bars, df_plot['Percentage'])):
    ax1.text(
        val + 0.5, bar.get_y() + bar.get_height() / 2,
        f'{val:.2f}%',
        va='center', fontsize=10, fontweight='bold'
    )

ax1.grid(True, axis='x', alpha=0.3, linestyle='--')

# ─────────────────────────────────────────────────────────────
# GRAFIKU I DJATHTË: Pie chart i grupeve
# ─────────────────────────────────────────────────────────────
# Grupo në kategori
def categorize(feature):
    if feature in ['TyreAge', 'TyreDegradation']:
        return 'Gomat'
    elif feature in ['FuelLoad']:
        return 'Karburanti'
    elif feature in ['LapNumber', 'LapNumber_Squared']:
        return 'Evolucioni i Pistës'
    elif feature in ['Position', 'Position_Normalized']:
        return 'Pozicioni'
    elif feature in ['TrackTemp']:
        return 'Kushtet e Motit'
    elif feature == 'PitStopCount':
        return 'Strategjia'
    elif feature.startswith('Tyre_'):
        return 'Përbërja e Gomave'
    else:
        return 'Të tjera'

df_imp['Category'] = df_imp['Feature'].apply(categorize)
cat_totals = df_imp.groupby('Category')['Percentage'].sum().sort_values(ascending=False)

# Pie chart
cat_colors = ['#FF1801', '#FFD700', '#00A650', '#0090FF',
              '#FF8C00', '#9B59B6', '#34495E', '#95A5A6']
wedges, texts, autotexts = ax2.pie(
    cat_totals.values,
    labels=cat_totals.index,
    autopct='%1.1f%%',
    startangle=90,
    colors=cat_colors[:len(cat_totals)],
    textprops={'fontsize': 10, 'fontweight': 'bold'},
    wedgeprops={'edgecolor': 'black', 'linewidth': 1.5}
)

for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('bold')
    autotext.set_fontsize(10)

ax2.set_title('Rëndësia e Grupuar\nsipas Kategorive',
              fontsize=13, fontweight='bold')

# ─────────────────────────────────────────────────────────────
# Titulli kryesor
# ─────────────────────────────────────────────────────────────
plt.suptitle(
    'Figura 7. Rëndësia e Karakteristikave (Feature Importance) për Modelin XGBoost',
    fontsize=14, fontweight='bold', y=1.02
)

plt.tight_layout()

# Ruaj
os.makedirs('docs/figures', exist_ok=True)
plt.savefig('docs/figures/figura_7_feature_importance.png',
            dpi=300, bbox_inches='tight')
plt.show()

print("✅ Figura u ruajt në docs/figures/figura_7_feature_importance.png")

# ═══════════════════════════════════════════════════════════════
# 4. PRINTO TABELËN PËR TEZË
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("TABELA E RËNDËSISË (për kopjim në tezë):")
print("=" * 60)
print(f"{'#':<4} {'Karakteristika':<35} {'Rëndësia (%)':<15}")
print("-" * 60)
for i, row in df_imp.head(15).iterrows():
    print(f"{i+1:<4} {row['Label']:<35} {row['Percentage']:>10.2f}%")
print("=" * 60)