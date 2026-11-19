"""
Gjeneron Figurën 2: Rëndësia e karakteristikave për modelin XGBoost.
Të gjitha përbërjet e gomave (SOFT/MEDIUM/HARD/...) grupohen në NJË feature.
Ruajtur si reports/figura_2_feature_importance.png (300 DPI, gati për diplomë).
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ─────────────────────────────────────────────────────────────
# 1. NGARKO MODELIN DHE KOLONAT
# ─────────────────────────────────────────────────────────────
MODEL_PATH    = 'models_saved/XGBoost.pkl'
FEATURES_PATH = 'models_saved/feature_columns.pkl'
OUTPUT_DIR    = 'reports'
OUTPUT_FILE   = os.path.join(OUTPUT_DIR, 'figura_2_feature_importance.png')

os.makedirs(OUTPUT_DIR, exist_ok=True)

model        = joblib.load(MODEL_PATH)
feature_cols = joblib.load(FEATURES_PATH)
importances  = model.feature_importances_

# ─────────────────────────────────────────────────────────────
# 2. EMRA TË LEXUESHËM + GRUPIM
# ─────────────────────────────────────────────────────────────
DISPLAY_NAMES = {
    'LapNumber':            'Xhiroja aktuale',
    'LapNumber_Squared':    'Xhiroja² (evolucioni i pistës)',
    'TyreAge':              'Mosha e gomave',
    'Position':             'Pozicioni në garë',
    'Position_Normalized':  'Pozicioni (i normalizuar)',
    'TrackTemp':            'Temperatura e asfaltit',
    'FuelLoad':             'Ngarkesa e karburantit',
    'TyreDegradation':      'Degradimi i gomave',
    'PitStopCount':         'Numri i pit-stopeve',
    'SafetyCar':            'Safety Car / VSC',
}

# Këto kolona do të bashkohen në një feature të vetme
TYRE_PREFIX = 'Tyre_'

CATEGORY_MAP = {
    'Xhiroja aktuale':                      'Progresi i garës',
    'Xhiroja² (evolucioni i pistës)':       'Progresi i garës',
    'Pozicioni në garë':                    'Pozicioni',
    'Pozicioni (i normalizuar)':            'Pozicioni',
    'Mosha e gomave':                       'Gomat',
    'Degradimi i gomave':                   'Gomat',
    'Përbërja e gomave':                    'Gomat',
    'Temperatura e asfaltit':               'Kushtet',
    'Ngarkesa e karburantit':               'Kushtet',
    'Numri i pit-stopeve':                  'Ngjarjet',
    'Safety Car / VSC':                     'Ngjarjet',
}

CATEGORY_COLORS = {
    'Gomat':              '#FF1801',   # F1 red
    'Kushtet':            '#0090FF',   # blue
    'Progresi i garës':   '#00A650',   # green
    'Ngjarjet':           '#FFD700',   # gold
    'Pozicioni':          '#9B59B6',   # purple
    'Të tjera':           '#888888',   # grey
}

# ─────────────────────────────────────────────────────────────
# 3. NDËRTO DATAFRAME + BASHKO TË GJITHA GOMAT
# ─────────────────────────────────────────────────────────────
df = pd.DataFrame({
    'feature':    feature_cols,
    'importance': importances,
})

# Ndarja: features normale vs. one-hot tyre columns
is_tyre = df['feature'].str.startswith(TYRE_PREFIX)

df_normal = df[~is_tyre].copy()
df_tyres  = df[is_tyre].copy()

# Bashko importancat e të gjitha gomave në një vlerë të vetme
tyre_importance_sum = df_tyres['importance'].sum()

df_normal = pd.concat([
    df_normal,
    pd.DataFrame([{
        'feature':    'Përbërja e gomave',
        'importance': tyre_importance_sum,
    }])
], ignore_index=True)

# Normalizo në përqindje
df_normal['importance_pct'] = 100 * df_normal['importance'] / df_normal['importance'].sum()

df_normal['label']    = df_normal['feature'].map(lambda f: DISPLAY_NAMES.get(f, f))
df_normal['category'] = df_normal['label'].map(lambda l: CATEGORY_MAP.get(l, 'Të tjera'))
df_normal['color']    = df_normal['category'].map(CATEGORY_COLORS)

# Rendit në mënyrë rritëse (barh e vizaton nga poshtë-lart)
df = df_normal.sort_values('importance_pct', ascending=True).reset_index(drop=True)

# ─────────────────────────────────────────────────────────────
# 4. KRIJO FIGURËN
# ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(11, 7), dpi=300)

bars = ax.barh(
    df['label'],
    df['importance_pct'],
    color=df['color'],
    edgecolor='white',
    linewidth=0.8,
    height=0.72
)

for bar, val in zip(bars, df['importance_pct']):
    ax.text(
        val + 0.35,
        bar.get_y() + bar.get_height() / 2,
        f'{val:.2f}%',
        va='center',
        ha='left',
        fontsize=10,
        fontweight='bold',
        color='#222222'
    )

# ─────────────────────────────────────────────────────────────
# 5. STILIZIMI
# ─────────────────────────────────────────────────────────────
ax.set_xlabel('Rëndësia relative (%)', fontsize=12, fontweight='bold')
ax.set_title(
    'Figura 2. Rëndësia e karakteristikave për modelin XGBoost',
    fontsize=13, fontweight='bold', pad=14
)
ax.set_xlim(0, df['importance_pct'].max() * 1.18)
ax.grid(axis='x', linestyle='--', alpha=0.35)
ax.set_axisbelow(True)

for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)

ax.tick_params(axis='y', labelsize=11)
ax.tick_params(axis='x', labelsize=10)

# ─────────────────────────────────────────────────────────────
# 6. LEGJENDA
# ─────────────────────────────────────────────────────────────
used_categories = df['category'].unique().tolist()
preferred_order = ['Gomat', 'Kushtet', 'Progresi i garës', 'Ngjarjet', 'Pozicioni', 'Të tjera']
used_categories = [c for c in preferred_order if c in used_categories]

legend_patches = [
    mpatches.Patch(color=CATEGORY_COLORS[c], label=c)
    for c in used_categories
]
ax.legend(
    handles=legend_patches,
    title='Kategoria',
    loc='lower right',
    fontsize=10,
    title_fontsize=11,
    frameon=True,
    framealpha=0.95
)

plt.tight_layout()

# ─────────────────────────────────────────────────────────────
# 7. RUAJ
# ─────────────────────────────────────────────────────────────
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✅ Figura u ruajt: {OUTPUT_FILE}")

# ─────────────────────────────────────────────────────────────
# 8. PRINTO TABELËN (kopjoje direkt në §6.2 dhe §7.2!)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("TABELA E RËNDËSISË (Gomat të bashkuara)")
print("=" * 60)
table = df.sort_values('importance_pct', ascending=False)[
    ['label', 'category', 'importance_pct']
].reset_index(drop=True)
table.index = table.index + 1
table.columns = ['Karakteristika', 'Kategoria', 'Rëndësia (%)']
print(table.to_string(float_format=lambda x: f'{x:.2f}'))

print("\n" + "=" * 60)
print("PËRMBLEDHJE SIPAS KATEGORIVE")
print("=" * 60)
cat_totals = df.groupby('category')['importance_pct'].sum().sort_values(ascending=False)
for cat, val in cat_totals.items():
    print(f"  {cat:22s}: {val:6.2f}%")