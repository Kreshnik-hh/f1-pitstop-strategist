import sys, os
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import joblib
import fastf1
import numpy as np
import pandas as pd
from src.utils.fastf1_setup import setup_fastf1
from src.features.feature_engineer import clean_raw_laps, create_advanced_features, prepare_X_y
from src.strategy.simulator import PitStopSimulator

os.makedirs('outputs', exist_ok=True)
setup_fastf1()

model  = joblib.load('models_saved/XGBoost.pkl')
scaler = joblib.load('models_saved/scaler.pkl')
cols   = joblib.load('models_saved/feature_columns.pkl')

# ─── 1. Llogaritja e Bias-it VETËM mbi Validation (2023) ───
print("Duke llogaritur bias-in e modelit mbi validimin (2023)...")
df_raw  = pd.read_csv('data/f1_lap_data_train_full.csv')
df_feat = create_advanced_features(clean_raw_laps(df_raw))
X, y    = prepare_X_y(df_feat)

val_mask = df_feat['Year'] == 2023
y_val = y[val_mask].values
y_pred_val = model.predict(X[val_mask])
bias = float((y_val - y_pred_val).mean())
print(f"  Bias (2023) = {bias:+.3f} s/xhiro\n")

class BiasCorrectedSimulator(PitStopSimulator):
    def __init__(self, model, scaler, feature_columns, bias):
        super().__init__(model, scaler, feature_columns)
        self.bias = bias
    def predict_lap(self, *a, **kw):
        return super().predict_lap(*a, **kw) + self.bias

sim = BiasCorrectedSimulator(model, scaler, cols, bias)

# ─── 2. Testimi i strategjive mbi Test (2024-2025) ───
TEST_RACES = [
    (2024, 'Bahrain'), (2024, 'Monaco'), (2024, 'Monza'),
    (2024, 'Silverstone'), (2024, 'Spa'), (2024, 'Hungary'),
    (2024, 'Austria'), (2024, 'Japan'),
    (2025, 'Bahrain'), (2025, 'Monaco'), (2025, 'Monza'),
]

records = []

for year, gp in TEST_RACES:
    try:
        print(f"→ {year} {gp}")
        sess = fastf1.get_session(year, gp, 'R')
        sess.load(telemetry=False, weather=True, laps=True)
        laps = sess.laps.dropna(subset=['LapTime'])
        if laps.empty: continue
        total_laps = int(laps['LapNumber'].max())
        if total_laps < 40: continue

        winner_row = sess.results.sort_values('Position').iloc[0]
        winner = winner_row['Abbreviation']
        wl = laps[laps['Driver'] == winner].sort_values('LapNumber')
        win_pit_laps = wl[wl['PitInTime'].notna()]['LapNumber'].astype(int).tolist()
        win_compounds = wl.groupby('Stint')['Compound'].first().tolist()

        A_time = sim.simulate_strategy(total_laps, ['MEDIUM', 'HARD'], [total_laps // 2], initial_pos=10, track_temp=35)
        B_time = sim.simulate_strategy(total_laps, ['SOFT', 'MEDIUM', 'HARD'], [total_laps // 3, 2 * total_laps // 3], initial_pos=10, track_temp=35)

        C_time = None
        if len(win_pit_laps) + 1 == len(win_compounds):
            try:
                C_time = sim.simulate_strategy(total_laps, win_compounds, win_pit_laps, initial_pos=10, track_temp=35)
            except Exception:
                C_time = None

        opt = sim.find_optimal(total_laps, track_temp=35)
        if not opt:
            print("  ⚠ find_optimal failed")
            continue

        rec = opt['total_time']
        candidates = [t for t in [A_time, B_time, C_time] if t is not None]
        if not candidates: continue

        baseline = min(candidates)
        baseline_tag = ['A', 'B', 'C'][[A_time, B_time, C_time].index(baseline)]
        delta = baseline - rec

        records.append({
            'Year': year, 'GP': gp, 'Winner': winner, 'TotalLaps': total_laps,
            'Baseline_s': baseline, 'Recommended_s': rec,
            'Delta_s': delta, 'Improved': delta > 0,
        })

    except Exception as e:
        print(f"  ⚠ skip: {e}")
        continue

if not records:
    print("No data."); sys.exit(1)

df = pd.DataFrame(records)
df.to_csv('outputs/Tabela_3_raw.csv', index=False)

total_races     = len(df)
improved        = int(df['Improved'].sum())
avg_baseline    = df['Baseline_s'].mean()
avg_recomm      = df['Recommended_s'].mean()
avg_delta_total = avg_baseline - avg_recomm
df['Delta_per_lap'] = df['Delta_s'] / df['TotalLaps']
avg_delta_perlap = df['Delta_per_lap'].mean()

def fmt_hms(s):
    sign = "-" if s < 0 else ""
    s = abs(s)
    h = int(s // 3600); m = int((s % 3600) // 60); sec = s % 60
    return f"{sign}{h}h {m:02d}m {sec:06.3f}s"

print("\n" + "=" * 60)
print("TABELA 3 — OPTIMIZIM vs. STRATEGJI BAZË (2024-2025)")
print("=" * 60)
print(f"Bias i korrigjuar (nga 2023)         : {bias:+.3f} s/xhiro")
print(f"Garë të testuara (2024-2025)         : {total_races}")
print(f"Koha mesatare (Bazë)                 : {fmt_hms(avg_baseline)}")
print(f"Koha mesatare (Rekomanduar)          : {fmt_hms(avg_recomm)}")
print(f"Përmirësimi total                    : {fmt_hms(avg_delta_total)}")
print(f"Përmirësimi mesatar për xhiro        : {avg_delta_perlap:+.4f} s")
print(f"Raste me përmirësim                  : {improved}/{total_races} ({improved/total_races*100:.1f}%)")
print("=" * 60)