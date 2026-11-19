"""
Exports per-race backtest results as a Word-friendly table.
"""
import sys, os
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

os.makedirs('outputs', exist_ok=True)
df = pd.read_csv('outputs/Tabela_3_raw.csv')

def fmt_hms(s):
    h = int(s // 3600); m = int((s % 3600) // 60); sec = s % 60
    return f"{h}:{m:02d}:{sec:06.3f}"

df['Baseline'] = df['Baseline_s'].apply(fmt_hms)
df['Recommended'] = df['Recommended_s'].apply(fmt_hms)
df['Delta'] = df['Delta_s'].apply(lambda x: f"{x:+.3f}")
df['Improved'] = df['Improved'].map({True: '✅', False: '❌'})
df['Per_lap'] = (df['Delta_s'] / df['TotalLaps']).apply(lambda x: f"{x:+.4f}")

out = df[['Year', 'GP', 'TotalLaps', 'Baseline', 'Recommended', 'Delta', 'Per_lap', 'Improved']]
out.columns = ['Sezoni', 'Gara', 'Xhiro', 'Baza', 'Rekomanduar', 'Delta (s)', 'Delta/xhiro (s)', 'Statusi']

print(out.to_string(index=False))
out.to_csv('outputs/per_race_results.csv', index=False)
print("\n→ Saved to outputs/per_race_results.csv")
