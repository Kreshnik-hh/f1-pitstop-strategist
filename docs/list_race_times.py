"""
Liston të gjitha garat e Formula 1 të renditura sipas kohës totale.
Version i përditësuar me trajtim më të mirë të gabimeve dhe kolonave.
Ekzekuto: python docs/list_race_times.py
"""
import sys
import os
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

import fastf1
import pandas as pd
from src.utils.fastf1_setup import setup_fastf1

# ═══════════════════════════════════════════════════════════════
# KONFIGURIMI
# ═══════════════════════════════════════════════════════════════
SEZONET = range(2024, 2025)   # FILLO me vetëm 1 sezon për testim
SESSION_TYPE = 'R'
TOP_N = None

# ═══════════════════════════════════════════════════════════════
setup_fastf1()

print("=" * 90)
print(f"LISTA E GARAVE SIPAS KOHËS TOTALE ({list(SEZONET)[0]}–{list(SEZONET)[-1]})")
print("=" * 90)

results = []

for year in SEZONET:
    print(f"\n📅 Sezoni {year}")

    try:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
    except Exception as e:
        print(f"   ⚠️  Nuk u lexua kalendari: {e}")
        continue

    # Gjej emrin e saktë të kolonës së garës
    name_col = None
    for candidate in ['EventName', 'Location', 'OfficialEventName', 'Country']:
        if candidate in schedule.columns:
            name_col = candidate
            break

    if name_col is None:
        print(f"   ❌ Nuk u gjet kolona e emrit të garës!")
        continue

    print(f"   (kolona e emrit: '{name_col}')")

    for _, event in schedule.iterrows():
        gp_name = event[name_col]
        round_num = event['RoundNumber']

        try:
            session = fastf1.get_session(year, round_num, SESSION_TYPE)
            session.load(telemetry=False, weather=False, laps=True)  # laps=True!

            # Kontrollo rezultatet
            if session.results is None or session.results.empty:
                print(f"   ⚠️  {gp_name}: rezultate të munguara")
                continue

            # Gjej fituesin (duke trajtuar Position si string ose int)
            pos_col = session.results['Position']
            try:
                pos_numeric = pd.to_numeric(pos_col, errors='coerce')
                winner_mask = pos_numeric == 1
            except Exception:
                winner_mask = pos_col == 1

            winner_df = session.results[winner_mask]
            if winner_df.empty:
                print(f"   ⚠️  {gp_name}: nuk u gjet fituesi")
                continue

            winner = winner_df.iloc[0]

            # Merr kohën e fituesit — provo kolonën 'Time' së pari
            total_time = winner.get('Time', None)

            if pd.isna(total_time) or total_time is None:
                # Fallback: përdor xhiron e fundit të fituesit
                try:
                    driver_abbr = winner['Abbreviation']
                    winner_laps = session.laps.pick_driver(driver_abbr)
                    if len(winner_laps) > 0:
                        last_lap = winner_laps.iloc[-1]
                        # Koha kumulative (nëse ekziston)
                        total_time = last_lap.get('Time', None)
                except Exception:
                    pass

            # Skip nëse akoma mungon
            if total_time is None or pd.isna(total_time):
                print(f"   ⚠️  {gp_name}: koha e fituesit mungon")
                continue

            total_seconds = total_time.total_seconds()

            results.append({
                'Sezoni': year,
                'Xhiro': round_num,
                'Gara': gp_name,
                'Fituesi': winner['Abbreviation'],
                'Ekipi': winner.get('TeamName', 'N/A'),
                'Koha totale': total_seconds,
                'Koha (formatuar)': str(total_time).split()[-1][:12],
            })

            print(f"   ✅ {gp_name:<40} {str(total_time).split()[-1][:12]}  ({winner['Abbreviation']})")

        except Exception as e:
            print(f"   ❌ {gp_name}: {e}")
            continue

# ═══════════════════════════════════════════════════════════════
if not results:
    print("\n" + "=" * 90)
    print("⚠️  NUK U GJET ASNJË GARË")
    print("=" * 90)
    print("\n💡 Zgjidhjet e mundshme:")
    print("   1. Ekzekuto 'python docs/debug_race_times.py' për diagnozë")
    print("   2. Kontrollo nëse cache-i është i korruptuar:")
    print("      from src.utils.fastf1_setup import clear_cache; clear_cache()")
    print("   3. Provo vetëm me 1 sezon: SEZONET = range(2024, 2025)")
    print("   4. Kontrollo lidhjen me internetin")
    sys.exit(1)

# Renditja
df = pd.DataFrame(results)
df = df.sort_values('Koha totale').reset_index(drop=True)

# Shfaq
print("\n\n" + "=" * 90)
print("RENDITJA E GARAVE (nga më e shkurtra në më e gjata)")
print("=" * 90)

df_display = df.copy()
df_display.insert(0, 'Renditja', range(1, len(df_display) + 1))
df_display = df_display.drop(columns=['Koha totale'])

if TOP_N:
    df_display = df_display.head(TOP_N)

print(df_display.to_string(index=False))
print("=" * 90)

# Statistika
print("\n📊 STATISTIKA:")
print("-" * 90)
print(f"   Totali i garave:      {len(df)}")
print(f"   Koha më e shkurtër:   {df['Koha (formatuar)'].iloc[0]}")
print(f"   Koha më e gjatë:      {df['Koha (formatuar)'].iloc[-1]}")
print(f"   Koha mesatare:        {df['Koha totale'].mean():.2f} sekonda")
print(f"   Devijimi standard:    {df['Koha totale'].std():.2f} sekonda")
print("=" * 90)

# Ruaj
os.makedirs('data', exist_ok=True)
output_path = 'data/race_times_ranked.csv'
df.to_csv(output_path, index=False)
print(f"\n✅ Rezultatet u ruajtën në: {output_path}")