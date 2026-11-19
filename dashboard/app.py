"""
Dashboard-i i sistemit PitStop AI Strategist.
Ndërfaqja web për vizualizimin e rekomandimeve strategjike në Formula 1.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import fastf1
import sys
import os

# ═══════════════════════════════════════════════════════════
# Shto projektin në sys.path (VETËM NJË HERË!)
# ═══════════════════════════════════════════════════════════
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.fastf1_setup import setup_fastf1
from src.strategy.simulator import PitStopSimulator
from src.utils.time_formatter import (
    format_lap_time,
    format_gap,
    format_total_race_time,
)

# ═══════════════════════════════════════════════════════════
# set_page_config DUHET të jetë komanda e parë Streamlit!
# ═══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="PitStop AI Strategist",
    page_icon="🏎️",
    layout="wide"
)

# ═══════════════════════════════════════════════════════════
# Tani aktivizo cache-in e FastF1 (idempotent, i lirë)
# ═══════════════════════════════════════════════════════════
setup_fastf1()

# ============================================================
# NGARKIMI I MODELEVE
# ============================================================
@st.cache_resource
def load_saved_models():
    try:
        model = joblib.load('models_saved/XGBoost.pkl')
        scaler = joblib.load('models_saved/scaler.pkl')
        feature_cols = joblib.load('models_saved/feature_columns.pkl')
        return model, scaler, feature_cols
    except Exception as e:
        st.error(f"Gabim në ngarkimin e modeleve: {e}")
        return None, None, None


model, scaler, feature_cols = load_saved_models()

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.header("Parametrat e Garës")
year = st.sidebar.selectbox("Sezoni", list(range(2018, 2026)), index=6)
gp = st.sidebar.selectbox(
    "Gara",
    ['Monaco', 'Monza', 'Silverstone', 'Spa', 'Hungary',
     'Austria', 'Bahrain', 'Australia', 'Japan', 'USA']
)

if feature_cols:
    st.sidebar.success(f"✅ Modeli u ngarkua ")

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3 = st.tabs(["📊 Analiza e Të Dhënave", "🔮 Parashikimi", "🎯 Strategjia"])


# ============================================================
# TAB 1 - ANALIZA E TË DHËNAVE
# ============================================================
with tab1:
    st.header("📊 Analiza e Të Dhënave Historike")

    if st.button("Ngarko të dhënat e garës"):
        with st.spinner("Duke shkarkuar të dhënat..."):
            try:
                session = fastf1.get_session(year, gp, 'R')
                session.load(telemetry=False, weather=True, laps=True)
                laps = session.laps

                # ══════════════════════════════════════════════════
                # METRIKAT KRYESORE
                # ══════════════════════════════════════════════════
                col1, col2, col3 = st.columns(3)
                col1.metric("Xhiro totale", len(laps))
                col2.metric("Pilotë", len(laps['Driver'].unique()))

                fastest = laps['LapTime'].min()
                fastest_sec = fastest.total_seconds()
                # ✅ FORMAT: 1:23.203
                col3.metric("Xhiro më e shpejtë", format_lap_time(fastest_sec))

                # ══════════════════════════════════════════════════
                # GRAFIKU I BOXPLOT
                # ══════════════════════════════════════════════════
                st.subheader("📈 Shpërndarja e kohëve të xhirove")

                df_plot = laps[['Driver', 'LapTime']].dropna().copy()
                df_plot['LapTime_sec'] = df_plot['LapTime'].dt.total_seconds()

                fig = px.box(
                    df_plot, x='Driver', y='LapTime_sec',
                    title="Kohët e xhirove sipas pilotit",
                    labels={'LapTime_sec': 'Koha', 'Driver': 'Piloti'}
                )

                # ✅ Konverto aksin Y në format M:SS.mmm
                fig.update_yaxes(
                    tickvals=np.arange(
                        df_plot['LapTime_sec'].min() - 2,
                        df_plot['LapTime_sec'].max() + 2,
                        2
                    ),
                    ticktext=[
                        format_lap_time(v) for v in np.arange(
                            df_plot['LapTime_sec'].min() - 2,
                            df_plot['LapTime_sec'].max() + 2,
                            2
                        )
                    ]
                )
                st.plotly_chart(fig, use_container_width=True)

                # ══════════════════════════════════════════════════
                # TOP 10 XHIROT MË TË SHPEJTA
                # ══════════════════════════════════════════════════
                st.subheader("🏆 Top 10 xhirot më të shpejta")

                top10 = laps[['Driver', 'LapNumber', 'LapTime', 'Compound']].dropna(
                    subset=['LapTime']
                ).nsmallest(10, 'LapTime').copy()

                # ✅ Formato kohën në M:SS.mmm
                top10['Koha'] = top10['LapTime'].apply(
                    lambda t: format_lap_time(t.total_seconds())
                )
                top10 = top10.rename(columns={
                    'Driver': 'Piloti',
                    'LapNumber': 'Xhiro',
                    'Compound': 'Goma'
                })
                st.dataframe(
                    top10[['Piloti', 'Xhiro', 'Koha', 'Goma']],
                    use_container_width=True,
                    hide_index=True
                )

                # ══════════════════════════════════════════════════
                # KOHËT MESATARE PËR PILOT
                # ══════════════════════════════════════════════════
                st.subheader("⏱️ Koha mesatare e xhirove sipas pilotit")

                avg_times = laps.groupby('Driver')['LapTime'].mean().dropna()
                avg_df = pd.DataFrame({
                    'Piloti': avg_times.index,
                    # ✅ Formato kohën mesatare në M:SS.mmm
                    'Koha mesatare': avg_times.apply(
                        lambda t: format_lap_time(t.total_seconds())
                    ),
                    'Në sekonda': avg_times.apply(
                        lambda t: round(t.total_seconds(), 3)
                    )
                }).sort_values('Në sekonda').reset_index(drop=True)

                st.dataframe(avg_df, use_container_width=True, hide_index=True)

                # ══════════════════════════════════════════════════
                # STATISTIKA TË TJERA
                # ══════════════════════════════════════════════════
                st.subheader("📊 Statistika të tjera")

                s1, s2, s3 = st.columns(3)

                # Koha mesatare e garës
                avg_lap = df_plot['LapTime_sec'].mean()
                s1.metric("Koha mesatare e xhiros", format_lap_time(avg_lap))

                # Xhiroja më e ngadaltë (pa pit-out)
                slowest = df_plot['LapTime_sec'].max()
                s2.metric("Xhiroja më e ngadaltë", format_lap_time(slowest))

                # Devijimi standard
                std_lap = df_plot['LapTime_sec'].std()
                s3.metric("Devijimi standard", f"±{std_lap:.3f}s")

            except Exception as e:
                st.error(f"Gabim: {e}")


# ============================================================
# TAB 2 - PARASHIKIMI
# ============================================================
with tab2:
    st.header("🔮 Parashikimi i Kohës së Xhiros")

    if model is not None:
        col1, col2 = st.columns(2)
        with col1:
            lap_num = st.number_input("Xhiroja", 1, 70, 30)
            tyre_age = st.number_input("Mosha e gomave", 0, 40, 5)
            compound = st.selectbox("Përbërja", ['SOFT', 'MEDIUM', 'HARD'])
        with col2:
            position = st.number_input("Pozicioni", 1, 20, 10)
            track_temp = st.number_input("Temp. Asfalti (°C)", 20, 50, 35)
            fuel_load = st.number_input("Karburanti (kg)", 0, 100, 50)

        if st.button("Parashiko"):
            # Krijo inputin
            input_data = {
                'LapNumber': lap_num,
                'LapNumber_Squared': lap_num ** 2,
                'TyreAge': tyre_age,
                'Position': position,
                'Position_Normalized': position / 20,
                'TrackTemp': track_temp,
                'FuelLoad': fuel_load,
                'TyreDegradation': tyre_age * 0.04,
                'PitStopCount': 0,
                'SafetyCar': 0
            }
            for col in feature_cols:
                if col.startswith('Tyre_'):
                    compound_name = col.replace('Tyre_', '')
                    input_data[col] = 1 if compound == compound_name else 0

            X_input = pd.DataFrame([input_data])
            for col in feature_cols:
                if col not in X_input.columns:
                    X_input[col] = 0
            X_input = X_input[feature_cols].fillna(0)

            pred = model.predict(X_input)[0]

            # ══════════════════════════════════════════════════
            # REZULTATI I PARASHIKIMIT
            # ══════════════════════════════════════════════════
            st.markdown("---")
            st.subheader("📊 Rezultati i Parashikimit")

            # ✅ Formato kohën në M:SS.mmm
            c1, c2 = st.columns(2)
            c1.metric("⏱️ Koha e parashikuar", format_lap_time(pred))
            c2.metric("📐 Në sekonda", f"{pred:.3f}s")

            # Deltat ndaj referencave të ndryshme
            st.markdown("### 📏 Diferenca nga referencat")

            ref_col1, ref_col2, ref_col3 = st.columns(3)
            references = {
                "Xhiro e shpejtë (80s)": 80.0,
                "Xhiro mesatare (90s)": 90.0,
                "Xhiro e ngadaltë (100s)": 100.0
            }
            for col, (label, ref) in zip(
                [ref_col1, ref_col2, ref_col3], references.items()
            ):
                delta = pred - ref
                # ✅ Formato delta me shenjë
                col.metric(label, format_lap_time(pred), delta=format_gap(delta))

    else:
        st.warning("Modeli nuk u ngarkua. Ekzekuto train_script.py fillimisht.")


# ============================================================
# TAB 3 - STRATEGJIA (I ZGJERUAR)
# ============================================================
with tab3:
    st.header("🎯 Optimizimi i Strategjisë")

    if model is not None:
        # ─────────────────────────────────────────────────────
        # PARAMETRAT E GARËS
        # ─────────────────────────────────────────────────────
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            total_laps = st.number_input("Xhiro totale të garës", 50, 80, 70)
        with col_b:
            track_temp_opt = st.slider("Temperatura e asfaltit", 20, 50, 35)
        with col_c:
            initial_pos = st.number_input("Pozicioni fillestar", 1, 20, 10)

        # ─────────────────────────────────────────────────────
        # KONFIGURIMI I SKENARËVE
        # ─────────────────────────────────────────────────────
        st.markdown("### ⚙️ Konfigurimi i Skenarëve")

        scenario_options = st.multiselect(
            "Zgjidh skenarët që dëshiron t'i shohësh:",
            options=[
                'Normal',
                'Safety Car — Herët (xhiro 20)',
                'Safety Car — Mes (xhiro 40)',
                'Safety Car — Vonë (xhiro 55)',
                'Red Flag / Aksident (xhiro 30)',
                'Safety Car i personalizuar'
            ],
            default=['Normal', 'Safety Car — Mes (xhiro 40)']
        )

        # SC i personalizuar
        custom_sc_lap = None
        if 'Safety Car i personalizuar' in scenario_options:
            custom_sc_lap = st.number_input(
                "Xhiroja e Safety Car të personalizuar",
                5, total_laps - 5, 35
            )

        # ─────────────────────────────────────────────────────
        # BUTONI KRYESOR
        # ─────────────────────────────────────────────────────
        if st.button("🚀 Kërko Strategjitë Optimale", type="primary"):
            simulator = PitStopSimulator(model, scaler, feature_cols)

            # ─────────────────────────────────────────────────
            # 1. STRATEGJIA KRYESORE (NORMAL)
            # ─────────────────────────────────────────────────
            with st.spinner("Duke gjetur strategjinë optimale..."):
                optimal = simulator.find_optimal(
                    total_laps,
                    track_temp=track_temp_opt
                )

            if not optimal:
                st.error("Nuk u gjet asnjë strategji.")
                st.stop()

            st.markdown("---")
            st.subheader("🏁 Strategjia Kryesore (Garë Normale)")

            total_seconds = optimal['total_time']
            avg_per_lap = total_seconds / total_laps

            st.success(
                f"✅ **{' → '.join(optimal['compounds'])}** — "
                f"Pit-stop në xhirot **{optimal['pit_laps']}**"
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Koha totale e garës", format_total_race_time(total_seconds))
            m2.metric("Koha mesatare për xhiro", format_lap_time(avg_per_lap))
            m3.metric("Numri i pit-stopeve", len(optimal['pit_laps']))

            # ═══════════════════════════════════════════════════════════
            # ⭐ E RE: KRAHASIMI ME 3 STRATEGJI ALTERNATIVE
            # Konfirmon që strategjia e zgjedhur është vërtet më e mira
            # ═══════════════════════════════════════════════════════════
            st.markdown("---")
            st.subheader("📊 Konfirmimi: Strategjia Optimale vs. 3 Alternativa")
            st.caption(
                "Sistemi krahasojnë strategjinë e rekomanduar me 3 strategji të tjera "
                "të mundshme për të konfirmuar që zgjedhja është vërtet optimale."
            )

            # ─────────────────────────────────────────────────────────
            # Defino 3 strategjitë alternative
            # ─────────────────────────────────────────────────────────
            optimal_compounds = optimal['compounds']
            optimal_pit_laps = optimal['pit_laps']

            all_alternative_candidates = [
                {
                    'name': 'Alternativa A',
                    'compounds': ['SOFT', 'HARD'],
                    'pit_laps': [30],
                },
                {
                    'name': 'Alternativa B',
                    'compounds': ['MEDIUM', 'HARD'],
                    'pit_laps': [25],
                },
                {
                    'name': 'Alternativa C',
                    'compounds': ['SOFT', 'MEDIUM', 'HARD'],
                    'pit_laps': [20, 50],
                },
                {
                    'name': 'Alternativa D',
                    'compounds': ['MEDIUM', 'SOFT'],
                    'pit_laps': [35],
                },
                {
                    'name': 'Alternativa E',
                    'compounds': ['HARD', 'SOFT'],
                    'pit_laps': [40],
                },
                {
                    'name': 'Alternativa F',
                    'compounds': ['SOFT', 'MEDIUM', 'SOFT'],
                    'pit_laps': [22, 48],
                },
            ]

            # Filtro alternativat
            alternatives = []
            for alt in all_alternative_candidates:
                # Skip nëse është identike me optimalen
                if (alt['compounds'] == optimal_compounds and
                        alt['pit_laps'] == optimal_pit_laps):
                    continue

                # Skip nëse shkel rregullin e F1 (1 përbërje)
                if len(set(alt['compounds'])) < 2:
                    continue

                # Skip nëse pit_laps janë të pavlefshme
                if any(p >= total_laps or p < 5 for p in alt['pit_laps']):
                    continue

                # Skip nëse pit_laps nuk janë në rend rritës
                if len(alt['pit_laps']) > 1:
                    if any(alt['pit_laps'][i] >= alt['pit_laps'][i + 1]
                           for i in range(len(alt['pit_laps']) - 1)):
                        continue

                alternatives.append(alt)
                if len(alternatives) >= 3:
                    break

            # ─────────────────────────────────────────────────────────
            # Simulo çdo alternativë dhe krahaso me optimalen
            # ─────────────────────────────────────────────────────────
            comparison_rows = []

            # Shto strategjinë optimale
            comparison_rows.append({
                'Strategjia': '⭐ OPTIMALE',
                'Komponimi': ' → '.join(optimal['compounds']),
                'Pit-stops': ', '.join(map(str, optimal['pit_laps'])),
                'Koha totale': format_total_race_time(optimal['total_time']),
                'Delta vs Optimale': '—',
                '_total_sec': optimal['total_time'],
            })

            # Simulo çdo alternativë
            with st.spinner("Duke simuluar strategjitë alternative..."):
                for alt in alternatives:
                    try:
                        alt_time = simulator.simulate_strategy(
                            total_laps,
                            alt['compounds'],
                            alt['pit_laps'],
                            initial_pos=initial_pos,
                            track_temp=track_temp_opt
                        )
                        delta = alt_time - optimal['total_time']
                        comparison_rows.append({
                            'Strategjia': alt['name'],
                            'Komponimi': ' → '.join(alt['compounds']),
                            'Pit-stops': ', '.join(map(str, alt['pit_laps'])),
                            'Koha totale': format_total_race_time(alt_time),
                            'Delta vs Optimale': format_gap(delta),
                            '_total_sec': alt_time,
                        })
                    except Exception as e:
                        st.warning(f"Gabim në {alt['name']}: {e}")
                        continue

            # Rendit dhe cakto medaljet
            comparison_rows.sort(key=lambda x: x['_total_sec'])
            medals = ['🥇', '🥈', '🥉', '4️⃣', '5️⃣']
            for i, row in enumerate(comparison_rows):
                row['Renditja'] = medals[i] if i < len(medals) else f'{i + 1}️⃣'

            # Krijo DataFrame
            df_comparison = pd.DataFrame(comparison_rows)[
                ['Renditja', 'Strategjia', 'Komponimi', 'Pit-stops',
                 'Koha totale', 'Delta vs Optimale']
            ]

            # Shfaq tabelën
            st.dataframe(
                df_comparison,
                use_container_width=True,
                hide_index=True
            )

            # ─────────────────────────────────────────────────────────
            # Verifikim: konfirmo që optimalja është vërtet më e mira
            # ─────────────────────────────────────────────────────────
            is_truly_optimal = all(
                row['_total_sec'] >= optimal['total_time'] - 0.01
                for row in comparison_rows
            )

            if is_truly_optimal and len(comparison_rows) > 1:
                best_alt_delta = comparison_rows[1]['_total_sec'] - optimal['total_time']
                worst_alt_delta = comparison_rows[-1]['_total_sec'] - optimal['total_time']
                st.success(
                    f"✅ **Verifikuar:** Strategjia optimale është vërtet më e mira! "
                    f"Kursen nga **{format_gap(best_alt_delta)}** "
                    f"(ndaj alternativës më të mirë) deri në "
                    f"**{format_gap(worst_alt_delta)}** "
                    f"(ndaj alternativës më të dobët)."
                )
            else:
                st.warning(
                    "⚠️ Kujdes: U gjet një alternativë më e shpejtë se strategjia e rekomanduar!"
                )

            # ─────────────────────────────────────────────────────────
            # Grafiku krahasues me bare
            # ─────────────────────────────────────────────────────────
            st.markdown("#### 📈 Krahasimi Vizual")

            fig_compare = go.Figure(data=[
                go.Bar(
                    x=df_comparison['Strategjia'],
                    y=[row['_total_sec'] for row in comparison_rows],
                    marker_color=[
                        '#00A650' if 'OPTIMALE' in s else '#0090FF'
                        for s in df_comparison['Strategjia']
                    ],
                    text=df_comparison['Koha totale'],
                    textposition='outside',
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        "Koha: %{text}<br>"
                        "Komponimi: %{customdata[0]}<br>"
                        "Pit-stops: %{customdata[1]}<br>"
                        "<extra></extra>"
                    ),
                    customdata=df_comparison[['Komponimi', 'Pit-stops']].values
                )
            ])

            fig_compare.update_layout(
                title="Krahasimi i strategjisë optimale me 3 alternativa",
                xaxis_title="Strategjia",
                yaxis_title="Koha totale e garës",
                height=450,
                showlegend=False
            )

            # Formatimi i aksit Y me M:SS.mmm
            min_y = min(row['_total_sec'] for row in comparison_rows) - 20
            max_y = max(row['_total_sec'] for row in comparison_rows) + 20
            tick_vals = np.linspace(min_y, max_y, 6)
            fig_compare.update_yaxes(
                tickvals=tick_vals,
                ticktext=[format_total_race_time(v) for v in tick_vals]
            )

            st.plotly_chart(fig_compare, use_container_width=True)

            # ─────────────────────────────────────────────────
            # 2. KOHËT E PROJEKTUARA PËR ÇDO STINT
            # ─────────────────────────────────────────────────
            st.markdown("---")
            st.subheader("⏱️ Kohët e Projektuara për Çdo Stint")
            st.caption(
                "Këto janë kohët që piloti duhet të mbajë për t'ia dalë strategjia. "
                "Çdo xhiro është e projektuar bazuar në modelin e ML."
            )

            # Gjenero stint-et
            compounds_list = optimal['compounds']
            pit_laps = optimal['pit_laps']
            stint_boundaries = [1] + [p + 1 for p in pit_laps]
            stint_ends = pit_laps + [total_laps]

            all_stints = []
            stint_summaries = []

            for i, (comp, start, end) in enumerate(
                zip(compounds_list, stint_boundaries, stint_ends)
            ):
                # Projektimi i kohëve për stintin
                stint_df = simulator.project_stint(
                    start_lap=start,
                    end_lap=end,
                    compound=comp,
                    tyre_start_age=1,
                    initial_pos=initial_pos,
                    track_temp=track_temp_opt,
                    pitstop_count=i,
                    fuel_at_start=max(0, 100 - (start - 1) * 2.5)
                )

                summary = simulator.get_stint_summary(stint_df)
                summary['StintNumber'] = i + 1
                stint_summaries.append(summary)
                all_stints.append(stint_df)

            # ─────────────────────────────────────────────────
            # TABELA PËRMBLEDHËSE E STINTEVE
            # ─────────────────────────────────────────────────
            st.markdown("#### 📋 Përmbledhje e Stinteve")

            summary_rows = []
            for s in stint_summaries:
                summary_rows.append({
                    'Stint': s['StintNumber'],
                    'Goma': s['Compound'],
                    'Xhiro': f"{s['StartLap']} – {s['EndLap']} ({s['Laps']} laps)",
                    'Koha mesatare': format_lap_time(s['AvgTime']),
                    'Xhiroja më e shpejtë': format_lap_time(s['BestTime']),
                    'Xhiroja më e ngadaltë': format_lap_time(s['WorstTime']),
                    'Degradimi total': format_gap(s['Degradation']),
                    'Koha totale e stintit': format_total_race_time(s['TotalTime'])
                })
            st.dataframe(
                pd.DataFrame(summary_rows),
                use_container_width=True,
                hide_index=True
            )

            # ─────────────────────────────────────────────────
            # GRAFIKU I KOHËVE TË PROJEKTUARA
            # ─────────────────────────────────────────────────
            st.markdown("#### 📈 Evolucioni i Kohëve të Projektuara")

            # Bashko stint-et për grafik
            combined = pd.concat(all_stints, ignore_index=True)

            fig_proj = go.Figure()

            # Ngjyrat sipas gomës
            compound_colors = {
                'SOFT': '#FF1801',
                'MEDIUM': '#FFD700',
                'HARD': '#FFFFFF',
                'INTERMEDIATE': '#00A650',
                'WET': '#0067FF'
            }

            for s in stint_summaries:
                stint_data = combined[
                    (combined['Lap'] >= s['StartLap']) &
                    (combined['Lap'] <= s['EndLap'])
                ]
                fig_proj.add_trace(go.Scatter(
                    x=stint_data['Lap'],
                    y=stint_data['ProjectedLapTime'],
                    mode='lines+markers',
                    name=f"Stint {s['StintNumber']} ({s['Compound']})",
                    line=dict(
                        color=compound_colors.get(s['Compound'], '#888'),
                        width=3
                    ),
                    marker=dict(size=6),
                    hovertemplate=(
                        "<b>Xhiro %{x}</b><br>"
                        "Koha: %{customdata}<br>"
                        "<extra></extra>"
                    ),
                    customdata=stint_data['ProjectedLapTime'].apply(format_lap_time)
                ))

            # Vija vertikale për pit-stops
            for pit_lap in pit_laps:
                fig_proj.add_vline(
                    x=pit_lap,
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"PIT L{pit_lap}",
                    annotation_position="top"
                )

            fig_proj.update_layout(
                title="Kohët e Projektuara për Çdo Xhiro",
                xaxis_title="Xhiroja",
                yaxis_title="Koha e Xhiros",
                hovermode='x unified'
            )

            # Formatimi i aksit Y
            min_y = combined['ProjectedLapTime'].min() - 1
            max_y = combined['ProjectedLapTime'].max() + 1
            tick_vals = np.linspace(min_y, max_y, 8)
            fig_proj.update_yaxes(
                tickvals=tick_vals,
                ticktext=[format_lap_time(v) for v in tick_vals]
            )

            st.plotly_chart(fig_proj, use_container_width=True)

            # ─────────────────────────────────────────────────
            # 3. SKENARËT ALTERNATIVË (Safety Car, Aksident)
            # ─────────────────────────────────────────────────
            st.markdown("---")
            st.subheader("🚨 Skenarët Alternativë (Safety Car / Aksident)")
            st.caption(
                "Nëse ndodh një Safety Car ose aksident, strategjia optimale mund të ndryshojë. "
                "Sistemi rillogarit strategjinë për secilin skenar."
            )

            # Krijo dictionary e skenarëve
            scenario_params = {}
            if 'Normal' in scenario_options:
                scenario_params['Normal'] = {'sc_lap': None, 'sc_duration': 0}

            if 'Safety Car — Herët (xhiro 20)' in scenario_options:
                scenario_params['SC Herët (L20)'] = {'sc_lap': 20, 'sc_duration': 4}

            if 'Safety Car — Mes (xhiro 40)' in scenario_options:
                scenario_params['SC Mes (L40)'] = {'sc_lap': 40, 'sc_duration': 4}

            if 'Safety Car — Vonë (xhiro 55)' in scenario_options:
                scenario_params['SC Vonë (L55)'] = {'sc_lap': 55, 'sc_duration': 4}

            if 'Red Flag / Aksident (xhiro 30)' in scenario_options:
                scenario_params['Red Flag (L30)'] = {'sc_lap': 30, 'sc_duration': 8}

            if custom_sc_lap is not None:
                scenario_params[f'SC Custom (L{custom_sc_lap})'] = {
                    'sc_lap': custom_sc_lap, 'sc_duration': 4
                }

            # Llogarit çdo skenar
            scenario_results = {}
            with st.spinner("Duke simuluar skenarët alternativë..."):
                for name, params in scenario_params.items():
                    result = simulator.find_optimal(
                        total_laps,
                        track_temp=track_temp_opt,
                        sc_lap=params['sc_lap'],
                        sc_duration=params['sc_duration']
                    )
                    if result:
                        result['scenario'] = name
                        result['sc_lap'] = params['sc_lap']
                        scenario_results[name] = result

            # ─────────────────────────────────────────────────
            # TABELA KRAHASUESE E SKENARËVE
            # ─────────────────────────────────────────────────
            if scenario_results:
                baseline_time = scenario_results.get('Normal', {}).get(
                    'total_time', optimal['total_time']
                )

                scenario_rows = []
                for name, res in scenario_results.items():
                    delta = res['total_time'] - baseline_time
                    scenario_rows.append({
                        'Skenari': name,
                        'Strategjia': ' → '.join(res['compounds']),
                        'Pit-stops': ', '.join(map(str, res['pit_laps'])),
                        'SC': f"L{res['sc_lap']}" if res['sc_lap'] else '—',
                        'Koha totale': format_total_race_time(res['total_time']),
                        'Delta vs Normal': format_gap(delta) if name != 'Normal' else '—',
                        '_total_sec': res['total_time']
                    })

                df_scenarios = pd.DataFrame(scenario_rows).sort_values('_total_sec')
                st.dataframe(
                    df_scenarios.drop(columns=['_total_sec']),
                    use_container_width=True,
                    hide_index=True
                )

                # ─────────────────────────────────────────────────
                # GRAFIKU KRAHASUES I SKENARËVE
                # ─────────────────────────────────────────────────
                st.markdown("#### 📊 Krahasimi i Kohëve Totale")

                fig_scen = px.bar(
                    df_scenarios,
                    x='Skenari',
                    y='_total_sec',
                    color='Strategjia',
                    text='Koha totale',
                    title="Koha totale e garës sipas skenarit"
                )
                fig_scen.update_traces(textposition='outside')

                min_y = df_scenarios['_total_sec'].min() - 30
                max_y = df_scenarios['_total_sec'].max() + 30
                tick_vals = np.linspace(min_y, max_y, 8)
                fig_scen.update_yaxes(
                    tickvals=tick_vals,
                    ticktext=[format_lap_time(v) for v in tick_vals],
                    title="Koha totale e garës"
                )
                st.plotly_chart(fig_scen, use_container_width=True)

                # ─────────────────────────────────────────────────
                # DETAJET E ÇDO SKENARI
                # ─────────────────────────────────────────────────
                st.markdown("#### 🔍 Detajet e Skenarëve")

                for name, res in scenario_results.items():
                    with st.expander(f"📍 {name}"):
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Koha totale", format_total_race_time(res['total_time']))
                        col2.metric("Strategjia", ' → '.join(res['compounds']))
                        col3.metric("Pit-stops", str(res['pit_laps']))

                        if res['sc_lap']:
                            st.info(
                                f"⚠️ **Safety Car** del në xhiron **{res['sc_lap']}** "
                                f"dhe zgjat **{res['sc_duration']} xhiro**. "
                                f"Kjo ul kohën e humbur në pit nga "
                                f"~{simulator.pit_lane_time}s në ~{simulator.sc_pit_penalty}s."
                            )

                        # Projektimi i kohëve për këtë skenar
                        stint_bounds = [1] + [p + 1 for p in res['pit_laps']]
                        stint_ends_sc = res['pit_laps'] + [total_laps]

                        rows_sc = []
                        for i, (comp, start, end) in enumerate(
                            zip(res['compounds'], stint_bounds, stint_ends_sc)
                        ):
                            st_df = simulator.project_stint(
                                start_lap=start,
                                end_lap=end,
                                compound=comp,
                                initial_pos=initial_pos,
                                track_temp=track_temp_opt,
                                pitstop_count=i,
                                fuel_at_start=max(0, 100 - (start - 1) * 2.5)
                            )
                            summary_sc = simulator.get_stint_summary(st_df)
                            rows_sc.append({
                                'Stint': i + 1,
                                'Goma': comp,
                                'Xhiro': f"{start} – {end}",
                                'Mesatare': format_lap_time(summary_sc['AvgTime']),
                                'Më e shpejta': format_lap_time(summary_sc['BestTime']),
                                'Degradimi': format_gap(summary_sc['Degradation'])
                            })

                        st.dataframe(
                            pd.DataFrame(rows_sc),
                            use_container_width=True,
                            hide_index=True
                        )

                        # Rekomandimi
                        if name != 'Normal' and res['total_time'] < baseline_time:
                            st.success(
                                f"💡 Ky skenar është **{format_gap(baseline_time - res['total_time'])} "
                                f"më i shpejtë** se gara normale! Nëse ndodh SC, "
                                f"shfrytëzoje për pit-stop."
                            )
                        elif name != 'Normal':
                            st.warning(
                                f"⚠️ Në këtë skenar, strategjia optimale është "
                                f"**{format_gap(res['total_time'] - baseline_time)} më e ngadaltë**. "
                                f"Pit-stop gjatë SC nuk të favorizon."
                            )

    else:
        st.warning("Modeli nuk u ngarkua. Ekzekuto train_script.py fillimisht.")