
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import fastf1
import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.utils.fastf1_setup import setup_fastf1
from src.strategy.simulator import PitStopSimulator
from src.utils.time_formatter import (
    format_lap_time,
    format_gap,
    format_total_race_time,
)


st.set_page_config(
    page_title="PitStop AI Strategist",
    page_icon="🏎️",
    layout="wide"
)


setup_fastf1()


BIAS_S_PER_LAP = -1.498  # s/xhiro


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

st.sidebar.header("Parametrat e Garës")
year = st.sidebar.selectbox("Sezoni", list(range(2018, 2026)), index=6)
gp = st.sidebar.selectbox(
    "Gara",
    ['Monaco', 'Monza', 'Silverstone', 'Spa', 'Hungary',
     'Austria', 'Bahrain', 'Australia', 'Japan', 'USA']
)

if feature_cols:
    st.sidebar.success(f"✅ Modeli u ngarkua ")


tab1, tab2, tab3 = st.tabs(["📊 Analiza e Të Dhënave", "🔮 Parashikimi", "🎯 Strategjia"])



with tab1:
    st.header("📊 Analiza e Të Dhënave Historike")

    if st.button("Ngarko të dhënat e garës"):
        with st.spinner("Duke shkarkuar të dhënat..."):
            try:
                session = fastf1.get_session(year, gp, 'R')
                session.load(telemetry=False, weather=True, laps=True)
                laps = session.laps

                col1, col2, col3 = st.columns(3)
                col1.metric("Xhiro totale", len(laps))
                col2.metric("Pilotë", len(laps['Driver'].unique()))

                fastest = laps['LapTime'].min()
                fastest_sec = fastest.total_seconds()
                col3.metric("Xhiro më e shpejtë", format_lap_time(fastest_sec))

                st.subheader("📈 Shpërndarja e kohëve të xhirove")

                df_plot = laps[['Driver', 'LapTime']].dropna().copy()
                df_plot['LapTime_sec'] = df_plot['LapTime'].dt.total_seconds()

                fig = px.box(
                    df_plot, x='Driver', y='LapTime_sec',
                    title="Kohët e xhirove sipas pilotit",
                    labels={'LapTime_sec': 'Koha', 'Driver': 'Piloti'}
                )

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

                st.subheader("🏆 Top 10 xhirot më të shpejta")

                top10 = laps[['Driver', 'LapNumber', 'LapTime', 'Compound']].dropna(
                    subset=['LapTime']
                ).nsmallest(10, 'LapTime').copy()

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

                st.subheader("⏱️ Koha mesatare e xhirove sipas pilotit")

                avg_times = laps.groupby('Driver')['LapTime'].mean().dropna()
                avg_df = pd.DataFrame({
                    'Piloti': avg_times.index,
                    'Koha mesatare': avg_times.apply(
                        lambda t: format_lap_time(t.total_seconds())
                    ),
                    'Në sekonda': avg_times.apply(
                        lambda t: round(t.total_seconds(), 3)
                    )
                }).sort_values('Në sekonda').reset_index(drop=True)

                st.dataframe(avg_df, use_container_width=True, hide_index=True)

                st.subheader("📊 Statistika të tjera")

                s1, s2, s3 = st.columns(3)
                avg_lap = df_plot['LapTime_sec'].mean()
                s1.metric("Koha mesatare e xhiros", format_lap_time(avg_lap))
                slowest = df_plot['LapTime_sec'].max()
                s2.metric("Xhiroja më e ngadaltë", format_lap_time(slowest))
                std_lap = df_plot['LapTime_sec'].std()
                s3.metric("Devijimi standard", f"±{std_lap:.3f}s")

            except Exception as e:
                st.error(f"Gabim: {e}")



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

            pred = model.predict(X_input)[0] + BIAS_S_PER_LAP

            st.markdown("---")
            st.subheader("📊 Rezultati i Parashikimit")

            c1, c2 = st.columns(2)
            c1.metric("⏱️ Koha e parashikuar", format_lap_time(pred))
            c2.metric("📐 Në sekonda", f"{pred:.3f}s")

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
                col.metric(label, format_lap_time(pred), delta=format_gap(delta))

    else:
        st.warning("Modeli nuk u ngarkua. Ekzekuto train_script.py fillimisht.")



with tab3:
    st.header("🎯 Optimizimi i Strategjisë")

    if model is not None:
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            total_laps = st.number_input("Xhiro totale të garës", 50, 80, 70)
        with col_b:
            track_temp_opt = st.slider("Temperatura e asfaltit", 20, 50, 35)
        with col_c:
            initial_pos = st.number_input("Pozicioni fillestar", 1, 20, 10)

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

        custom_sc_lap = None
        if 'Safety Car i personalizuar' in scenario_options:
            custom_sc_lap = st.number_input(
                "Xhiroja e Safety Car të personalizuar",
                5, total_laps - 5, 35
            )

        if st.button("🚀 Kërko Strategjitë Optimale", type="primary"):

            simulator = PitStopSimulator(
                model, scaler, feature_cols,
                bias=BIAS_S_PER_LAP
            )

            with st.spinner("Duke gjetur strategjinë optimale..."):
                optimal = simulator.find_optimal(
                    total_laps,
                    track_temp=track_temp_opt,
                    initial_pos=initial_pos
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


            st.markdown("---")
            st.subheader("📊 Konfirmimi: Strategjia Optimale vs. 3 Alternativa")

            optimal_compounds = optimal['compounds']
            optimal_pit_laps = optimal['pit_laps']

            all_alternative_candidates = [
                {'name': 'Alternativa A', 'compounds': ['SOFT', 'HARD'], 'pit_laps': [30]},
                {'name': 'Alternativa B', 'compounds': ['MEDIUM', 'HARD'], 'pit_laps': [25]},
                {'name': 'Alternativa C', 'compounds': ['SOFT', 'MEDIUM', 'HARD'], 'pit_laps': [20, 50]},
                {'name': 'Alternativa D', 'compounds': ['MEDIUM', 'SOFT'], 'pit_laps': [35]},
                {'name': 'Alternativa E', 'compounds': ['HARD', 'SOFT'], 'pit_laps': [40]},
                {'name': 'Alternativa F', 'compounds': ['SOFT', 'MEDIUM', 'SOFT'], 'pit_laps': [22, 48]},
            ]

            alternatives = []
            for alt in all_alternative_candidates:
                if (alt['compounds'] == optimal_compounds and
                        alt['pit_laps'] == optimal_pit_laps):
                    continue
                if len(set(alt['compounds'])) < 2:
                    continue
                if any(p >= total_laps or p < 5 for p in alt['pit_laps']):
                    continue
                if len(alt['pit_laps']) > 1:
                    if any(alt['pit_laps'][i] >= alt['pit_laps'][i + 1]
                           for i in range(len(alt['pit_laps']) - 1)):
                        continue
                alternatives.append(alt)
                if len(alternatives) >= 3:
                    break

            comparison_rows = []

            comparison_rows.append({
                'Strategjia': '⭐ OPTIMALE',
                'Komponimi': ' → '.join(optimal['compounds']),
                'Pit-stops': ', '.join(map(str, optimal['pit_laps'])),
                'Koha totale': format_total_race_time(optimal['total_time']),
                'Delta vs Optimale': '—',
                '_total_sec': optimal['total_time'],
            })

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

            comparison_rows.sort(key=lambda x: x['_total_sec'])
            medals = ['🥇', '🥈', '🥉', '4️⃣', '5️⃣']
            for i, row in enumerate(comparison_rows):
                row['Renditja'] = medals[i] if i < len(medals) else f'{i + 1}️⃣'

            df_comparison = pd.DataFrame(comparison_rows)[
                ['Renditja', 'Strategjia', 'Komponimi', 'Pit-stops',
                 'Koha totale', 'Delta vs Optimale']
            ]

            st.dataframe(df_comparison, use_container_width=True, hide_index=True)


    else:
        st.warning("Modeli nuk u ngarkua. Ekzekuto train_script.py fillimisht.")