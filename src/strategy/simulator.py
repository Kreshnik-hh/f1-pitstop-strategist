import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class PitStopSimulator:
    def __init__(self, model, scaler, feature_columns):
        self.model = model
        self.scaler = scaler
        self.feature_columns = feature_columns
        self.pit_lane_time = 22.0       # Koha e humbur në pit normal
        self.out_lap_penalty = 2.5      # Dënimi për xhiron e parë pas pit
        self.sc_time_multiplier = 1.4   # Koha e xhiros nën SC (~40% më e ngadaltë)
        self.sc_pit_penalty = 8.0       # Koha e humbur në pit gjatë SC

    # ═══════════════════════════════════════════════════════════
    # PARASHIKIMI I NJË XHIROJE TË VETME
    # ═══════════════════════════════════════════════════════════
    def predict_lap(self, lap_num, tyre_age, compound, position,
                    track_temp, fuel_load, pitstop_count, safety_car=0):
        features_dict = {
            'LapNumber': lap_num,
            'LapNumber_Squared': lap_num ** 2,
            'TyreAge': tyre_age,
            'Position': position,
            'Position_Normalized': position / 20.0,
            'TrackTemp': track_temp,
            'FuelLoad': fuel_load,
            'TyreDegradation': tyre_age * 0.04,
            'PitStopCount': pitstop_count,
            'SafetyCar': safety_car
        }

        for col in self.feature_columns:
            if col.startswith('Tyre_'):
                compound_name = col.replace('Tyre_', '')
                features_dict[col] = 1 if compound == compound_name else 0

        X = pd.DataFrame([features_dict])
        for col in self.feature_columns:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_columns].fillna(0)

        return self.model.predict(X)[0]

    # ═══════════════════════════════════════════════════════════
    # PROJEKTIMI I KOHËVE TË ÇDO XHIROJE TË NJË STINTI
    # ═══════════════════════════════════════════════════════════
    def project_stint(self, start_lap, end_lap, compound, tyre_start_age=1,
                      initial_pos=10, track_temp=30, pitstop_count=0,
                      fuel_at_start=100, safety_car=0):
        """
        Kthen një DataFrame me kohët e projektuara për çdo xhiro të stintit.
        """
        rows = []
        for lap in range(start_lap, end_lap + 1):
            tyre_age = tyre_start_age + (lap - start_lap)
            fuel_load = max(0, fuel_at_start - (lap - 1) * 2.5)

            lap_time = self.predict_lap(
                lap_num=lap,
                tyre_age=tyre_age,
                compound=compound,
                position=initial_pos,
                track_temp=track_temp,
                fuel_load=fuel_load,
                pitstop_count=pitstop_count,
                safety_car=safety_car
            )

            is_out_lap = (lap == start_lap and pitstop_count > 0)
            if is_out_lap:
                lap_time += self.out_lap_penalty

            rows.append({
                'Lap': lap,
                'TyreAge': tyre_age,
                'Compound': compound,
                'FuelLoad': round(fuel_load, 1),
                'ProjectedLapTime': lap_time,
                'IsOutLap': is_out_lap
            })

        return pd.DataFrame(rows)

    # ═══════════════════════════════════════════════════════════
    # PËRMBLEDHJE E STINTIT (MESATARE, BEST, WORST)
    # ═══════════════════════════════════════════════════════════
    def get_stint_summary(self, stint_df):
        """Kthen përmbledhjen statistikore për një stint."""
        times = stint_df['ProjectedLapTime'].values
        return {
            'Compound': stint_df['Compound'].iloc[0],
            'Laps': len(stint_df),
            'StartLap': int(stint_df['Lap'].min()),
            'EndLap': int(stint_df['Lap'].max()),
            'AvgTime': float(np.mean(times)),
            'BestTime': float(np.min(times)),
            'WorstTime': float(np.max(times)),
            'TotalTime': float(np.sum(times)),
            'Degradation': float(times[-1] - times[0]) if len(times) > 1 else 0.0
        }

    # ═══════════════════════════════════════════════════════════
    # SIMULIMI I STRATEGJISË ME MBËSHTETJE PËR SAFETY CAR
    # ═══════════════════════════════════════════════════════════
    def simulate_strategy(self, total_laps, compounds, pit_windows,
                              initial_pos=10, track_temp=30,
                              sc_lap=None, sc_duration=4,
                              vsc_lap=None, vsc_duration=3):
            """
            Simulon një strategji me mundësi Safety Car / VSC.
            - sc_lap: xhiroja kur del SC (ose None)
            - sc_duration: sa xhiro zgjat SC (default 4)
            - vsc_lap: xhiroja kur del VSC (ose None)
            - vsc_duration: sa xhiro zgjat VSC (default 3)
            """
            if len(compounds) != len(pit_windows) + 1:
                raise ValueError("Numri i përbërjeve duhet të jetë një më shumë se pit-stop-et.")

            total_time = 0
            stint_start_lap = 1
            fuel_start = 100

            sc_laps = set()
            if sc_lap is not None:
                sc_laps = set(range(sc_lap, sc_lap + sc_duration))

            vsc_laps = set()
            if vsc_lap is not None:
                vsc_laps = set(range(vsc_lap, vsc_lap + vsc_duration))

            for idx, pit_lap in enumerate(pit_windows + [total_laps + 1]):
                compound = compounds[idx]
                pitstop_count = idx

                for lap in range(stint_start_lap, pit_lap):
                    tyre_age = lap - stint_start_lap + 1
                    fuel_load = max(0, fuel_start - (lap - 1) * 2.5)

                    # Flag SC/VSC për modelin
                    safety_car_flag = 1 if (lap in sc_laps or lap in vsc_laps) else 0

                    base_time = self.predict_lap(
                        lap_num=lap,
                        tyre_age=tyre_age,
                        compound=compound,
                        position=initial_pos,
                        track_temp=track_temp,
                        fuel_load=fuel_load,
                        pitstop_count=pitstop_count,
                        safety_car=safety_car_flag
                    )

                    # Faktorët e ngjarjeve
                    if lap in sc_laps:
                        lap_time = base_time * self.sc_time_multiplier
                    elif lap in vsc_laps:
                        lap_time = base_time * 1.25
                    else:
                        lap_time = base_time
                        if lap == stint_start_lap and idx > 0:
                            lap_time += self.out_lap_penalty

                    total_time += lap_time

                # Pit-stop
                if idx < len(pit_windows):
                    if pit_lap in sc_laps or pit_lap + 1 in sc_laps:
                        total_time += self.sc_pit_penalty
                    elif pit_lap in vsc_laps or pit_lap + 1 in vsc_laps:
                        total_time += 14.0
                    else:
                        total_time += self.pit_lane_time
                    stint_start_lap = pit_lap + 1
                    fuel_start = max(0, 100 - pit_lap * 2.5)

            return total_time

    # ═══════════════════════════════════════════════════════════
    # GJET STRATEGJINË OPTIMALE PËR NJË SKENAR TË CAKTUAR
    # ═══════════════════════════════════════════════════════════
    def find_optimal(self, total_laps, track_temp=30,
                     sc_lap=None, sc_duration=4, forced_compound=None):
        """
        Gjen strategjinë optimale për skenarin e dhënë.
        Kthen edhe sc_lap dhe sc_duration në rezultat.
        """
        best_time = float('inf')
        best_strategy = None

        if forced_compound:
            compound_options = [
                [forced_compound, 'HARD'] if forced_compound != 'HARD' else ['HARD', 'MEDIUM'],
                [forced_compound, 'MEDIUM'] if forced_compound != 'MEDIUM' else ['MEDIUM', 'SOFT'],
            ]
        else:
            compound_options = [
                ['SOFT', 'HARD'],
                ['MEDIUM', 'HARD'],
                ['SOFT', 'MEDIUM'],
                ['SOFT', 'MEDIUM', 'HARD'],
                ['SOFT', 'HARD', 'MEDIUM'],
            ]

        for compounds in compound_options:
            if len(set(compounds)) < 2:
                logger.warning(
                    f"⚠️ Strategjia {compounds} shkel rregullin e F1 (vetëm 1 përbërje). Duke e anashkaluar.")
                continue

            num_stops = len(compounds) - 1
            if num_stops == 1:
                for pit_lap in range(15, total_laps - 10, 2):
                    t = self.simulate_strategy(
                        total_laps, compounds, [pit_lap],
                        track_temp=track_temp,
                        sc_lap=sc_lap, sc_duration=sc_duration
                    )
                    if t < best_time:
                        best_time = t
                        best_strategy = {
                            'compounds': compounds,
                            'pit_laps': [pit_lap],
                            'total_time': t,
                            'sc_lap': sc_lap,
                            'sc_duration': sc_duration
                        }
            elif num_stops == 2:
                for pit1 in range(12, total_laps - 20, 3):
                    for pit2 in range(pit1 + 8, total_laps - 5, 3):
                        t = self.simulate_strategy(
                            total_laps, compounds, [pit1, pit2],
                            track_temp=track_temp,
                            sc_lap=sc_lap, sc_duration=sc_duration
                        )
                        if t < best_time:
                            best_time = t
                            best_strategy = {
                                'compounds': compounds,
                                'pit_laps': [pit1, pit2],
                                'total_time': t,
                                'sc_lap': sc_lap,
                                'sc_duration': sc_duration
                            }

        return best_strategy

