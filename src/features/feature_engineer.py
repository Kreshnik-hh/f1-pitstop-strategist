import pandas as pd
import numpy as np


def clean_raw_laps(df):
    df = df.copy()

    # 1. Heq xhirot pa kohë
    df = df.dropna(subset=['LapTime_sec'])
    df = df[df['LapTime_sec'] > 0]

    # 2. Heq xhirot e formacionit
    df = df[df['LapNumber'] > 0]

    # 3. Heq xhirot me shpejtësi ekstreme (vetëm nëse kolona ekziston)
    if 'SpeedFL' in df.columns:
        df = df[df['SpeedFL'] > 50]

    # 4. Outlier detection me IQR
    Q1 = df['LapTime_sec'].quantile(0.005)
    Q3 = df['LapTime_sec'].quantile(0.995)
    IQR = Q3 - Q1
    lower = Q1 - 2 * IQR
    upper = Q3 + 2 * IQR
    df = df[(df['LapTime_sec'] >= lower) & (df['LapTime_sec'] <= upper)]

    return df.reset_index(drop=True)


def create_advanced_features(df):
    df = df.copy()

    # Sorto për llogaritjet kohore
    df = df.sort_values(['Year', 'GrandPrix', 'Driver', 'LapNumber']).reset_index(drop=True)

    # 1. Fuel Load
    total_laps_per_race = df.groupby(['Year', 'GrandPrix'])['LapNumber'].transform('max')
    df['FuelLoad'] = (total_laps_per_race - df['LapNumber']) * 2.5
    df['FuelLoad'] = df['FuelLoad'].clip(lower=0)

    # 2. Track Evolution
    df['LapNumber_Squared'] = df['LapNumber'] ** 2

    # 3. Normalized Position
    max_pos = df.groupby(['Year', 'GrandPrix'])['Position'].transform('max')
    df['Position_Normalized'] = df['Position'] / max_pos

    # 4. Tyre Degradation
    if 'Stint' in df.columns:
        df['StintGroup'] = df.groupby(['Year', 'GrandPrix', 'Driver', 'Stint']).ngroup()

        def calc_degradation(group):
            if len(group) < 4:
                return pd.Series([0] * len(group), index=group.index)
            base_avg = group.head(3)['LapTime_sec'].mean()
            return group['LapTime_sec'] - base_avg

        df['TyreDegradation'] = df.groupby('StintGroup', group_keys=False).apply(calc_degradation)
        df['TyreDegradation'] = df['TyreDegradation'].fillna(0)
    else:
        df['TyreDegradation'] = 0

    # 5. Rename TyreLife -> TyreAge
    if 'TyreLife' in df.columns:
        df.rename(columns={'TyreLife': 'TyreAge'}, inplace=True)
    else:
        df['TyreAge'] = 0

    # 6. One-Hot Encoding për Compound
    if 'Compound' in df.columns:
        df = pd.get_dummies(df, columns=['Compound'], prefix='Tyre', dummy_na=False)
    else:
        # Krijo kolona boshe nëse mungon
        df['Tyre_SOFT'] = 0
        df['Tyre_MEDIUM'] = 0
        df['Tyre_HARD'] = 0

    # 7. PitStopCount
    if 'PitOutTime' in df.columns:
        df['PitStopCount'] = df.groupby(['Year', 'GrandPrix', 'Driver'])['PitOutTime'].transform(
            lambda x: (~x.isna()).cumsum()
        )
    else:
        df['PitStopCount'] = 0

    return df


def get_feature_columns():
    return [
        'LapNumber',
        'LapNumber_Squared',
        'TyreAge',
        'Position',
        'Position_Normalized',
        'TrackTemp',
        'FuelLoad',
        'TyreDegradation',
        'PitStopCount',
        'SafetyCar',
    ]

def prepare_X_y(df):
    tyre_cols = [col for col in df.columns if col.startswith('Tyre_')]
    feature_cols = get_feature_columns() + tyre_cols

    # Vetëm kolonat që ekzistojnë
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()
    y = df['LapTime_sec'].copy()

    X = X.fillna(X.mean(numeric_only=True))
    X = X.fillna(0)

    return X, y