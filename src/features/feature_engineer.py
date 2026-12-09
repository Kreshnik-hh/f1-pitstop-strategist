import pandas as pd
import numpy as np


def clean_raw_laps(df):
    df = df.copy()

    df = df.dropna(subset=['LapTime_sec'])
    df = df[df['LapTime_sec'] > 0]


    df = df[df['LapNumber'] > 0]


    if 'SpeedFL' in df.columns:
        df = df[df['SpeedFL'] > 50]

    Q1 = df['LapTime_sec'].quantile(0.005)
    Q3 = df['LapTime_sec'].quantile(0.995)
    IQR = Q3 - Q1
    lower = Q1 - 2 * IQR
    upper = Q3 + 2 * IQR
    df = df[(df['LapTime_sec'] >= lower) & (df['LapTime_sec'] <= upper)]

    return df.reset_index(drop=True)


def create_advanced_features(df):
    df = df.copy()


    df = df.sort_values(['Year', 'GrandPrix', 'Driver', 'LapNumber']).reset_index(drop=True)


    total_laps_per_race = df.groupby(['Year', 'GrandPrix'])['LapNumber'].transform('max')
    df['FuelLoad'] = (total_laps_per_race - df['LapNumber']) * 2.5
    df['FuelLoad'] = df['FuelLoad'].clip(lower=0)


    df['LapNumber_Squared'] = df['LapNumber'] ** 2


    field_size = df.groupby(['Year', 'GrandPrix'])['Driver'].transform('nunique')
    df['Position_Normalized'] = df['Position'] / field_size

    if 'Stint' in df.columns:
        df['StintGroup'] = df.groupby(['Year', 'GrandPrix', 'Driver', 'Stint']).ngroup()


        stint_baseline = (
            df.groupby('StintGroup')['LapTime_sec']
              .transform(lambda s: s.head(3).mean())
        )
        lap_in_stint = df.groupby('StintGroup').cumcount() + 1


        raw_deg = df['LapTime_sec'] - stint_baseline

        df['TyreDegradation'] = (
            raw_deg.groupby(df['StintGroup']).shift(1)
        ).fillna(0)

        df['StintBaselinePace'] = stint_baseline.where(lap_in_stint >= 4)
    else:
        df['TyreDegradation'] = 0
        df['StintBaselinePace'] = np.nan

    if 'TyreLife' in df.columns:
        df.rename(columns={'TyreLife': 'TyreAge'}, inplace=True)
    else:
        df['TyreAge'] = 0

    if 'Compound' in df.columns:
        df = pd.get_dummies(df, columns=['Compound'], prefix='Tyre', dummy_na=False)
    else:
        df['Tyre_SOFT'] = 0
        df['Tyre_MEDIUM'] = 0
        df['Tyre_HARD'] = 0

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
        'StintBaselinePace',
        'PitStopCount',
        'SafetyCar',
    ]


def prepare_X_y(df, train_mask=None):

    tyre_cols = [col for col in df.columns if col.startswith('Tyre_')]
    feature_cols = get_feature_columns() + tyre_cols


    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()
    y = df['LapTime_sec'].copy()


    X_fit = X.loc[train_mask] if train_mask is not None else X
    fill_values = X_fit.mean(numeric_only=True).reindex(X.columns)

    X = X.fillna(fill_values).fillna(0)

    return X, y






