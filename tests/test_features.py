import pytest
import pandas as pd
import numpy as np
from src.features.feature_engineer import clean_raw_laps, create_advanced_features, prepare_X_y

def test_clean_raw_laps():

    data = {'LapTime_sec': [0, 90, 100, 200], 'LapNumber': [0, 1, 2, 3], 'SpeedFL': [300, 310, 0, 320]}
    df = pd.DataFrame(data)
    cleaned = clean_raw_laps(df)

    assert len(cleaned) == 2
    assert 200 not in cleaned['LapTime_sec'].values

def test_feature_engineering_no_na():

    df = pd.DataFrame({'LapTime_sec': [90, 95], 'LapNumber': [1, 2], 'Compound': ['SOFT', 'HARD'],
                       'Driver': ['VER', 'HAM'], 'Year': [2023, 2023], 'GrandPrix': ['Monaco', 'Monaco'],
                       'Position': [1, 2], 'TrackTemp': [30, 30], 'Stint': [1, 1], 'PitOutTime': [None, None]})
    df_adv = create_advanced_features(df)
    X, y = prepare_X_y(df_adv)
    assert not X.isnull().any().any()