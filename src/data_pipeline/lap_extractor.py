def extract_lap_data(session, gp_name, year):

    laps = session.laps

    cols = [
        'Driver', 'LapNumber', 'LapTime', 'Compound', 'TyreLife',
        'Stint', 'Position', 'PitOutTime', 'PitInTime',
        'Sector1Time', 'Sector2Time', 'Sector3Time',
        'SpeedI1', 'SpeedI2', 'SpeedFL'
    ]

    existing_cols = [col for col in cols if col in laps.columns]
    df = laps[existing_cols].copy()

    for time_col in ['LapTime', 'Sector1Time', 'Sector2Time', 'Sector3Time']:
        if time_col in df.columns:
            df[f'{time_col}_sec'] = df[time_col].dt.total_seconds()

    df['Year'] = year
    df['GrandPrix'] = gp_name

    try:
        df['Track'] = session.event.get('Location', gp_name)
    except Exception:
        df['Track'] = gp_name

    if hasattr(session, 'weather_data') and session.weather_data is not None:
        weather = session.weather_data
        if 'TrackTemp' in weather.columns:
            df['TrackTemp'] = weather['TrackTemp'].mean()
        else:
            df['TrackTemp'] = 30.0
    else:
        df['TrackTemp'] = 30.0


    if 'TrackStatus' in laps.columns:
        df['SafetyCar'] = laps['TrackStatus'].apply(
            lambda s: 1 if ('4' in str(s) or '6' in str(s) or '7' in str(s)) else 0
        ).values
    else:
        df['SafetyCar'] = 0

    return df