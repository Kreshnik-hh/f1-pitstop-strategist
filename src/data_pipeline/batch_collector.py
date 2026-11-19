import pandas as pd
from src.data_pipeline.lap_extractor import extract_lap_data
from src.utils.fastf1_setup import get_race_session_safe
import logging

logger = logging.getLogger(__name__)

# Lista e garave për trajnim
TRAIN_RACES = [
    'Monaco', 'Monza', 'Silverstone', 'Spa', 'Hungary',
    'Austria', 'Bahrain', 'Australia', 'Japan', 'USA',
    'Abu Dhabi', 'Singapore', 'Brazil', 'Mexico', 'Canada',
    'Spain', 'France', 'Russia', 'Germany', 'China'
]


def collect_season_data(year, races=TRAIN_RACES):
    """Mbledh të dhëna për një sezon të tërë."""
    all_data = []
    for gp in races:
        try:
            logger.info(f"Duke mbledhur: {gp} {year}")
            session = get_race_session_safe(year, gp, 'R')
            df = extract_lap_data(session, gp, year)
            all_data.append(df)
        except Exception as e:
            logger.error(f"Gabim për {gp} {year}: {e}")
            continue

    if not all_data:
        logger.warning(f"Asnjë e dhënë nuk u mblodh për sezonin {year}")
        return pd.DataFrame()

    return pd.concat(all_data, ignore_index=True)


def create_full_training_dataset():
    """Mbledh të dhënat nga 2018 deri 2023 dhe i ruan."""
    all_years = []
    for year in range(2018, 2025):
        logger.info(f"===== Sezoni {year} =====")
        df_year = collect_season_data(year)
        if not df_year.empty:
            all_years.append(df_year)

    if not all_years:
        raise RuntimeError("Asnjë e dhënë nuk u mblodh!")

    final_df = pd.concat(all_years, ignore_index=True)
    final_df.to_csv('data/f1_lap_data_train_full.csv', index=False)
    logger.info(f"Dataset-i u ruajt. Rreshta: {len(final_df)}")
    return final_df