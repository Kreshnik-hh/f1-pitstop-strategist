import fastf1
import os
import logging
from pathlib import Path

# Konfiguro logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Rrënja e projektit = një nivel sipër src/utils/
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CACHE_DIR = _PROJECT_ROOT / 'data' / 'cache'


def setup_fastf1(cache_dir=None):
    """
    Aktivizon cache-in e FastF1 dhe verifikon që direktoriumi ekziston.
    Cache-i ruan të dhënat e telemetrisë dhe sesioneve për të shmangur shkarkimet e përsëritura.

    Nëse cache_dir nuk jepet, përdoret <project_root>/data/cache, pavarësisht
    nga direktoriumi ku është nisur Streamlit.
    """
    try:
        if cache_dir is None:
            cache_dir = _DEFAULT_CACHE_DIR
        cache_dir = Path(cache_dir).resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        fastf1.Cache.enable_cache(str(cache_dir))
        logger.info(f"FastF1 Cache aktivizuar në: {cache_dir}")
        return fastf1
    except Exception as e:
        logger.error(f"Gabim në konfigurimin e cache: {e}")
        raise


def clear_cache(cache_dir=None):
    """Fshin cache-in nëse ka korruptim."""
    import shutil
    if cache_dir is None:
        cache_dir = _DEFAULT_CACHE_DIR
    cache_dir = Path(cache_dir).resolve()
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
        logger.info(f"Cache u pastrua: {cache_dir}")


def get_race_session_safe(year, gp, session_type='R', max_retries=2):
    """
    Merr sesionin e garës. Nëse dështon, provon përsëri.
    session_type: 'R' = Race, 'Q' = Qualifying, 'S' = Sprint
    """
    setup_fastf1()  # Aktivizo cache-in
    for attempt in range(max_retries):
        try:
            session = fastf1.get_session(year, gp, session_type)
            session.load(telemetry=True, weather=True, laps=True)
            return session
        except Exception as e:
            logger.warning(f"Përpjekja {attempt + 1} dështoi për {gp} {year}: {e}")
            if attempt == max_retries - 1:
                raise
    return None
