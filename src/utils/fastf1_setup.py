import fastf1
import os
import logging
from pathlib import Path


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DEFAULT_CACHE_DIR = _PROJECT_ROOT / 'data' / 'cache'


def setup_fastf1(cache_dir=None):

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

    import shutil
    if cache_dir is None:
        cache_dir = _DEFAULT_CACHE_DIR
    cache_dir = Path(cache_dir).resolve()
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
        logger.info(f"Cache u pastrua: {cache_dir}")


def get_race_session_safe(year, gp, session_type='R', max_retries=2):

    setup_fastf1()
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
