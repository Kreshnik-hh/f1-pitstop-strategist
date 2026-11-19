"""
Modul për formatimin e kohëve në stilin F1: M:SS.mmm
"""


def _is_nan(value):
    """Kontroll i sigurt për NaN pa importuar pandas."""
    try:
        return value is None or value != value
    except Exception:
        return True


def format_lap_time(seconds, show_ms=True):
    """
    Konverton sekondat në formatin F1: M:SS.mmm
    Shembuj:
        83.203   -> "1:23.203"
        103.121  -> "1:43.121"
        3661.5   -> "1:01:01.500"
    """
    if _is_nan(seconds):
        return "N/A"

    sign = "-" if seconds < 0 else ""
    seconds = abs(seconds)

    if seconds >= 3600:
        hours = int(seconds // 3600)
        remaining = seconds - hours * 3600
        minutes = int(remaining // 60)
        secs = remaining - minutes * 60
        if show_ms:
            return f"{sign}{hours}:{minutes:02d}:{secs:06.3f}"
        else:
            return f"{sign}{hours}:{minutes:02d}:{int(secs):02d}"

    minutes = int(seconds // 60)
    remaining = seconds - minutes * 60

    if show_ms:
        return f"{sign}{minutes}:{remaining:06.3f}"
    else:
        return f"{sign}{minutes}:{int(remaining):02d}"


def format_gap(seconds):
    """
    Format për diferenca kohore (delta).
    Shembuj:
        +0.234  -> "+0.234s"
        -1.567  -> "-1.567s"
        +65.4   -> "+1:05.400"
    """
    if _is_nan(seconds):
        return "N/A"

    if abs(seconds) >= 60:
        return ("+" if seconds >= 0 else "-") + format_lap_time(abs(seconds))
    else:
        return f"{seconds:+.3f}s"


def format_total_race_time(seconds):
    """
    Format për kohën totale të garës: H:MM:SS.mmm ose M:SS.mmm
    Shembuj:
        5534.3  -> "1:32:14.300"
        554.3   -> "9:14.300"
    """
    if _is_nan(seconds):
        return "N/A"

    if seconds >= 3600:
        hours = int(seconds // 3600)
        remaining = seconds - hours * 3600
        minutes = int(remaining // 60)
        secs = remaining - minutes * 60
        return f"{hours}:{minutes:02d}:{secs:06.3f}"

    minutes = int(seconds // 60)
    remaining = seconds - minutes * 60
    return f"{minutes}:{remaining:06.3f}"