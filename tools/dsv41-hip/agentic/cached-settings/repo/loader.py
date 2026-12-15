"""Load simple key=value settings files, with a per-path cache.

Each value is a list of comma-separated strings, e.g. ``features=fast, small``
loads as ``{"features": ["fast", "small"]}``.
"""

_CACHE = {}


def _parse(path):
    settings = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.partition("=")
            settings[key.strip()] = [part.strip() for part in value.split(",") if part.strip()]
    return settings


def load_settings(path):
    """Return the settings loaded from path; a cache avoids reparsing."""
    if path not in _CACHE:
        _CACHE[path] = _parse(path)
    return dict(_CACHE[path])


def reset_cache():
    """Drop every cached file."""
    _CACHE.clear()
