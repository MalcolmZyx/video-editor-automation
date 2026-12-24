"""Automated yearly recap video builder."""

try:  # lets Pillow open iPhone HEIC/HEIF (and AVIF) pictures everywhere in the app
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover - optional at import time; HEIC files are then reported as unreadable
    pass
