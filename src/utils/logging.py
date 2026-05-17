"""Project-wide logging setup."""
import logging
import sys


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    fmt = "%(asctime)s %(levelname)-5s %(name)s :: %(message)s"
    logging.basicConfig(
        level=level,
        format=fmt,
        datefmt="%H:%M:%S",
        stream=sys.stderr,
        force=True,
    )
    # Quiet down noisy third-party libs
    for noisy in ("urllib3", "PIL", "matplotlib", "yt_dlp"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
