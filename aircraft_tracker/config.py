"""Runtime configuration, loaded from environment variables / .env."""
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
import os

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FLIGHTS_DIR = DATA_DIR / "flights"
TAKEOFFS_DIR = DATA_DIR / "takeoffs"
LANDINGS_DIR = DATA_DIR / "landings"
REFERENCE_DIR = DATA_DIR / "reference"


@dataclass(frozen=True)
class Settings:
    client_id: str | None = os.getenv("OPENSKY_CLIENT_ID") or None
    client_secret: str | None = os.getenv("OPENSKY_CLIENT_SECRET") or None


SETTINGS = Settings()
