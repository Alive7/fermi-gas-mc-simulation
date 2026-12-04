"""Where the project's files live: DIR is the project directory, where the
drivers' caches go by default, and DATA_DIR holds the papers' published data."""
import os

DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(DIR, "data")
