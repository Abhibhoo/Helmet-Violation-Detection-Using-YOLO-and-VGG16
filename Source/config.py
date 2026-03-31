"""
config.py - Central configuration for Helmet Violation Detection.

All paths can be overridden via environment variables, making the project
cross-platform and portable.
"""
import os

# ---------------------------------------------------------------------------
# Base directories
# ---------------------------------------------------------------------------

# Root of the project (one level above Source/)
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SRC_DIR)

# Override the project root via environment variable if needed.
BASE_DIR = os.environ.get("HELMET_BASE_DIR", _PROJECT_ROOT)

# ---------------------------------------------------------------------------
# Model paths
# ---------------------------------------------------------------------------

MOTO_MODEL_PATH = os.environ.get(
    "MOTO_MODEL_PATH",
    os.path.join(BASE_DIR, "models", "Motov10l.pt"),
)

LP_CHAR_MODEL_PATH = os.environ.get(
    "LP_CHAR_MODEL_PATH",
    os.path.join(BASE_DIR, "models", "LP_Modelv13.h5"),
)

# ---------------------------------------------------------------------------
# Roboflow config
# ---------------------------------------------------------------------------

ROBOFLOW_CONFIG_PATH = os.environ.get(
    "ROBOFLOW_CONFIG_PATH",
    os.path.join(_SRC_DIR, "roboflow_config.json"),
)

# ---------------------------------------------------------------------------
# Image / result directories
# ---------------------------------------------------------------------------

IMG_DIR = os.environ.get("IMG_DIR", os.path.join(BASE_DIR, "img"))

TRAFFIC_DIR = os.path.join(IMG_DIR, "Traffic")
MOTO_DIR = os.path.join(IMG_DIR, "Moto")
LP_DIR = os.path.join(IMG_DIR, "LP")
THRESH_RESULT_DIR = os.path.join(IMG_DIR, "Thresh_result")

# Temporary directory used when cropping individual LP characters
CHAR_DIR = os.path.join(BASE_DIR, "image_cropped", "Char")

# ---------------------------------------------------------------------------
# User / client data
# ---------------------------------------------------------------------------

USER_DATA_PATH = os.environ.get(
    "USER_DATA_PATH",
    os.path.join(BASE_DIR, "User_Data.csv"),
)

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def ensure_dirs():
    """Create all required runtime directories if they do not already exist."""
    for dir_path in [TRAFFIC_DIR, MOTO_DIR, LP_DIR, THRESH_RESULT_DIR, CHAR_DIR]:
        os.makedirs(dir_path, exist_ok=True)
