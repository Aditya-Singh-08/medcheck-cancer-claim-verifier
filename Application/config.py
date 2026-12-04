"""Runtime configuration for the MedCheck application."""

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent

# Override this environment variable if model files are stored elsewhere.
CHROMA_DB_DIR = str(APP_DIR / "chroma_db")
COLLECTION_NAME = "cancer_facts"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BIOBERT_MODEL_PATH = os.environ.get(
    "BIOBERT_MODEL_PATH", str(APP_DIR / "biobert_final_model")
)

TOP_K_EVIDENCE = 3
SIMILARITY_THRESHOLD = 0.80

LIME_NUM_SAMPLES = 500
LIME_NUM_FEATURES = 15
LIME_BATCH_SIZE = 32

MAX_LENGTH = 256
USE_GPU = True
