import os

# Base directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Path configurations
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_storage")
LOGS_DIR = os.path.join(BASE_DIR, "logs")

# ChromaDB settings
CHROMA_SETTINGS = {
    "persist_directory": CHROMA_DIR,
    "anonymized_telemetry": False
}

# Embedding model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Excel processing settings
DEFAULT_SHEET = 0  # First sheet
BATCH_SIZE = 100   # Documents per batch

# Create directories on import
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, CHROMA_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)