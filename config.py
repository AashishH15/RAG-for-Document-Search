"""Settings for the RAG app. Tweak these to change models or chunking."""

# Ollama models (pull them locally first with `ollama pull <name>`)
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "granite4.1:3b"
CHAT_MODEL_LIGHT = "qwen3.5:0.8b"

# Chunking
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Retrieval
TOP_K = 5
MULTI_QUERY = False

# Folders (kept out of git)
DATA_DIR = "data"
INDEX_DIR = "index"
