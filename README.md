# RAG for Document Search

Ask questions against your own documents and get answers with the sources
cited. Everything runs locally through [Ollama](https://ollama.com), so your
files and questions never leave your machine.

## Why local?

- **Private:** documents and questions stay on your computer.
- **Free:** no API keys or usage fees.
- **Hand-rolled:** the pipeline is written in plain code rather than hidden
  behind a chain library, so every step is readable.

## How it works

```
documents -> read + chunk -> embed (Ollama) -> FAISS index
                                                  |
question -> retrieve -> generate (Ollama) -> answer + citations
```

1. **Ingest** -- files (TXT, MD, PDF, DOCX) are loaded and split into overlapping chunks.
2. **Embed** -- each chunk is turned into a vector with `nomic-embed-text` via Ollama.
3. **Index** -- vectors are stored in a FAISS index on disk.
4. **Retrieve** -- a question is embedded the same way and the nearest chunks are fetched.
5. **Generate** -- the chunks and question are sent to an Ollama chat model, which
   answers using only the provided context and cites the source files.

## Quick start

```bash
git clone <repo-url> && cd rag-document-search

# create a virtual environment (recommended)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# install dependencies
pip install -r requirements.txt
```

Pull the Ollama models used by the project:

```bash
ollama pull nomic-embed-text
ollama pull granite4.1:3b
```

## Usage

### Web UI (Streamlit)

```bash
streamlit run app.py
```

Upload documents in the sidebar, click **Build index**, then ask questions
in the chat at the bottom of the page. Each answer shows the source chunks
it was based on.

### Command line

Build the index from files in `data/`:

```bash
python build_index.py
```

Ask a question:

```bash
python query.py "what is RAG?"
```

## Project layout

```
config.py              # settings: models, chunking params, folders
src/
  ingest.py            # load documents and split into chunks
  embeddings.py        # Ollama embedding wrapper
  vectorstore.py       # FAISS index: build, save, load, search
  retrieval.py         # basic + multi-query retrieval strategies
  generation.py        # RAG prompt, Ollama chat, cited answers
  rag.py               # ties indexing, retrieval, and generation together
build_index.py         # CLI: build the FAISS index
query.py               # CLI: ask a question against the index
app.py                 # Streamlit web interface
data/                  # source documents (git-ignored)
index/                 # saved FAISS index + metadata (git-ignored)
```

## Supported file types

| Extension | Type       |
|-----------|------------|
| `.txt`    | Plain text |
| `.md`     | Markdown   |
| `.pdf`    | PDF        |
| `.docx`   | Word       |

## License

MIT
