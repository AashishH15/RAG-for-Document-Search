# RAG for Document Search

Ask questions against your own documents and get answers with the sources
cited. Everything runs locally through [Ollama](https://ollama.com), so your
files and questions never leave your machine.

## Why local?

- Private: documents and questions stay on your computer.
- Free: no API keys or usage fees.
- The whole RAG pipeline is written in plain code rather than hidden behind a library.

## How it works

```
documents -> read + chunk -> embed (Ollama) -> FAISS index
                                                  |
question -> retrieve -> generate (Ollama) -> answer + citations
```

## Getting started

- Python 3.11 or newer
- [Ollama](https://ollama.com) installed and running
- Pull the models this project uses:

  ```bash
  ollama pull nomic-embed-text
  ollama pull granite4.1:3b
  ```

## Project layout

```
config.py            # settings (models, chunking, folders)
src/
  ingest.py          # read PDF/TXT/MD/DOCX, split into chunks
  embeddings.py      # Ollama embedding wrapper
  vectorstore.py     # FAISS index: build / save / load / search
  retrieval.py       # retrieval strategies
  generation.py      # prompt + generation + citations
  rag.py            # puts it all together
build_index.py       # index the docs in data/ into index/
app.py               # Streamlit UI
```

## License

MIT
