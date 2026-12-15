# Structuring the Unstructured: Document Parsing for AI Workflows

Most of the data we want to give an LLM is stuck in PDFs, slide decks, spreadsheets, and web pages. This repo walks through turning that mess into clean, structured, AI-ready data with [Docling](https://github.com/docling-project/docling), then building a RAG app on top of it that runs **entirely on your own machine**.

Each notebook builds on the last, from "why does parsing even matter?" to a chat app with page-level sources.

## What's inside

| # | Notebook | What you'll learn |
|---|----------|-------------------|
| 0 | [Why parsing matters](0-why-parsing-matters.ipynb) | Token counts for raw HTML vs. BeautifulSoup vs. Docling Markdown |
| 1 | [Docling basics](1-docling-basics.ipynb) | Convert a PDF, explore the `DoclingDocument`, export tables to pandas, save and reload |
| 2 | [Multi-format conversion](2-multi-format-conversion.ipynb) | PDF, PPTX, XLSX, and Markdown through one converter; batch conversion with error handling |
| 3 | [Picture descriptions](3-picture-descriptions.ipynb) | Classify and describe images with SmolVLM, a small VLM that runs on CPU |
| 4 | [Hybrid chunking](4-hybrid-chunking.ipynb) | Structure-aware, tokenizer-aware chunks sized for your embedding model |
| 5 | [RAG with LangChain](5-rag-langchain-docling.ipynb) | Docling + Milvus Lite + a local model, with page-level citations |
| 6 | [Streamlit app](6-streamlit-rag-app.py) | Chat with your own uploaded documents |
| 7 | [VLM pipeline](7-vlm-pipeline-granite-docling.ipynb) | Convert whole pages with a single model, Granite-Docling |
| 8 | [Structured extraction](8-structured-extraction.ipynb) | Pull Pydantic-typed fields straight out of a messy PDF |

Sample documents live in [`data/`](data/).

## Setup

You'll need Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/cedricclyburn/structuring-the-unstructured.git
cd structuring-the-unstructured
uv sync
```

That creates a `.venv` with the exact versions in `uv.lock`. Open the notebooks in VS Code, or run Jupyter from the project:

```bash
uv run jupyter lab
```

The first run downloads Docling's models from Hugging Face (a few hundred MB). After that, everything runs offline.

> **Prefer pip?** `uv export --no-hashes --format requirements.txt > requirements.txt`, then `pip install -r requirements.txt` in your own virtual environment.
>
> **On a Linux machine without a GPU?** PyPI's default PyTorch wheels include CUDA libraries you won't use. To save a few GB, install the CPU build first: `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

## Run a local model (notebook 5 and the app)

The RAG examples talk to any server with an OpenAI-compatible API, so you can keep everything local. Pick one:

```bash
ramalama serve granite
```

```bash
ollama pull granite4:micro  # the Ollama app keeps the server running for you
```

```bash
vllm serve ibm-granite/granite-4.0-micro
```

Then copy the example config and point it at your server:

```bash
cp .env.example .env
```

The defaults match RamaLama on port 8080. For Ollama, set `LLM_BASE_URL=http://localhost:11434/v1` and `LLM_MODEL=granite4:micro`. For vLLM, use `http://localhost:8000/v1` and `ibm-granite/granite-4.0-micro`.

## Run the app

```bash
uv run streamlit run 6-streamlit-rag-app.py
```

Upload your own PDFs, Word docs, slides, or spreadsheets in the sidebar, or leave it empty to chat with the sample annual report. Every answer comes with its sources and page numbers.

## Docling from the command line

Everything in notebooks 1 and 2 also works without writing any Python:

```bash
uv run docling convert data/ --to md --to json --output parsed/
```

```bash
uv run docling convert data/AR_2020_WEB2.pdf --pipeline vlm --vlm-model granite_docling --to md --output parsed/
```

Run `uv run docling convert --help` for every option, and `uv run docling models` for the models it can run.

## What changed in v2

This repo was first written against Docling 2.0 and LangChain 0.x. A lot has moved since then, so v2 is a full refresh:

- **Docling 2.159**: preset-based model options (`PictureDescriptionVlmEngineOptions.from_preset(...)`, `VlmConvertOptions.from_preset(...)`), picture classification, picture metadata in `item.meta`, `page_range` for partial conversion, and `save_as_*` exports.
- **New notebooks** for the VLM pipeline with Granite-Docling (7) and schema-driven extraction with `DocumentExtractor` (8).
- **Chunking** uses an explicit `HuggingFaceTokenizer` matched to the embedding model, and `contextualize()` replaces the deprecated `serialize()`.
- **LangChain 1.x**: the legacy `langchain.chains` helpers are gone. RAG is now a small, readable prompt | model | parser pipeline with explicit retrieval.
- **Local-first models**: Granite embeddings and a Granite chat model served by RamaLama, Ollama, or vLLM, instead of the Hugging Face serverless API.
- **Milvus Lite** now requires an explicit `metric_type`, so it's set to `COSINE`.
- **Project tooling**: `pyproject.toml` + `uv.lock`, sample data moved to `data/`, unit tests in `tests/`, `pre-commit` with `nbstripout` and `ruff`, and a GitHub Actions workflow.

## Contributing

Issues and pull requests are welcome! Install the git hooks first, so notebook outputs stay out of commits:

```bash
uv run --with pre-commit pre-commit install
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
