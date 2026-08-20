# AI Integration Specialist Assessment

This repository implements the three assessment tasks with a small, readable Python architecture:

1. World Bank GDP-per-capita retrieval and preparation (mandatory)
2. A grounded row-level RAG pipeline using local Ollama (expected)
3. An MCP server exposing World Bank tools (stretch goal)

## Architecture

```text
World Bank API -> client pagination -> tidy DataFrame -> CSV
                                             |
                         row documents -> local embeddings -> FAISS
                                             |
                                  retrieval + Python calculations
                                             |
                                      grounded Ollama answer
                                             |
                                       answer + source rows
```

Task 1 is owned by `src/world_bank/client.py` and `src/world_bank/data_processor.py`. Ollama access is isolated in `src/llm/ollama_client.py`. RAG uses one document per CSV row, which keeps metadata and citations exact instead of hiding several years inside a large chunk. FAISS is used because it is a simple local inner-product index; sentence-transformers normalizes embeddings so inner product is cosine similarity.

## Folder Structure

```text
data/                 cleaned CSV and local vector index
notebooks/             two learning/demo notebooks
src/config.py          environment-backed settings
src/world_bank/        API client and cleaning
src/llm/               Ollama client and dataset summary
src/embeddings/        sentence-transformers adapter
src/rag/               documents, FAISS store, retriever, pipeline
src/api/               FastAPI app
src/mcp/               MCP tools/server
scripts/               executable assessment workflows
tests/                 offline unit tests
outputs/               generated assessment artifacts
```

## Installation

Use Python 3.10 or newer, create an environment, and install dependencies:

```bash
git clone <your-public-repository-url>
cd code_cog
python -m venv .venv
# Windows PowerShell
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` when changing defaults. Do not commit `.env`.

## Task 1: World Bank Data

The client calls `https://api.worldbank.org/v2/` for `NY.GDP.PCAP.CD`, countries `IN`, `KE`, `BR`, `ID`, and `NG`, years 2015 through 2023. It sends a timeout, checks HTTP status and response shape, and continues until the API-reported page count is exhausted. Cleaning converts years and values to numeric types, drops null/unusable observations without manufacturing values, removes duplicate country/year rows, and sorts by country code and year.

Run it with:

```bash
python -m scripts.fetch_data
```

This writes `data/gdp_per_capita.csv`, copies it to `outputs/gdp_per_capita.csv`, prints a simple row/country/year summary, and asks Ollama to create `outputs/sample_llm_summary.txt`. The summary prompt receives statistics calculated by Python, including the 2023 maximum and 2015-to-2023 percentage changes; the summary is never hardcoded.

## Ollama Configuration

Install Ollama from [ollama.com](https://ollama.com), start the local service, and pull the recommended small general-purpose model:

```bash
ollama serve
ollama pull llama3.2:3b
```

The default model is `llama3.2:3b`. Set `OLLAMA_MODEL` in `.env` to another installed model. Ollama is used because it is free for local inference and keeps assessment data off a paid hosted API. The default embedding model is `all-MiniLM-L6-v2`, loaded locally through sentence-transformers; it is compact and effective for this small English tabular corpus.

## Task 2: RAG

Build the vector store after Task 1:

```bash
python -m scripts.build_rag
```

Run the CLI:

```bash
python -m scripts.run_rag
```

The pipeline retrieves row documents, refuses to continue with no retrieved documents, preserves source metadata, computes ranking/growth facts in Python, and sends only retrieved context plus those deterministic facts to Ollama. The system prompt explicitly forbids invented values, countries, years, calculations, and sources. Every successful result includes source rows separately from the generated answer.

Required sample questions:

```text
Which country had the highest GDP per capita in 2023?
Which country had the fastest GDP growth between 2018 and 2022?
Compare India's GDP per capita in 2015 and 2023.
```

After running the three required questions with the CLI, save the answer and returned source rows in `outputs/sample_rag_answers.txt`. This file is the submission artifact for the Task 2 sample outputs and must be generated with the installed local Ollama model, not hardcoded.

### FastAPI

Start the API:

```bash
uvicorn src.api:app --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Query example:

```bash
curl -X POST http://127.0.0.1:8000/query ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"Which country had the highest GDP per capita in 2023?\"}"
```

The response has `question`, `answer`, and `sources`. Each source includes country, country code, year, value, indicator, and `World Bank API` source metadata. Missing data, absent vector files, invalid questions, and unavailable services produce readable HTTP errors.

## Task 3: MCP Stretch Goal

The MCP server uses the open-source MCP Python SDK and registers:

- `getindicatordata(countrycode, indicatorcode, startyear, endyear)`
- `comparecountries(indicatorcode, country_codes, year)`

Both tools validate inputs, fetch live World Bank observations, clean them, and return JSON-compatible records. Run the demonstration tool call with:

```bash
python -m scripts.run_mcp
```

Use `python -m scripts.run_mcp --server` to start the MCP server over its standard transport. The demonstration script invokes `comparecountries` directly and prints structured output. An MCP client should invoke the registered tools through the SDK transport.

## Notebooks

Open the notebooks with Jupyter:

```bash
jupyter notebook notebooks
```

`data_exploration.ipynb` calls the production API/cleaning modules and plots country trends with matplotlib. `rag_demo.ipynb` calls the production document, embedding, FAISS, and RAG modules; neither notebook duplicates business logic.

## Tests and Complete Validation

Unit tests mock network/model boundaries wherever possible:

```bash
pytest -q
```

Run the main checker:

```bash
python scripts/validate.py
```

The checker reports Python/dependency state, required folders, CSV schema/countries/years/duplicates, FastAPI import, and MCP import. External-service checks are deliberately not hidden: run Task 1 and vector-store setup first, then use the Ollama health/model checks when local Ollama is available. A missing service is a visible failure, not a fake pass.

## Design Decisions and Limitations

- No LangChain is used: the direct modules make retrieval, context, grounding, and citations inspectable for an assessment reviewer.
- Row-level chunks trade some semantic context for precise citations, which is appropriate for this small table.
- Sentence-transformers and FAISS download/load local model/index assets; the first run may need internet access.
- Ollama is optional for data retrieval and tests but required for generated summaries and answers.
- World Bank data is live and can change or contain null observations, so output counts are validated by the checker rather than assumed.
- Future improvements could add a richer query planner, cached API responses, and a full MCP client integration test.

## Submission Checklist

- [ ] `python -m scripts.fetch_data` creates the cleaned CSV and summary when Ollama is running.
- [ ] `python -m scripts.build_rag` creates the local FAISS index.
- [ ] CLI answers all three sample questions with sources and `outputs/sample_rag_answers.txt` is saved.
- [ ] FastAPI `/health` and `/query` are reachable.
- [ ] MCP tools are importable and invokable.
- [ ] `pytest -q` passes.
- [ ] `python scripts/validate.py` has no unexplained failures.
