# UniRAG

A study assistant that answers questions about university rules and shows the document and page each answer comes from. It runs entirely on a laptop: no cloud API, no GPU.

University regulations are long, formal and spread over many PDFs. General chatbots don't know the local rules and tend to invent them. UniRAG searches the official documents, answers only from what it finds, and refuses when the answer isn't there.

> **Q:** What is the maximum length of leave from classes?
>
> **A:** The maximum length of leave from classes is one year.
>
> **Source:** Study regulations 2026 (EN), page 25

## How it works

```mermaid
flowchart LR
    A[PDF and HTML] --> B[Clean and split by section] --> C[(Chroma + BM25)]
    Q[Question] --> D[Hybrid search] --> E[Re-ranking] --> F{Relevant enough?}
    C --> D
    F -- no --> G[Refuse]
    F -- yes --> H[Local LLM] --> I[Answer with source]
```

1. **Ingestion** removes headers, page numbers and tables of contents, then splits the text by section (§). Each chunk keeps its page numbers. Only new or changed files are indexed again.
2. **Hybrid search** combines BM25 keyword search with multilingual embeddings, merged with Reciprocal Rank Fusion.
3. **Re-ranking** scores the top 20 passages with a cross-encoder and keeps the best 4.
4. **The answer gate** refuses if the best passage scores below a tuned threshold, so off-topic questions never reach the LLM.
5. **Generation** uses Qwen 2.5 1.5B through Ollama. Small models rarely cite reliably, so the source is found by matching the answer against the retrieved passages.

## Results

Measured on 40 questions in English and Polish: 30 with a known answer and page, and 10 that the documents can't answer.

| Search setup | Recall@5, 100-word chunks | Recall@5, 220-word chunks | MRR@10, 220-word chunks |
| --- | --- | --- | --- |
| BM25 | 0.83 | 0.90 | 0.76 |
| Dense | 0.90 | 0.93 | 0.86 |
| Hybrid | 0.90 | 1.00 | 0.83 |
| **Hybrid + re-ranking** | **1.00** | **1.00** | **0.91** |

| Full pipeline | Result |
| --- | --- |
| Correct answers | 25 of 30 |
| Correct source page shown | 26 of 30 |
| Unanswerable questions refused | 10 of 10 |
| Median time per question (Intel i7-1355U, 8 GB RAM) | 12 s |

All questions and answers are in [`eval/`](eval/), including the wrong ones.

### Limitations

- The test set is small and was written with the documents at hand, so real questions will be harder.
- The unanswerable questions are clearly off-topic. Near misses would be a tougher test for the gate.
- The right page was in the top 5 search results for every test question, so most errors come from the 1.5B model misreading it. Polish answers are weaker than English ones.
- Always check the source. This is not an official university service.

## Run it

You need Python 3.13 and [Ollama](https://ollama.com). The models take about 2 GB.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
ollama pull qwen2.5:1.5b

$env:PYTHONPATH = "src"
python -m unirag.download     # get the public documents
python -m unirag.ingest       # build the index
streamlit run app.py
```

On macOS or Linux, use `source .venv/bin/activate` and `export PYTHONPATH=src`.

The first question is slow because the models have to load. You can add your own PDFs in the sidebar.

```powershell
python -m unirag.evaluate --generate   # repeat the benchmark
pytest                                 # unit tests
```

## Project structure

```
app.py               Streamlit chat
src/unirag/
  config.py          paths, models, settings
  download.py        fetches the documents
  ingest.py          parsing, cleaning, chunking, indexing
  retrieve.py        BM25, dense, hybrid search, re-ranking
  gate.py            refusal threshold
  generate.py        prompt, LLM call, source matching
  evaluate.py        benchmark
eval/                test set and results
tests/               unit tests
```

## Built with

Python, sentence-transformers (`multilingual-e5-small`, `mmarco-mMiniLMv2-L12`), ChromaDB, rank-bm25, PyMuPDF, Ollama, Streamlit, pytest.

The documents belong to Vistula University and are downloaded from its public website. They are not part of this repository.
