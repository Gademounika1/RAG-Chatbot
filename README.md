# University FAQ RAG Chatbot

A Streamlit chatbot that answers questions using a small university FAQ dataset. It uses Pandas for data cleaning, Sentence Transformers for semantic embeddings, FAISS for similarity search, and Groq for grounded answer generation.

## Requirements

- Python 3.10 or newer
- A Groq API key
- Packages in `requirements.txt`

## Setup and run

From the project directory:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Set the Groq API key for the current PowerShell session:

```powershell
$env:GROQ_API_KEY = "your-groq-api-key"
```

Optionally set a different Groq chat model:

```powershell
$env:GROQ_MODEL = "openai/gpt-oss-20b"
```

Launch the app:

```powershell
streamlit run app.py
```

You can also put `GROQ_API_KEY` and `GROQ_MODEL` in a `.env` file in the project directory. Do not commit the key.

The included source dataset is `data/university_faq.csv`. The loader also accepts JSON files containing records. It drops fully empty rows and duplicate records before indexing. Each useful row becomes one searchable document.

## How it works

1. Pandas loads and cleans the FAQ rows.
2. `sentence-transformers/all-MiniLM-L6-v2` embeds each row and each question.
3. FAISS `IndexFlatIP` retrieves up to three rows by cosine similarity (the vectors are normalized).
4. Rows below the 0.35 similarity threshold are discarded. When none remain, the app returns the required refusal without calling the LLM.
5. Groq receives only the retrieved rows and the user's question. The system prompt prohibits outside knowledge, asks for citations, and specifies the exact refusal text.
6. The Streamlit chat displays answers and the retrieved source rows with similarity scores.

The similarity threshold is a practical retrieval filter, not a mathematical guarantee against all false matches. Review it against your own dataset and test questions. The LLM prompt reduces unsupported answers but cannot provide a formal guarantee that a generative model will never hallucinate.

## Tests

Run the dependency-light unit tests:

```powershell
python -m unittest discover -s tests -v
```

These tests verify source formatting, retrieval, citations/sources, empty-question behavior, threshold refusal, and explicit handling of empty model output. They use a deterministic fake generator and do not require a Groq key or download an embedding model.

## Test report

See [test_report.md](test_report.md) for ten factual, paraphrased, and out-of-dataset cases. The report distinguishes deterministic offline pipeline checks from live Groq responses.

## Screenshots

Run the app locally and capture the browser window after asking a question; a live screenshot requires your Groq API key and local model downloads. Save screenshots in `screenshots/` for submission.
