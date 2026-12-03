# RAGBot

RAGBot is an agentic AI assistant that combines a local feature-engineering knowledge base with financial and mathematical calculations. It uses GPT-OSS through Groq, LangChain tools, a FAISS vector store, and a Streamlit chat interface.

## Features

- **Document-grounded answers:** Searches a prebuilt FAISS index generated from `data/feature_engineering.pdf`.
- **Agent tool routing:** GPT-OSS decides when to use a calculator or the knowledge base.
- **Safe calculator:** Supports arithmetic, percentages, powers, and a restricted set of math functions without using `eval()`.
- **Source context:** Knowledge answers include the source PDF, section, and page range returned by retrieval.
- **Conversation memory:** Keeps recent chat turns so follow-up questions are answered more accurately.
- **Tool trace:** The Streamlit UI shows every tool call, arguments, status, and result.

## Tech Stack

- Python
- Streamlit
- LangChain
- Groq and GPT-OSS
- FAISS
- Hugging Face Sentence Transformers
- PyPDF
- python-dotenv

## Project Structure

```text
RAGBot/
├── app.py                  # Streamlit chat application
├── agent.py                # Tool-equipped GPT-OSS agent and ReAct loop
├── tools.py                # Safe calculator and FAISS knowledge-search tools
├── rag.py                  # Standalone document RAG pipeline
├── create_vectorstore.py   # PDF ingestion and FAISS index creation
├── test_pdf.py             # PDF loading and text verification
├── test_chunking.py        # Section extraction and chunk generation
├── test_retrieval.py       # Retriever configuration and testing
├── data/
│   └── feature_engineering.pdf
├── faiss_index/
│   ├── index.faiss
│   └── index.pkl
└── requirements.txt
```

## Prerequisites

- Python 3.10 or later
- A Groq API key
- Internet access for the initial Groq and embedding-model downloads

## Installation

Clone the repository and enter the project directory:

```powershell
cd RAGBot
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
```

## Build the Knowledge Base

The repository already includes a generated FAISS index. To rebuild it from the PDF, run:

```powershell
python create_vectorstore.py
```

This loads `data/feature_engineering.pdf`, extracts section-aware text chunks, creates embeddings with `sentence-transformers/all-MiniLM-L6-v2`, and writes the index to `faiss_index/`.

## Run the Application

Start the Streamlit chat UI:

```powershell
streamlit run app.py
```

Open the local URL shown in the terminal. Example questions include:

- `What is feature engineering?`
- `Why is feature engineering important?`
- `What is the difference between normalization and standardization?`
- `What is 125 multiplied by 48?`
- `Calculate 10000 * (1 + 0.08 / 12) ** (12 * 5)`

## Standalone RAG Mode

To use the retrieval pipeline in the terminal:

```powershell
python rag.py
```

Type `exit`, `quit`, or `q` to stop the interactive session.

## Agent and Tool Behavior

The agent uses GPT-OSS with a maximum of five tool-execution iterations.

- `Finance_Calculator` handles arithmetic and financial expressions.
- `knowledge_search` searches the local PDF-derived FAISS index.
- General conversational questions are answered directly without a tool call.

The UI records the tools used for each response and displays their returned output in an expandable trace.

## Development Checks

Useful test utilities are included in the repository:

```powershell
python test_pdf.py
python test_chunking.py
python test_retrieval.py
python tools.py
python agent.py
```

There are also pytest-style test modules, such as `test_rag.py`, `test_agent.py`, and `test_tools.py`. Run them with:

```powershell
pytest -q
```

## Configuration

The default agent settings are defined in `agent.py`:

- Model: `openai/gpt-oss-120b`
- Temperature: `0.0`
- Reasoning effort: `medium`
- Maximum tool iterations: `5`

The vector index defaults to:

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Chunk size: `1000` characters
- Chunk overlap: `150` characters
- Knowledge-search retrieval: `4` chunks

## Troubleshooting

- **`GROQ_API_KEY is missing`**: Confirm `.env` exists in the project root and contains a valid key.
- **`FAISS index not found`**: Run `python create_vectorstore.py` before starting the app.
- **Missing PDF**: Confirm `data/feature_engineering.pdf` exists.
- **Out-of-date dependencies**: Reinstall requirements inside the activated virtual environment.
- **Slow first startup**: The embedding model may need time to download and initialize on first use.