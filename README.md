# Anthropic Document Intelligence Suite

A progressive document analysis toolkit built with the Anthropic SDK. Five self-contained pipelines in one file, each building on the last — from single-document summarisation to an autonomous research agent.

---

## Setup

**1. Create and activate a virtual environment:**

```zsh
python3 -m venv .venv
source .venv/bin/activate
```

**2. Install dependencies:**

```zsh
pip install -r requirements.txt
```

**3. Add your Anthropic API key to `.env`:**

```text
ANTHROPIC_API_KEY=sk-ant-...
```

---

## Pipelines

### Version 1 — Single Document Summarisation

Reads one `.txt` or `.md` file and prints a structured report: title, one-sentence summary, key points, action items, and risks/open questions.

```zsh
python3 main.py path/to/document.txt
```

**Output:**
```
Document: notes.txt
Title: Q3 Product Review
Summary: A review of product performance and team priorities for Q3.

Key Points:
- Revenue grew 12% quarter-over-quarter
- Two major features shipped late
...
```

---

### Version 2 — Folder Batch Summarisation

Recursively finds all `.txt` and `.md` files in a folder and summarises each one. Per-file errors are printed and skipped — the batch always continues.

```zsh
python3 main.py path/to/documents/
```

---

### Version 3 — Conversational Mode

After folder summarisation, drops into an interactive loop. Pick any document by number and ask follow-up questions. Claude holds the full document and its summary in context for the entire session. Type a different number to switch documents.

```zsh
python3 main.py path/to/documents/
```

```
Documents processed:
1. strategy.md   - Q3 Product Strategy
2. risks.txt     - Engineering Risk Register

Pick a document number (or 'quit' to exit): 1

You: What's the highest priority item?
Assistant: According to the document, the highest priority is...

You: 2
(switches to risks.txt)

You: quit
```

Token usage is tracked per session. Older messages are automatically trimmed if the conversation approaches the context limit.

---

### Version 4 — RAG Pipeline with ChromaDB

Embeds all documents in a folder using ChromaDB's built-in local model (`all-MiniLM-L6-v2`, downloaded once to `~/.cache/chroma/` on first run). Embeddings persist to `./chroma_db/` so re-runs only process new files. Then opens an interactive query loop: each query is semantically searched, the top 3 documents are retrieved, and Claude answers using only those documents.

```zsh
python3 main.py path/to/documents/ --rag
```

```
RAG Pipeline  |  Folder: documents/
ChromaDB path: /Users/you/AI work/chroma_db

Embedding 3 new document(s) locally (all-MiniLM-L6-v2)...
Done. Collection now has 3 document(s).

Query mode active. Type 'quit' to exit.

Query: What risks have been flagged across the project?

Top 3 relevant document(s):
  1. risks.txt      (distance: 0.1823)
  2. strategy.md    (distance: 0.3041)
  3. retrospective.txt  (distance: 0.4512)

Answer:
Based on risks.txt, the flagged risks include...
```

---

### Version 5 — Autonomous Research Agent

Runs Claude as an autonomous agent with four tools it can call in any order and as many times as needed:

| Tool | What it does |
|---|---|
| `search_documents` | Semantic search over the ChromaDB collection |
| `read_document` | Reads the full text of any file by path |
| `summarize_document_tool` | Generates a structured JSON summary of a file |
| `save_report` | Writes a markdown report to `reports/` |

The agent runs a full tool-use loop — it decides which tools to call, in what order, until it has enough information to write and save a report. Every tool call is printed as it happens so you can follow the agent's reasoning.

```zsh
python3 main.py path/to/documents/ --agent "What are the main risks and action items across all documents?"
```

```
================================================================================
Research Agent  |  Goal: What are the main risks and action items across all documents?
Folder: /Users/you/AI work/documents
================================================================================

[Agent] I'll start by searching for risk-related content across the document collection.

[Step 1] search_documents({"query": "risks action items"})
           -> Filename: risks.txt Path: .../risks.txt  The following risks have been identified...

[Step 2] search_documents({"query": "action items next steps"})
           -> Filename: strategy.md Path: .../strategy.md  Key actions for Q3 include...

[Step 3] summarize_document_tool({"file_path": ".../risks.txt"})
           -> { "title": "Engineering Risk Register", "key_points": [...], ...

[Step 4] save_report({"filename": "risk_and_actions_report.md", "content": "# Research Report\n..."})
           -> Report saved to /Users/you/AI work/reports/risk_and_actions_report.md

================================================================================
Agent finished. Reports saved to: /Users/you/AI work/reports
================================================================================
```

Reports are written to the `reports/` folder as markdown files.

---

## Common Options

| Flag | Description |
|---|---|
| `--model MODEL` | Override the Claude model (default: `claude-sonnet-4-6`) |
| `--rag` | Run the RAG pipeline on a folder |
| `--agent "GOAL"` | Run the autonomous research agent with a research goal |

```zsh
# Use a different model
python3 main.py documents/ --rag --model claude-haiku-4-5

# Agent with a specific model
python3 main.py documents/ --agent "Summarise all action items" --model claude-opus-4-8
```

---

## Project Structure

```
AI work/
├── main.py           # All five pipelines
├── requirements.txt  # anthropic, chromadb, python-dotenv
├── .env              # ANTHROPIC_API_KEY (not committed)
├── documents/        # Your input documents (.txt, .md)
├── chroma_db/        # ChromaDB vector store (auto-created, not committed)
└── reports/          # Agent-generated markdown reports (auto-created)
```

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'chromadb'`**
Install into the Python you're using to run the script:
```zsh
python3 -m pip install chromadb
```

**`ANTHROPIC_API_KEY is missing`**
Confirm your `.env` file exists in the project root and contains a valid key (no quotes around the value).

**ChromaDB collection is empty after switching embedding providers**
The `chroma_db/` directory stores vectors tied to a specific embedding model. If you change embedding providers, delete `chroma_db/` and re-run to regenerate embeddings.

**Slow first run on `--rag` or `--agent`**
ChromaDB downloads the `all-MiniLM-L6-v2` model (~79 MB) on first use. Subsequent runs load it from `~/.cache/chroma/` instantly.
