# Simple Anthropic Document Summarizer

This project reads a document and produces a structured summary report using the Anthropic SDK.

## Setup

1. Create and activate a virtual environment:

```zsh
/usr/local/bin/python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```zsh
pip install -r requirements.txt
```

3. Add your API key to `.env`:

```text
ANTHROPIC_API_KEY=your_key_here
```

## Run

```zsh
python main.py path/to/document.txt
```

You can also choose a model:

```zsh
python main.py path/to/document.txt --model claude-3-5-sonnet-20241022
```

## Output

The script prints a structured report with:

- Title
- One-sentence summary
- Key points
- Action items
- Risks or open questions