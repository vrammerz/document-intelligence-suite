from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import chromadb
from anthropic import Anthropic
from dotenv import load_dotenv


DEFAULT_MODEL = "claude-sonnet-4-6"
CONVERSATION_TOKEN_WARNING_THRESHOLD = 140_000
CONVERSATION_TOKEN_LIMIT = 150_000

# RAG pipeline constants
CHROMA_DB_PATH = "./chroma_db"
RAG_COLLECTION_NAME = "documents"
REPORTS_DIR = Path("./reports")


# ---------------------------------------------------------------------------
# RAG Pipeline – Version 4
# ---------------------------------------------------------------------------

def embed_documents(folder_path: Path, collection_name: str = RAG_COLLECTION_NAME) -> chromadb.Collection:
    """Read all .txt/.md files in folder_path, embed them, and persist to ChromaDB.

    Uses ChromaDB's built-in local embedding model (all-MiniLM-L6-v2).
    Already-embedded documents are skipped so re-runs are fast.
    Returns the ChromaDB collection.
    """
    if not folder_path.exists() or not folder_path.is_dir():
        raise RuntimeError(f"Not a valid directory: {folder_path}")

    files = sorted(set(folder_path.rglob("*.txt")) | set(folder_path.rglob("*.md")))
    if not files:
        raise RuntimeError(f"No .txt or .md files found in {folder_path}")

    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = chroma_client.get_or_create_collection(name=collection_name)
    existing_ids = set(collection.get()["ids"])

    new_docs, new_ids, new_metas = [], [], []
    for file_path in files:
        doc_id = str(file_path.resolve())
        if doc_id in existing_ids:
            print(f"  [cached]  {file_path.name}")
            continue
        try:
            text = file_path.read_text(encoding="utf-8")
            new_docs.append(text)
            new_ids.append(doc_id)
            new_metas.append({"filename": file_path.name, "path": str(file_path)})
        except Exception as exc:
            print(f"  [error]   {file_path.name}: {exc}")

    if new_docs:
        print(f"Embedding {len(new_docs)} new document(s) locally (all-MiniLM-L6-v2)...")
        collection.add(documents=new_docs, ids=new_ids, metadatas=new_metas)
        print(f"Done. Collection now has {collection.count()} document(s).\n")
    else:
        print(f"All {len(files)} document(s) already cached ({collection.count()} in collection).\n")

    return collection


def semantic_search(
    query: str,
    collection_name: str = RAG_COLLECTION_NAME,
    n_results: int = 3,
) -> list[dict]:
    """Embed query locally and return the top n_results most relevant documents."""
    chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    collection = chroma_client.get_or_create_collection(name=collection_name)

    if collection.count() == 0:
        raise RuntimeError("Collection is empty. Run --rag on a folder to embed documents first.")

    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, collection.count()),
    )

    return [
        {
            "id": results["ids"][0][i],
            "document": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        }
        for i in range(len(results["ids"][0]))
    ]


def rag_answer(query: str, relevant_docs: list[dict], model: str = DEFAULT_MODEL) -> str:
    """Build context from relevant_docs and ask Claude to answer query using only those docs."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing.")

    context = "\n\n".join(
        f"[{doc['metadata'].get('filename', 'doc')}]\n{doc['document']}"
        for doc in relevant_docs
    )

    client = Anthropic(api_key=api_key)
    response = client.messages.create(
        model=model,
        max_tokens=2000,
        temperature=0,
        system=(
            "You are a precise assistant. Answer the user's question using only the provided documents. "
            "Cite the document filename when referencing information. "
            "If the answer is not found in the documents, say so explicitly."
        ),
        messages=[{
            "role": "user",
            "content": f"Documents:\n{context}\n\nQuestion: {query}",
        }],
    )
    return "".join(block.text for block in response.content if hasattr(block, "text"))


def rag_interactive_loop(folder_path: Path, model: str = DEFAULT_MODEL) -> None:
    """Embed documents once, then answer queries interactively using RAG."""
    print(f"\n{'=' * 80}")
    print(f"RAG Pipeline  |  Folder: {folder_path}")
    print(f"ChromaDB path: {os.path.abspath(CHROMA_DB_PATH)}")
    print(f"{'=' * 80}\n")

    embed_documents(folder_path)

    print("Query mode active. Type 'quit' to exit.\n")

    while True:
        try:
            query = input("Query: ").strip()
        except KeyboardInterrupt:
            print("\nExiting.")
            return

        if not query:
            continue
        if query.lower() == "quit":
            print("Exiting.")
            return

        try:
            relevant = semantic_search(query, n_results=3)
            print(f"\nTop {len(relevant)} relevant document(s):")
            for i, doc in enumerate(relevant, 1):
                fname = doc["metadata"].get("filename", "unknown")
                print(f"  {i}. {fname}  (distance: {doc['distance']:.4f})")

            answer = rag_answer(query, relevant, model=model)
            print(f"\nAnswer:\n{answer}\n{'=' * 80}\n")
        except Exception as exc:
            print(f"Error: {exc}\n")


# ---------------------------------------------------------------------------
# Agentic Research Pipeline – Version 5
# ---------------------------------------------------------------------------

AGENT_TOOLS = [
    {
        "name": "search_documents",
        "description": (
            "Search the embedded document collection for content relevant to a query. "
            "Returns the top matching documents with their filenames, file paths, and text."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query to find relevant documents"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_document",
        "description": "Read the full text of a document given its file path.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the document file"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "summarize_document_tool",
        "description": (
            "Generate a structured summary of a document including title, one-sentence summary, "
            "key points, action items, and risks/open questions."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the document file"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "save_report",
        "description": "Save the completed research report as a markdown file in the reports/ folder.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Filename for the report, e.g. 'report.md'"},
                "content": {"type": "string", "description": "Full markdown content of the report"},
            },
            "required": ["filename", "content"],
        },
    },
]


def _execute_tool(name: str, tool_input: dict) -> str:
    """Dispatch a tool call to the appropriate function and return its result as a string."""
    if name == "search_documents":
        results = semantic_search(tool_input["query"], n_results=3)
        if not results:
            return "No relevant documents found."
        parts = []
        for r in results:
            fname = r["metadata"].get("filename", "unknown")
            fpath = r["metadata"].get("path", "")
            parts.append(f"Filename: {fname}\nPath: {fpath}\n\n{r['document']}")
        return "\n\n---\n\n".join(parts)

    if name == "read_document":
        path = Path(tool_input["file_path"])
        if not path.exists():
            return f"Error: file not found: {path}"
        return path.read_text(encoding="utf-8")

    if name == "summarize_document_tool":
        path = Path(tool_input["file_path"])
        if not path.exists():
            return f"Error: file not found: {path}"
        try:
            summary = summarize_document(path)
            return json.dumps(summary, indent=2)
        except Exception as exc:
            return f"Error: {exc}"

    if name == "save_report":
        REPORTS_DIR.mkdir(exist_ok=True)
        filename = tool_input["filename"]
        if not filename.endswith(".md"):
            filename += ".md"
        report_path = REPORTS_DIR / filename
        report_path.write_text(tool_input["content"], encoding="utf-8")
        return f"Report saved to {report_path.resolve()}"

    return f"Unknown tool: {name}"


def research_agent(research_goal: str, folder_path: Path, model: str = DEFAULT_MODEL) -> None:
    """Run an autonomous research agent that searches, reads, and summarizes documents,
    then saves a markdown report to the reports/ folder."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing.")

    client = Anthropic(api_key=api_key)

    print(f"\n{'=' * 80}")
    print(f"Research Agent  |  Goal: {research_goal}")
    print(f"Folder: {folder_path.resolve()}")
    print(f"{'=' * 80}\n")

    messages: list[dict] = [
        {
            "role": "user",
            "content": (
                f"Research goal: {research_goal}\n\n"
                "Use the available tools to thoroughly investigate this topic across the document "
                "collection. Search for relevant documents, read them in detail, and use "
                "summarize_document_tool on key ones. When you have gathered sufficient information, "
                "save a comprehensive, well-structured markdown report using save_report."
            ),
        }
    ]

    step = 0
    while True:
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            system=(
                "You are a thorough research agent with access to a document collection. "
                "Investigate the research goal by searching, reading, and summarizing documents. "
                "Always conclude by saving a well-structured markdown report using save_report."
            ),
            tools=AGENT_TOOLS,
            messages=messages,
        )

        # Print any narrative text the model produces
        for block in response.content:
            if hasattr(block, "text") and block.text.strip():
                print(f"[Agent] {block.text.strip()}\n")

        tool_use_blocks = [b for b in response.content if b.type == "tool_use"]

        if not tool_use_blocks:
            break

        # Execute each tool, print call + result, collect results for next turn
        tool_results = []
        for block in tool_use_blocks:
            step += 1
            args_str = json.dumps(block.input)
            if len(args_str) > 120:
                args_str = args_str[:117] + "..."
            print(f"[Step {step}] {block.name}({args_str})")

            result = _execute_tool(block.name, block.input)

            preview = result.replace("\n", " ")
            if len(preview) > 120:
                preview = preview[:117] + "..."
            print(f"           -> {preview}\n")

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": result,
            })

        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})

    print(f"{'=' * 80}")
    print(f"Agent finished. Reports saved to: {REPORTS_DIR.resolve()}")
    print(f"{'=' * 80}\n")


# ---------------------------------------------------------------------------
# Document summarisation helpers (original pipeline)
# ---------------------------------------------------------------------------

def build_prompt(document_text: str) -> str:
    return f"""Read the document below and return a JSON object with these keys:
- title: a short title for the document
- one_sentence_summary: one concise sentence
- key_points: an array of 3 to 7 important bullet points
- action_items: an array of actionable next steps, or an empty array if none are present
- risks_or_open_questions: an array of notable risks, gaps, or open questions, or an empty array if none are present

Rules:
- Return valid JSON only.
- Do not wrap the JSON in markdown fences.
- Keep the wording concise and grounded in the document.

Document:
{document_text}
"""

def count_tokens(text: str) -> int:

    return len(text) // 4


def estimate_message_tokens(messages: list[dict[str, str]]) -> int:
    return sum(count_tokens(message.get("content", "")) for message in messages)


def estimate_conversation_tokens(system_prompt: str, messages: list[dict[str, str]]) -> int:
    return count_tokens(system_prompt) + estimate_message_tokens(messages)

def summarize_document(document_path: Path, model: str = DEFAULT_MODEL) -> dict:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing. Put it in your .env file.")

    document_text = document_path.read_text(encoding="utf-8")
    # Token awareness
    estimated_tokens = count_tokens(document_text)
    max_input_tokens = 180000  # Claude Sonnet's context window
    
    if estimated_tokens > max_input_tokens:
        raise RuntimeError(f"Document too large: ~{estimated_tokens} tokens. Maximum is {max_input_tokens}.")
    
    print(f"Document size: ~{estimated_tokens} tokens")
    client = Anthropic(api_key=api_key)

    response = client.messages.create(
        model=model,
        max_tokens=2000,
        temperature=0,
        system="You are a precise document analyst.",
        messages=[{"role": "user", "content": build_prompt(document_text)}],
    )

    content = "".join(block.text for block in response.content if hasattr(block, "text"))
    return json.loads(content)


def format_report(summary: dict, source_path: Path) -> str:
    lines = [
        f"Document: {source_path}",
        f"Title: {summary.get('title', 'Untitled')}",
        f"Summary: {summary.get('one_sentence_summary', '')}",
        "",
        "Key Points:",
    ]

    for item in summary.get("key_points", []):
        lines.append(f"- {item}")

    lines.append("")
    lines.append("Action Items:")
    action_items = summary.get("action_items", [])
    if action_items:
        for item in action_items:
            lines.append(f"- {item}")  
    else:
        lines.append("- None")

    lines.append("")
    lines.append("Risks / Open Questions:")
    risks = summary.get("risks_or_open_questions", [])
    if risks:
        for item in risks:
            lines.append(f"- {item}")
    else:
        lines.append("- None")

    return "\n".join(lines)


def summarize_folder(folder_path: Path, model: str = DEFAULT_MODEL) -> list[tuple[Path, dict, str]]:
    """Summarize all .txt and .md files in `folder_path` (recursively).

    Returns a list of (file_path, summary_dict, document_text) tuples.
    Skips files that fail to summarize (prints error and continues).
    """
    if not folder_path.exists():
        raise RuntimeError(f"Folder does not exist: {folder_path}")
    if not folder_path.is_dir():
        raise RuntimeError(f"Path is not a folder: {folder_path}")

    # Collect .txt and .md files recursively and sort for stable order
    txt_files = list(folder_path.rglob("*.txt"))
    md_files = list(folder_path.rglob("*.md"))
    files = sorted(set(txt_files + md_files))

    if not files:
        print(f"No .txt or .md files found in {folder_path}")
        return []

    results = []
    for file_path in files:
        print("\n" + "=" * 80)
        print(f"Summarizing: {file_path}")
        try:
            document_text = file_path.read_text(encoding="utf-8")
            summary = summarize_document(file_path, model=model)
            print(format_report(summary, file_path))
            results.append((file_path, summary, document_text))
        except Exception as exc:
            print(f"Error summarizing {file_path}: {exc}")
    
    print(f"\nFinished summarizing folder. Processed {len(results)} document(s).")
    return results


def conversation_mode(
    file_path: Path, 
    document_text: str, 
    summary: dict, 
    model: str = DEFAULT_MODEL
) -> None:
    """Enter an interactive conversation loop about a specific document.
    
    Maintains full conversation history so Claude remembers context.
    User can type 'quit' to exit or a number to switch documents.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is missing. Put it in your .env file.")

    client = Anthropic(api_key=api_key)

    # Build system prompt with document context
    system_prompt = f"""You are a helpful assistant discussing a document.

Document Title: {summary.get('title', 'Untitled')}
Document Summary: {summary.get('one_sentence_summary', '')}

Full Document Content:
{document_text}

Answer questions about this document clearly and accurately. Reference specific parts when relevant."""
    
    # Initialize conversation history
    messages = []
    
    print(f"\n{'=' * 80}")
    print(f"Entering conversation mode for: {file_path.name}")
    print(f"Title: {summary.get('title', 'Untitled')}")
    print(f"Summary: {summary.get('one_sentence_summary', '')}")
    print(f"\nType 'quit' to exit or a document number to switch documents.")
    print(f"{'=' * 80}\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
        except KeyboardInterrupt:
            print("\nExiting conversation mode.")
            return
        
        if not user_input:
            continue
        
        if user_input.lower() == "quit":
            print("Exiting conversation mode.")
            return

        # Estimate tokens with this new message
        projected_messages = messages + [{"role": "user", "content": user_input}]
        estimated_total_tokens = estimate_conversation_tokens(system_prompt, projected_messages)
        if estimated_total_tokens >= CONVERSATION_TOKEN_WARNING_THRESHOLD:
            remaining_tokens = max(CONVERSATION_TOKEN_LIMIT - estimated_total_tokens, 0)
            print(
                f"\n⚠️  Token usage: ~{estimated_total_tokens:,} tokens "
                f"(system prompt + message history). Space left: ~{remaining_tokens:,}.\n"
            )
            if estimated_total_tokens >= CONVERSATION_TOKEN_LIMIT:
                print(
                    "⚠️  At or above 150,000-token limit. Older messages will be trimmed after this exchange."
                )
        
        # Check if user wants to switch documents (return the number)
        if user_input.isdigit():
            # Return a special signal to main() to switch documents
            # We'll store this in a way that main() can detect
            return int(user_input)
        
        # Add user message to history
        messages.append({"role": "user", "content": user_input})
        
        try:
            response = client.messages.create(
                model=model,
                max_tokens=1500,
                temperature=0.7,
                system=system_prompt,
                messages=messages,
            )
            
            assistant_message = "".join(
                block.text for block in response.content if hasattr(block, "text")
            )
            
            # Add assistant response to history
            messages.append({"role": "assistant", "content": assistant_message})
            
            # Estimate tokens after reply and warn/trim if needed
            estimated_total_tokens = estimate_conversation_tokens(system_prompt, messages)
            if estimated_total_tokens >= CONVERSATION_TOKEN_WARNING_THRESHOLD:
                remaining_tokens = max(CONVERSATION_TOKEN_LIMIT - estimated_total_tokens, 0)
                print(
                    f"(Token usage: ~{estimated_total_tokens:,} tokens; "
                    f"space left: ~{remaining_tokens:,} tokens)"
                )
            
            # Auto-trim old messages if approaching limit
            if estimated_total_tokens >= CONVERSATION_TOKEN_WARNING_THRESHOLD:
                # Keep removing oldest user-assistant pairs until we're under the threshold
                while len(messages) >= 2 and estimate_conversation_tokens(system_prompt, messages) >= CONVERSATION_TOKEN_WARNING_THRESHOLD:
                    messages.pop(0)  # Remove oldest user message
                    if messages:  # Remove paired assistant response if it exists
                        messages.pop(0)
                trimmed_tokens = estimate_conversation_tokens(system_prompt, messages)
                print(f"(Trimmed conversation history to {len(messages)} messages. New total: ~{trimmed_tokens:,} tokens)\n")
            else:
                print()
            
            print(f"Assistant: {assistant_message}\n")
        except Exception as e:
            print(f"Error: {e}\n")


def interactive_conversation_loop(
    results: list[tuple[Path, dict, str]],
    model: str = DEFAULT_MODEL
) -> None:
    """Interactive loop: list documents, let user pick one, enter conversation mode.
    
    Allows switching between documents by typing a number.
    """
    if not results:
        print("No documents to discuss.")
        return
    
    while True:
        # Display document list
        print(f"\n{'=' * 80}")
        print("Documents processed:")
        for idx, (file_path, summary, _) in enumerate(results, start=1):
            title = summary.get("title", "Untitled")
            print(f"{idx}. {file_path.name} - {title}")
        print(f"{'=' * 80}")
        
        try:
            choice = input("Pick a document number (or 'quit' to exit): ").strip()
        except KeyboardInterrupt:
            print("\nExiting.")
            return
        
        if choice.lower() == "quit":
            print("Exiting.")
            return
        
        if not choice.isdigit():
            print("Invalid input. Please enter a number or 'quit'.")
            continue
        
        idx = int(choice) - 1
        if idx < 0 or idx >= len(results):
            print(f"Invalid choice. Please pick a number between 1 and {len(results)}.")
            continue
        
        file_path, summary, document_text = results[idx]
        conversation_mode(file_path, document_text, summary, model=model)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize documents, run a RAG pipeline, or run an agentic research pipeline."
    )
    parser.add_argument("document", type=Path, help="Path to a document or folder")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Anthropic model name")
    parser.add_argument(
        "--rag",
        action="store_true",
        help="Run the RAG pipeline on a folder using local embeddings",
    )
    parser.add_argument(
        "--agent",
        type=str,
        metavar="GOAL",
        help="Run the agentic research pipeline with the given research goal (requires a folder path)",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    if args.agent:
        if not args.document.is_dir():
            print(f"Error: --agent requires a folder path, got: {args.document}")
            raise SystemExit(1)
        embed_documents(args.document)
        research_agent(args.agent, args.document, model=args.model)
    elif args.rag:
        if not args.document.is_dir():
            print(f"Error: --rag requires a folder path, got: {args.document}")
            raise SystemExit(1)
        rag_interactive_loop(args.document, model=args.model)
    elif args.document.is_dir():
        results = summarize_folder(args.document, model=args.model)
        if results:
            interactive_conversation_loop(results, model=args.model)
    else:
        summary = summarize_document(args.document, model=args.model)
        print(format_report(summary, args.document))


if __name__ == "__main__":
    main()