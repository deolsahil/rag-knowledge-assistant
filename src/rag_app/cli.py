import logging
import shlex

from rag_app.agent import run_agent
from rag_app.file_ingest import ingest_local_file
from rag_app.rag_pipeline import create_keyword_index, create_llm, create_vector_store
from rag_app.orbit_tracing import initialize as orbit_initialize, flush as orbit_flush

EXIT_COMMANDS = {"exit", "quit", "bye", "/exit", "/quit", "/bye"}
MAX_HISTORY = 6  # last 3 exchanges


def print_sources(sources):
    if not sources:
        return
    print("\nSources:")
    for s in sources:
        methods = ", ".join(s["methods"])
        print(f"  [{s['citation_id']}] {s['source_file']}, page {s['page']} ({methods})")


def main():
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s")

    orbit_initialize(app_id="rag-knowledge-assistant")
    vector_store = create_vector_store()
    keyword_index = create_keyword_index()
    llm = create_llm()

    print("RAG ready. Type /debug to toggle tool-call tracing, 'exit' to quit.")
    print("-" * 80)

    debug = False
    history = []

    while True:
        question = input("Ask a question: ").strip()

        if question.lower() in EXIT_COMMANDS:
            print("Goodbye.")
            break

        if not question:
            continue

        if question == "/debug":
            debug = not debug
            print(f"Debug {'on' if debug else 'off'}.")
            continue

        if question.startswith("/add "):
            try:
                parts = shlex.split(question)
                if len(parts) != 2:
                    print("Usage: /add /path/to/file.pdf")
                    continue
                result = ingest_local_file(parts[1])
                vector_store = create_vector_store()
                keyword_index = create_keyword_index()
                print(f"Added: {result['saved_to']} ({result['chunks_indexed']} chunks)")
            except Exception as e:
                print(f"Failed to add file: {e}")
            continue

        result = run_agent(llm, vector_store, keyword_index, question, history[-MAX_HISTORY * 2:])
        orbit_flush()

        print()
        if debug:
            for tc in result["tool_calls"]:
                args_str = ", ".join(f"{k}={v!r}" for k, v in tc["args"].items())
                print(f"  [tool] {tc['name']}({args_str})")
            print()

        print(result["answer"])
        print_sources(result["sources"])
        print("-" * 80)

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": result["answer"]})
        if len(history) > MAX_HISTORY * 2:
            history = history[-MAX_HISTORY * 2:]


if __name__ == "__main__":
    main()
