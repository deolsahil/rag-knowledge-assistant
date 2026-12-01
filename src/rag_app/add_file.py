import argparse

from rag_app.file_ingest import ingest_local_file


def main():
    parser = argparse.ArgumentParser(
        description="Add a PDF or TXT file to the local RAG data folder and rebuild the index."
    )

    parser.add_argument(
        "file_path",
        help="Path to the PDF or TXT file to add."
    )

    args = parser.parse_args()

    result = ingest_local_file(args.file_path)

    print("File added successfully.")
    print(f"Saved to: {result['saved_to']}")
    print(f"Documents indexed: {result['documents_indexed']}")
    print(f"Chunks indexed: {result['chunks_indexed']}")


if __name__ == "__main__":
    main()