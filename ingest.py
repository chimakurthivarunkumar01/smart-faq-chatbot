import argparse
import os
import sys
from src.rag_pipeline import RAGPipeline
from src.sample_data import SAMPLE_FAQ


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--endee-url", type=str, default=os.getenv("ENDEE_URL", "http://localhost:8080"))
    args = parser.parse_args()

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("OPENAI_API_KEY is not set.")
        sys.exit(1)

    pipeline = RAGPipeline(endee_url=args.endee_url, openai_api_key=api_key)

    if args.sample:
        count = pipeline.ingest_text(SAMPLE_FAQ)
        print(f"Ingested {count} chunks from sample FAQ.")

    elif args.file:
        if not os.path.exists(args.file):
            print(f"File not found: {args.file}")
            sys.exit(1)
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read()
        count = pipeline.ingest_text(text)
        print(f"Ingested {count} chunks from {args.file}.")

    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
