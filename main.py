import argparse
import logging
from pathlib import Path

from config import (
    CHAT_MODEL_NAME,
    COLLECTION_NAME,
    EMBEDDINGS_MODEL_NAME,
    PERSIST_DIR,
)
from pdf_parser import split_pdf_to_documents
from rag_pipeline import create_rag_chain
from vector_store import create_chroma_vector_store

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def ingest_pdf(pdf_path: str, persist_dir: str, collection_name: str) -> None:
    """Ingest PDF content into the Chroma vector store."""
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    documents = split_pdf_to_documents(str(path))
    create_chroma_vector_store(
        documents,
        persist_directory=persist_dir,
        collection_name=collection_name,
    )
    logger.info(
        f"Ingested {len(documents)} document chunks into Chroma '{collection_name}' at "
        f"'{persist_dir}'."
    )


def query_pdf(
    question: str,
    persist_dir: str,
    collection_name: str,
    embeddings_model_name: str,
    chat_model_name: str,
) -> str:
    """Run a RAG query against the Chroma vector store."""
    chain = create_rag_chain(
        persist_directory=persist_dir,
        collection_name=collection_name,
        embeddings_model_name=embeddings_model_name,
        model_name=chat_model_name,
    )
    return chain(question)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Modular RAG pipeline for PDF documents using Chroma and LangChain."
        )
    )
    parser.add_argument("--pdf", type=str, help="Path to the PDF file to ingest.")
    parser.add_argument("--query", type=str, help="Question to ask the loaded Chroma database.")
    parser.add_argument(
        "--persist-dir",
        type=str,
        default=PERSIST_DIR,
        help="Directory where Chroma stores persisted embeddings.",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=COLLECTION_NAME,
        help="Name of the Chroma collection to use.",
    )
    parser.add_argument(
        "--embeddings-model-name",
        type=str,
        default=EMBEDDINGS_MODEL_NAME,
        help="HuggingFace embeddings model name.",
    )
    parser.add_argument(
        "--chat-model-name",
        type=str,
        default=CHAT_MODEL_NAME,
        help="Chat model name to use for RAG (for example, groq).",
    )
    return parser


def interactive_mode(
    persist_dir: str,
    collection_name: str,
    embeddings_model_name: str,
    chat_model_name: str,
) -> None:
    """Run the RAG pipeline in interactive mode."""
    import os
    
    if not os.path.exists(persist_dir):
        logger.error(f"Vector store not found at '{persist_dir}'.")
        print("❌ Vector store not found at '{persist_dir}'.")
        print("Please ingest a PDF first:")
        print(f"  python main.py --pdf <path/to/file.pdf> --persist-dir {persist_dir}")
        return

    logger.info("Vector store loaded. Ready for questions!")
    print("\n✅ Vector store loaded. Ready for questions!")
    print("Type 'exit' or 'quit' to stop.\n")
    
    while True:
        try:
            question = input("❓ Ask a question: ").strip()
            
            if question.lower() in ("exit", "quit"):
                logger.info("User exited interactive mode")
                print("\nGoodbye! 👋")
                break
            
            if not question:
                logger.warning("Empty question entered")
                print("⚠️  Please enter a question.")
                continue
            
            print("\n⏳ Searching and generating answer...")
            logger.info(f"Processing question: {question}")
            answer = query_pdf(
                question,
                persist_dir,
                collection_name,
                embeddings_model_name,
                chat_model_name,
            )
            print(f"\n✅ Answer:\n{answer}\n")
            
        except KeyboardInterrupt:
            logger.info("User interrupted with Ctrl+C")
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            logger.error(f"Error processing question '{question}': {e}")
            print(f"\n❌ Error: {e}\n")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.pdf:
        ingest_pdf(args.pdf, args.persist_dir, args.collection_name)

    if args.query:
        answer = query_pdf(
            args.query,
            args.persist_dir,
            args.collection_name,
            args.embeddings_model_name,
            args.chat_model_name,
        )
        logger.info(f"Query result: {answer}")
        print("\nAnswer:\n", answer)

    # Launch interactive mode if no arguments provided
    if not args.pdf and not args.query:
        interactive_mode(
            args.persist_dir,
            args.collection_name,
            args.embeddings_model_name,
            args.chat_model_name,
        )


if __name__ == "__main__":
    main()

