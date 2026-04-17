import logging
import os
from typing import List

import pymupdf4llm

from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_core.documents import Document

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_folder(folder_path: str) -> List[Document]:
    documents = []

    # Define headers
    headers_to_split_on = [
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]

    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on
    )

    for file in os.listdir(folder_path):
        if file.endswith(".pdf"):
            path = os.path.join(folder_path, file)
            logger.info(f"Processing: {file}")

            try:
                # ✅ Convert PDF → Markdown
                markdown = pymupdf4llm.to_markdown(path)

                # ✅ Split using headers
                split_docs = splitter.split_text(markdown)

                # ✅ Convert to LangChain Documents
                for d in split_docs:
                    documents.append(
                        Document(
                            page_content=d.page_content,
                            metadata={
                                "source": file,
                                **d.metadata  # includes h1, h2, etc.
                            }
                        )
                    )

            except Exception as e:
                logger.error(f"Error processing {file}: {e}")

    return documents


# 🔥 Example usage
if __name__ == "__main__":
    docs = load_folder("/workspaces/codespaces-blank/GenAI/PDF")

    logger.info(f"Loaded {len(docs)} documents")
    print(docs[0])