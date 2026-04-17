from typing import Optional

from config import CHAT_MODEL_NAME, GROQ_API_KEY, OPENAI_API_KEY
from langchain.chat_models import init_chat_model
from vector_store import get_huggingface_embeddings, load_chroma_vector_store


def build_default_llm(model_name: str = CHAT_MODEL_NAME):
    """Create the default LLM for answering questions."""
    normalized_name = model_name.lower()

    if normalized_name == "groq":
        model_name = "groq:llama-3.3-70b-versatile"
        normalized_name = model_name

    if normalized_name.startswith("groq"):
        if not GROQ_API_KEY:
            raise EnvironmentError(
                "GROQ_API_KEY is required for the Groq model. "
                "Set it in your .env file."
            )

    if not normalized_name.startswith("groq") and not OPENAI_API_KEY:
        raise EnvironmentError(
            "OPENAI_API_KEY is required for OpenAI models. "
            "Set it in your .env file."
        )

    try:
        return init_chat_model(model_name)
    except ImportError as exc:
        raise ImportError(
            "Unable to initialize the chat model. "
            "Ensure langchain-groq is installed for Groq or OpenAI support is available."
        ) from exc


def create_rag_chain(
    persist_directory: str = "chroma_db",
    collection_name: str = "pdf_documents",
    embeddings_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    model_name: str = CHAT_MODEL_NAME,
    llm: Optional[object] = None,
):
    """Create a simple RAG pipeline using a retriever and LLM."""
    embeddings = get_huggingface_embeddings(model_name=embeddings_model_name)
    vector_store = load_chroma_vector_store(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embeddings=embeddings,
    )
    llm = llm or build_default_llm(model_name=model_name)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    # Return a simple callable that retrieves docs and passes them to the LLM
    def answer(question: str) -> str:
        if hasattr(retriever, "get_relevant_documents"):
            docs = retriever.get_relevant_documents(question)
        elif hasattr(retriever, "_get_relevant_documents"):
            try:
                docs = retriever._get_relevant_documents(question, run_manager=None)
            except TypeError:
                docs = retriever._get_relevant_documents(question)
        elif hasattr(retriever, "invoke"):
            docs = retriever.invoke(question)
        else:
            raise AttributeError(
                "Retriever does not support get_relevant_documents, "
                "_get_relevant_documents, or invoke."
            )

        context = "\n\n".join(
            [
                f"Source: {doc.metadata.get('source', 'unknown')}\n{doc.page_content}"
                for doc in docs
            ]
        )
        prompt = (
            f"Context:\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer:"
        )

        if hasattr(llm, "predict"):
            return llm.predict(text=prompt)

        if hasattr(llm, "invoke"):
            result = llm.invoke(prompt)
            if hasattr(result, "content"):
                return result.content
            return str(result)

        if hasattr(llm, "generate"):
            result = llm.generate([prompt])
            if hasattr(result, "content"):
                return result.content
            return str(result)

        raise AttributeError(
            "LLM object does not have predict, invoke, or generate methods."
        )

    return answer


def answer_query(rag_chain, question: str) -> str:
    """Query the RAG chain and return a concise answer."""
    return rag_chain(question)
