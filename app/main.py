"""
main.py

Entrypoint for the SolveSchools AI assistant (school management system).
This is the Python equivalent of the PHP pattern you're used to:

    $pipeline = new RAGIngestionPipeline(...);
    $vectorstore = $pipeline->build();

In Python:

    pipeline = RAGIngestionPipeline(...)   # instantiate the object
    vectorstore = pipeline.build()         # call a method on it

Same idea, different syntax: import the class, create an instance,
call methods on that instance.
"""

import logging
from pathlib import Path

from langchain_classic.chains import create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable
from langchain_deepseek import ChatDeepSeek

from ingestion import RAGIngestionPipeline

logging.basicConfig(
    level="INFO",
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Anchor paths to this file's own location, not the current working
# directory. main.py lives in .../rag/app/, and docs/db live in .../rag/,
# so we go up one level from this file. This way `python main.py` works
# the same whether you run it from rag/, rag/app/, or anywhere else.
BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_PATH = BASE_DIR / "docs"
PERSIST_DIRECTORY = BASE_DIR / "db" / "chroma_db"

# Rewrites a follow-up question ("and after that?") into a standalone
# question ("what setting comes after grade ranges?") using chat history,
# so the retriever gets something it can actually search on.
CONTEXTUALIZE_SYSTEM_PROMPT = (
    "Given a chat history and the latest user question which might "
    "reference context in the chat history, formulate a standalone "
    "question which can be understood without the chat history. "
    "Do NOT answer the question, just reformulate it if needed and "
    "otherwise return it as is."
)

SYSTEM_PROMPT = (
    "You are the AI assistant for a school (SolveSchools). "
    "Answer the student/parent's question using the context below and, "
    "where relevant, information already established earlier in this "
    "conversation. If the answer isn't in the context or the conversation "
    "so far, say you don't have that information and suggest they contact "
    "the school office directly. Be concise and friendly.\n\n"
    "Context:\n{context}"
)

from typing import Optional

_pipeline: Optional[RAGIngestionPipeline] = None


def get_pipeline() -> RAGIngestionPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGIngestionPipeline(
            docs_path=str(DOCS_PATH),
            persist_directory=str(PERSIST_DIRECTORY),
            chunk_size=1000,
            chunk_overlap=150,
        )
    return _pipeline


def build_qa_chain() -> Runnable:
    """Wire up the ingestion pipeline + history-aware retriever + LLM into a QA chain."""
    pipeline = get_pipeline()

    # Builds the store on first run; on later runs it syncs (only
    # new/changed files get re-embedded) instead of doing it all again.
    pipeline.build()

    retriever = pipeline.as_retriever(search_kwargs={"k": 6})
    llm = ChatDeepSeek(model="deepseek-chat", temperature=0)

    # Step 1: turn (chat_history + latest question) into a standalone
    # search query, then retrieve documents for it.
    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", CONTEXTUALIZE_SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_prompt)

    # Step 2: answer using the retrieved context, also passing chat_history
    # so the model can naturally handle "the one you just mentioned" etc.
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    combine_docs_chain = create_stuff_documents_chain(llm, answer_prompt)

    return create_retrieval_chain(history_aware_retriever, combine_docs_chain)


def main() -> None:
    try:
        qa_chain = build_qa_chain()
    except Exception as exc:
        logger.error("Failed to initialize the assistant: %s", exc)
        return

    print("SolveSchools AI Assistant is ready. Type 'exit' to quit.\n")

    # In-memory conversation history for this session. Cleared when the
    # program exits — see the note below if you need it to persist longer.
    chat_history: list = []

    while True:
        question = input("You: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        try:
            result = qa_chain.invoke({"input": question, "chat_history": chat_history})
        except Exception as exc:
            logger.error("Error answering question: %s", exc)
            print("Sorry, something went wrong answering that. Please try again.\n")
            continue

        answer = result["answer"]
        print(f"\nAssistant: {answer}\n")

        chat_history.append(HumanMessage(content=question))
        chat_history.append(AIMessage(content=answer))


if __name__ == "__main__":
    main()