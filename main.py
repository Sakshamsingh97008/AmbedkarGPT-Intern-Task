
import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama

CHROMA_DIR = "chroma_db"
SPEECH_FILE = "speech.txt"


def build_vectorstore(recreate=False):
    if recreate and os.path.exists(CHROMA_DIR):
        import shutil
        shutil.rmtree(CHROMA_DIR)

    print("Loading document...")
    loader = TextLoader(SPEECH_FILE, encoding="utf-8")
    docs = loader.load()

    print("Splitting text...")
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=800,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)

    print("Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    print("Creating Chroma DB...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    vectordb.persist()

    print("Vectorstore ready.")
    return vectordb


def get_retriever():
    print("Loading DB...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings
    )
    retriever = vectordb.as_retriever(search_kwargs={"k": 3})
    return retriever


def run_rag_query(query, retriever, llm):
    docs = retriever.invoke(query)


    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
You are an AI assistant. Use the following context to answer the question.

Context:
{context}

Question:
{query}

Answer:
"""
    return llm.invoke(prompt)


def main():
    if not os.path.exists(CHROMA_DIR) or not os.listdir(CHROMA_DIR):
        print("No DB found → Creating now…")
        build_vectorstore()
    else:
        print("Using existing DB.")

    retriever = get_retriever()

    if os.environ.get("SKIP_OLLAMA") != "1":
        llm = Ollama(model="mistral")
    else:
        llm = None

    print("\nAmbedkarGPT Ready (type 'exit' to quit)\n")

    while True:
        q = input("Q> ").strip()
        if q.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break

        if os.environ.get("SKIP_OLLAMA") == "1":
            docs = retriever.invoke(q)

            print("\n--- Retrieved Context ---")
            for d in docs:
                print(d.page_content + "\n")
            print("-------------------------\n")
            continue

        answer = run_rag_query(q, retriever, llm)
        print("\nAnswer:\n", answer, "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    if args.rebuild:
        build_vectorstore(recreate=True)

    main()
