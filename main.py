import warnings
warnings.filterwarnings("ignore")

from rag.loader import document_loader, chunks_splitter, char_splitter
from rag.vectorstore import retrieve_chunks
from rag.chain import build_chain

def chat_loop(chain):
    print("Ask me anything about the AI course. Type 'quit' to exit.\n")
    while True:
        question = input("You: ")
        if question.lower() == "quit":
            break
        response = chain.invoke(question)
        print(f"\nAI: {response}\n")

def main():
    pages = document_loader()
    pages_md_split = chunks_splitter(pages)
    pages_char_split = char_splitter(pages_md_split)

    persist_directory = "./ai-lessons-vectorstore"
    vectorstore = retrieve_chunks(persist_directory, pages_char_split)

    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 2}
    )

    chain = build_chain(retriever)
    chat_loop(chain)

if __name__ == "__main__":
    main()

