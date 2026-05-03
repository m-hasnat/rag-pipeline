import os
from langchain_openai.embeddings import OpenAIEmbeddings
from langchain_chroma import Chroma


def get_embedding():
    # Returns the OpenAI embedding model
    return OpenAIEmbeddings(
        model="text-embedding-ada-002",
        openai_api_key=os.environ["OPENAI_API_KEY"]
    )


def store_chunks_in_chromaDB(pages_char_split, persist_directory):
    # Embeds chunks and stores them in a new Chroma vector store on disk
    embedding = get_embedding()
    return Chroma.from_documents(
        documents=pages_char_split,
        embedding=embedding,
        persist_directory=persist_directory
    )


def load_from_dir(persist_directory):
    # Loads an existing Chroma vector store from disk
    embedding = get_embedding()
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding
    )


def retrieve_chunks(persist_directory, pages_char_split):
    # Creates a new vector store if none exists, otherwise loads the existing one
    if not os.path.exists(persist_directory):
        return store_chunks_in_chromaDB(pages_char_split, persist_directory)
    else:
        return load_from_dir(persist_directory)
