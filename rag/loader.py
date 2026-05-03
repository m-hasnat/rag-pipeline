import os
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters.markdown import MarkdownHeaderTextSplitter
from langchain_text_splitters.character import CharacterTextSplitter


def document_loader():
    # Loads document.txt from the project root
    root = os.path.join(os.path.dirname(__file__), "..")
    loader = TextLoader(os.path.join(root, "document.txt"))
    return loader.load()


def chunks_splitter(pages):
    # Splits document into sections by ### markdown headers
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("###", "Lesson Title")]
    )
    return md_splitter.split_text(pages[0].page_content)


def char_splitter(pages_md_split):
    # Cleans whitespace then splits each section into 500-char chunks with 50-char overlap
    for i in range(len(pages_md_split)):
        pages_md_split[i].page_content = ' '.join(pages_md_split[i].page_content.split())
    splitter = CharacterTextSplitter(
        separator=".",
        chunk_size=500,
        chunk_overlap=50
    )
    return splitter.split_documents(pages_md_split)
