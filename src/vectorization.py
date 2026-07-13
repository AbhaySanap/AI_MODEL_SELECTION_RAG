import os
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

CHROMA_DIR = "chroma_db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class Vectorizer:
    def __init__(self):
        pass
    def hfembedder(self, chunks=None):
        # The embedding model is downloaded during setup.  Loading from the
        # local cache avoids a network check every time the RAG app starts.
        embedding_model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"local_files_only": True},
        )

        if Path(CHROMA_DIR).exists():
            print("Loading existing Chroma DB...")
            vector_db = Chroma(
                persist_directory = CHROMA_DIR,
                embedding_function = embedding_model,
            )

        else:
            print("Creating new Chroma DB...")
            vector_db = Chroma.from_documents(
                documents = chunks,
                embedding = embedding_model,
                persist_directory= CHROMA_DIR,
            )

        print("Chroma DB is Created")

        return vector_db
