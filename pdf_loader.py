import os
import numpy as np
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pathlib import Path
from embedding import EmbeddingManager
from vector import VectorStore


## Read all the pdf's in the directory
def process_all_pdf(pdf_directory):
    all_documents = []
    pdf_dir = Path(pdf_directory)

    pdf_files = list(pdf_dir.glob("**/*.pdf"))

    print(f"Found {len(pdf_files)} PDF files to process")

    for pdf_file in pdf_files:
        print(f"\nProcessing: {pdf_file.name}")
        try:
            loader = PyMuPDFLoader(str(pdf_file))
            documents = loader.load()

            all_documents.extend(documents)
            print(f" Loaded {len(documents)} pages")

        except Exception as e:
            print(" Error {}".format(e))
    
    print(f"\nTotal document loaded : {len(all_documents)}")
    return all_documents

all_pdf_documents = process_all_pdf("data/pdf")

## Text splitting get into chunks

def split_documents(documnets,chunk_size=1000,chunk_overlap=200):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n","\n"," ",""],
    )

    split_docs = text_splitter.split_documents(documnets)
    print(f"split {len(documnets)} documents into {len(split_docs)} chunks")

    if split_docs:
        print("\nExample chunks")
        print(f"content: {split_docs[0].page_content[:200]} ...")
        print(f"Metadata: {split_docs[0].metadata}")

    return split_docs

chunks = split_documents(all_pdf_documents)

embed = EmbeddingManager()
vectorstore = VectorStore()
### Convert the text to embeddings
texts=[doc.page_content for doc in chunks]

## Generate the Embeddings

embeddings=embed.generate_embedding(texts)

##store int he vector dtaabase
vectorstore.add_documents(chunks,embeddings)


