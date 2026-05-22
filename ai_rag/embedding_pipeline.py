import os
import boto3
import pandas as pd

from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

import chromadb


# =====================================================
# AWS S3 CONFIG
# =====================================================

BUCKET_NAME = "customer360-masoom-2026"
PREFIX = "ai/rag/unified_rag_dataset/"


# =====================================================
# AWS SESSION
# =====================================================

session = boto3.Session(
    profile_name="dev1",
    region_name="ap-south-1"
)

s3 = session.client("s3")


# =====================================================
# READ FILES FROM S3
# =====================================================

print("\nReading files from S3...\n")

response = s3.list_objects_v2(
    Bucket=BUCKET_NAME,
    Prefix=PREFIX
)

documents = []

for obj in response.get("Contents", []):

    key = obj["Key"]

    # Read only Spark output files
    if "part-" in key:

        print(f"Reading file: {key}")

        file_obj = s3.get_object(
            Bucket=BUCKET_NAME,
            Key=key
        )

        text = file_obj["Body"] \
            .read() \
            .decode("utf-8")

        documents.append(text)

print(f"\nTotal documents loaded: {len(documents)}")


# =====================================================
# TEXT CHUNKING
# =====================================================

print("\nStarting text chunking...\n")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chunks = []

for doc in documents:

    split_chunks = text_splitter.split_text(doc)

    chunks.extend(split_chunks)

print(f"\nTotal chunks created: {len(chunks)}")


# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

print("\nLoading embedding model...\n")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# =====================================================
# CREATE CHROMADB VECTOR DATABASE
# =====================================================

print("\nCreating ChromaDB vector store...\n")

client = chromadb.PersistentClient(
    path="./vectordb"
)

collection = client.get_or_create_collection(
    name="customer360_rag"
)

print("Vector DB ready!")


# =====================================================
# GENERATE EMBEDDINGS (BATCH PROCESSING)
# =====================================================

print("\nGenerating embeddings in batches...\n")

batch_size = 100

for i in range(0, len(chunks), batch_size):

    batch_chunks = chunks[i:i + batch_size]

    # Generate embeddings for entire batch
    batch_embeddings = embedding_model.encode(
        batch_chunks,
        show_progress_bar=False
    ).tolist()

    # Create unique IDs
    batch_ids = [
        str(idx)
        for idx in range(i, i + len(batch_chunks))
    ]

    # Store in ChromaDB
    collection.add(
        ids=batch_ids,
        documents=batch_chunks,
        embeddings=batch_embeddings
    )

    print(f"Processed {i + len(batch_chunks)} / {len(chunks)} chunks")


print("\nEmbeddings generation completed successfully!")


# =====================================================
# VERIFY VECTOR DATABASE
# =====================================================

total_vectors = collection.count()

print(f"\nTotal vectors stored in ChromaDB: {total_vectors}")


# =====================================================
# SAMPLE SEMANTIC SEARCH TEST
# =====================================================

print("\nRunning sample semantic search...\n")

query = "Customers with high churn risk"

query_embedding = embedding_model.encode(
    query
).tolist()

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)


# =====================================================
# DISPLAY RESULTS
# =====================================================

print("\nTop Matching Results:\n")

for idx, doc in enumerate(results["documents"][0]):

    print(f"\nResult {idx + 1}:\n")
    print(doc)

    print("\n" + "=" * 100)

    # python embedding_pipeline.py