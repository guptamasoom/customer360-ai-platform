import os
import shutil
import boto3

from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

import chromadb


# =====================================================
# AWS CONFIGURATION
# =====================================================

session = boto3.Session(
    profile_name="dev1",
    region_name="ap-south-1"
)

s3 = session.client("s3")

BUCKET_NAME = "customer360-masoom-2026"


# =====================================================
# DELETE OLD VECTOR DATABASE
# =====================================================

if os.path.exists("./vectordb"):

    shutil.rmtree("./vectordb")

    print("Old vector database deleted!")


# =====================================================
# CREATE CHROMADB CLIENT
# =====================================================

client = chromadb.PersistentClient(
    path="./vectordb"
)


# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

print("\nLoading embedding model...\n")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# =====================================================
# TEXT SPLITTER CONFIGURATION
# =====================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)


# =====================================================
# COLLECTION CONFIGURATION
# =====================================================

collections_config = {

    "customer360_collection":
        "ai/rag/customer360/",

    "support_collection":
        "ai/rag/support/",

    "campaign_collection":
        "ai/rag/campaigns/",

    "usage_collection":
        "ai/rag/usage/",

    "sales_collection":
        "ai/rag/sales/"
}


# =====================================================
# PROCESS EACH COLLECTION
# =====================================================

for collection_name, prefix in collections_config.items():

    print("\n" + "=" * 80)
    print(f"Processing collection: {collection_name}")
    print("=" * 80)

    # -------------------------------------------------
    # CREATE COLLECTION
    # -------------------------------------------------

    collection = client.get_or_create_collection(
        name=collection_name
    )

    # -------------------------------------------------
    # READ FILES FROM S3
    # -------------------------------------------------

    response = s3.list_objects_v2(
        Bucket=BUCKET_NAME,
        Prefix=prefix
    )

    documents = []

    for obj in response.get("Contents", []):

        key = obj["Key"]

        if "part-" in key:

            print(f"\nReading file: {key}")

            file_obj = s3.get_object(
                Bucket=BUCKET_NAME,
                Key=key
            )

            text = file_obj["Body"] \
                .read() \
                .decode("utf-8")

            documents.append(text)

    print(f"\nTotal documents loaded: {len(documents)}")


    # -------------------------------------------------
    # CHUNK TEXT
    # -------------------------------------------------

    chunks = []

    for doc in documents:

        split_chunks = text_splitter.split_text(doc)

        chunks.extend(split_chunks)

    print(f"Total chunks created: {len(chunks)}")


    # -------------------------------------------------
    # GENERATE EMBEDDINGS
    # -------------------------------------------------

    print("\nGenerating embeddings...\n")

    batch_size = 100

    for i in range(0, len(chunks), batch_size):

        batch_chunks = chunks[i:i + batch_size]

        # Generate embeddings
        batch_embeddings = embedding_model.encode(
            batch_chunks,
            show_progress_bar=False
        ).tolist()

        # Create IDs
        batch_ids = [
            f"{collection_name}_{idx}"
            for idx in range(i, i + len(batch_chunks))
        ]

        # Add metadata
        batch_metadata = [
            {"source": collection_name}
            for _ in batch_chunks
        ]

        # Store in ChromaDB
        collection.add(
            ids=batch_ids,
            documents=batch_chunks,
            embeddings=batch_embeddings,
            metadatas=batch_metadata
        )

        print(
            f"Processed {i + len(batch_chunks)} / {len(chunks)} chunks"
        )

    print(f"\nCompleted collection: {collection_name}")

    print(
        f"Total vectors stored: {collection.count()}"
    )


# =====================================================
# FINAL SUMMARY
# =====================================================

print("\n" + "=" * 80)
print("MULTI-COLLECTION VECTOR DATABASE CREATED SUCCESSFULLY!")
print("=" * 80)

for collection_name in collections_config.keys():

    collection = client.get_collection(
        name=collection_name
    )

    print(
        f"{collection_name}: "
        f"{collection.count()} vectors"
    )

    # python multi_collection_embedding.py