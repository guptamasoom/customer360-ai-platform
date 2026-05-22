import chromadb

from sentence_transformers import SentenceTransformer


# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

print("\nLoading embedding model...\n")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")


# =====================================================
# CONNECT TO CHROMADB
# =====================================================

print("\nConnecting to ChromaDB...\n")

client = chromadb.PersistentClient(
    path="./vectordb"
)

print("Connected to vector database!")


# =====================================================
# QUERY ROUTING FUNCTION
# =====================================================

def get_collection_name(query):

    query = query.lower()

    # -------------------------------------------------
    # CUSTOMER / CHURN / FRAUD
    # -------------------------------------------------

    if any(word in query for word in [

        "customer",
        "churn",
        "vip",
        "fraud",
        "engagement",
        "high value",
        "loyal"

    ]):

        return "customer360_collection"


    # -------------------------------------------------
    # CAMPAIGN / MARKETING
    # -------------------------------------------------

    elif any(word in query for word in [

        "campaign",
        "marketing",
        "conversion",
        "click",
        "revenue",
        "ads"

    ]):

        return "campaign_collection"


    # -------------------------------------------------
    # SUPPORT / ISSUES
    # -------------------------------------------------

    elif any(word in query for word in [

        "support",
        "issue",
        "complaint",
        "problem",
        "ticket",
        "customer issue"

    ]):

        return "support_collection"


    # -------------------------------------------------
    # USAGE / RETURNS / FEEDBACK
    # -------------------------------------------------

    elif any(word in query for word in [

        "usage",
        "return",
        "feedback",
        "returned",
        "product usage"

    ]):

        return "usage_collection"


    # -------------------------------------------------
    # SALES / PURCHASE / TRENDS
    # -------------------------------------------------

    elif any(word in query for word in [

        "sales",
        "purchase",
        "trend",
        "historical",
        "monthly sales"

    ]):

        return "sales_collection"


    # -------------------------------------------------
    # DEFAULT FALLBACK
    # -------------------------------------------------

    else:

        return "customer360_collection"


# =====================================================
# USER QUERY
# =====================================================

query = input("\nEnter your business question: ")


# =====================================================
# GET TARGET COLLECTION
# =====================================================

collection_name = get_collection_name(query)

print(f"\nUsing collection: {collection_name}")


# =====================================================
# LOAD TARGET COLLECTION
# =====================================================

collection = client.get_collection(
    name=collection_name
)

print(f"\nLoaded collection: {collection_name}")


# =====================================================
# GENERATE QUERY EMBEDDING
# =====================================================

print("\nGenerating query embedding...\n")

query_embedding = embedding_model.encode(
    query
).tolist()


# =====================================================
# SEARCH VECTOR DATABASE
# =====================================================

print("\nSearching vector database...\n")

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)


# =====================================================
# DISPLAY RESULTS
# =====================================================

print("\nTop Matching Results:\n")

documents = results["documents"][0]

if len(documents) == 0:

    print("No matching results found.")

else:

    for idx, doc in enumerate(documents):

        print(f"\nResult {idx + 1}:\n")

        print(doc)

        print("\n" + "=" * 100)

    # python smart_semantic_search.py