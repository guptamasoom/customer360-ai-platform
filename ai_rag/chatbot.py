import chromadb
import ollama

from sentence_transformers import SentenceTransformer


# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

print("\nLoading embedding model...\n")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

print("Embedding model loaded!")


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

    if any(word in query for word in [
        "customer",
        "churn",
        "vip",
        "fraud",
        "engagement"
    ]):

        return "customer360_collection"


    elif any(word in query for word in [
        "campaign",
        "marketing",
        "conversion",
        "click",
        "revenue"
    ]):

        return "campaign_collection"


    elif any(word in query for word in [
        "support",
        "issue",
        "complaint",
        "problem"
    ]):

        return "support_collection"


    elif any(word in query for word in [
        "usage",
        "return",
        "feedback"
    ]):

        return "usage_collection"


    elif any(word in query for word in [
        "sales",
        "trend",
        "purchase"
    ]):

        return "sales_collection"


    else:

        return "customer360_collection"


# =====================================================
# USER QUESTION
# =====================================================

query = input("\nAsk your business question: ")


# =====================================================
# ROUTE QUERY
# =====================================================

collection_name = get_collection_name(query)

print(f"\nUsing collection: {collection_name}")


# =====================================================
# LOAD COLLECTION
# =====================================================

collection = client.get_collection(
    name=collection_name
)


# =====================================================
# GENERATE QUERY EMBEDDING
# =====================================================

query_embedding = embedding_model.encode(
    query
).tolist()


# =====================================================
# RETRIEVE CONTEXT
# =====================================================

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)


retrieved_docs = results["documents"][0]


# =====================================================
# BUILD CONTEXT
# =====================================================

context = "\n".join(retrieved_docs)


# =====================================================
# PROMPT TEMPLATE
# =====================================================

prompt = f"""

You are an enterprise Customer360 AI assistant.

Answer the business question using ONLY the provided context.

Context:
{context}

Business Question:
{query}

Provide a clear business answer with insights.

"""


# =====================================================
# GENERATE AI RESPONSE
# =====================================================

print("\nGenerating AI response...\n")

response = ollama.chat(

    model="mistral",

    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)


# =====================================================
# DISPLAY RESPONSE
# =====================================================

print("\n" + "=" * 100)
print("AI BUSINESS RESPONSE")
print("=" * 100)

print("\n")
print(response["message"]["content"])

print("\n" + "=" * 100)