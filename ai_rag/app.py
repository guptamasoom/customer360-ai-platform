import streamlit as st
import chromadb
import ollama

from sentence_transformers import SentenceTransformer


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Customer360 AI Assistant",
    layout="wide"
)


# =====================================================
# TITLE
# =====================================================

st.title("🚀 Customer360 AI Assistant")

st.write(
    "Enterprise AI Assistant powered by RAG + ChromaDB + Ollama"
)


# =====================================================
# LOAD EMBEDDING MODEL
# =====================================================

@st.cache_resource

def load_embedding_model():

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    return model


embedding_model = load_embedding_model()


# =====================================================
# CONNECT TO CHROMADB
# =====================================================

@st.cache_resource

def load_chromadb():

    client = chromadb.PersistentClient(
        path="./vectordb"
    )

    return client


client = load_chromadb()


# =====================================================
# QUERY ROUTING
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
# USER INPUT
# =====================================================

query = st.text_input(
    "Ask your business question:"
)


# =====================================================
# PROCESS QUERY
# =====================================================

if query:

    with st.spinner("Generating AI response..."):

        # -------------------------------------------------
        # ROUTE QUERY
        # -------------------------------------------------

        collection_name = get_collection_name(query)

        st.write(
            f"Using collection: {collection_name}"
        )

        # -------------------------------------------------
        # LOAD COLLECTION
        # -------------------------------------------------

        collection = client.get_collection(
            name=collection_name
        )

        # -------------------------------------------------
        # GENERATE QUERY EMBEDDING
        # -------------------------------------------------

        query_embedding = embedding_model.encode(
            query
        ).tolist()

        # -------------------------------------------------
        # RETRIEVE CONTEXT
        # -------------------------------------------------

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=5
        )

        retrieved_docs = results["documents"][0]

        context = "\n".join(retrieved_docs)

        # -------------------------------------------------
        # PROMPT TEMPLATE
        # -------------------------------------------------

        prompt = f"""

You are an enterprise Customer360 AI assistant.

Answer the business question using ONLY the provided context.

Context:
{context}

Business Question:
{query}

Provide:
- Business insights
- Risks
- Recommendations
- Patterns

"""

        # -------------------------------------------------
        # OLLAMA RESPONSE
        # -------------------------------------------------

        response = ollama.chat(

            model="mistral",

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        ai_response = response["message"]["content"]

        # -------------------------------------------------
        # DISPLAY RESPONSE
        # -------------------------------------------------

        st.subheader("🤖 AI Business Response")

        st.write(ai_response)

        # -------------------------------------------------
        # SHOW RETRIEVED CONTEXT
        # -------------------------------------------------

        with st.expander("View Retrieved Context"):

            for idx, doc in enumerate(retrieved_docs):

                st.write(f"### Result {idx + 1}")

                st.write(doc)


# streamlit run app.py