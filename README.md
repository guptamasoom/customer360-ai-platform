# 🚀 Customer360 AI Platform

Enterprise AI-powered Customer360 Analytics Platform built using AWS, PySpark, RAG Architecture, ChromaDB, Ollama, and Streamlit.

---

# 📌 Project Overview

This project is an end-to-end AI-powered Customer360 platform designed to process, analyze, and retrieve business intelligence insights from enterprise customer datasets using modern Data Engineering and Generative AI techniques.

The platform combines:

- AWS Lakehouse Architecture
- Medallion Data Model (Bronze → Silver → Gold)
- AI-powered semantic retrieval
- Vector databases
- Local LLM inference
- Streamlit interactive UI

---

# 🏗️ Full Architecture

## End-to-End Workflow

```text
Operational Data Sources
        ↓
AWS S3 Bronze Layer
        ↓
AWS Glue ETL Pipelines
        ↓
Silver Layer (Cleaned Data)
        ↓
Gold Layer (Business Analytics)
        ↓
RAG Dataset Creation
        ↓
Text Chunking
        ↓
Embeddings Generation
        ↓
ChromaDB Vector Store
        ↓
Semantic Retrieval
        ↓
Ollama LLM
        ↓
Streamlit AI Assistant
```

---

# ⚡ Tech Stack

| Category | Technologies |
|---|---|
| Cloud | AWS S3, AWS Glue |
| Data Processing | PySpark, Python |
| Storage | Amazon S3 |
| Metadata | AWS Glue Catalog |
| AI Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| LLM | Ollama (Mistral / Llama3) |
| Frontend | Streamlit |
| Data Modeling | Medallion Architecture |
| AI Architecture | RAG (Retrieval-Augmented Generation) |

---

# 🧱 Medallion Architecture

## 🥉 Bronze Layer

Raw enterprise datasets ingested into AWS S3.

### Data Sources:
- Customers
- Orders
- Transactions
- Usage History
- Campaign Data
- Customer Support
- Login History
- Product Catalog

---

## 🥈 Silver Layer

Cleaned and validated datasets with:
- Data quality checks
- Schema validation
- Null handling
- Deduplication
- Standardization

---

## 🥇 Gold Layer

Business-ready analytical datasets:
- Customer360 Analytics
- Churn Analysis
- Fraud Detection
- Campaign Performance
- Product Usage Analytics
- Revenue Trends

---

# 🤖 AI / GenAI Architecture

The AI layer uses Retrieval-Augmented Generation (RAG) architecture.

## AI Workflow

```text
Business Question
        ↓
Query Router
        ↓
Collection Selection
        ↓
Semantic Retrieval
        ↓
Relevant Context Retrieval
        ↓
Prompt Engineering
        ↓
Ollama LLM
        ↓
AI Generated Business Insights
```

---

# 🧠 Vector Database Design

Implemented multi-collection semantic retrieval architecture using ChromaDB.

## Collections:
- customer360_collection
- campaign_collection
- support_collection
- usage_collection
- sales_collection

This improves:
- Retrieval precision
- Query routing
- Semantic relevance
- AI response quality

---

# 📊 Key Features

✅ Enterprise Lakehouse Architecture  
✅ AWS Glue ETL Pipelines  
✅ Data Quality Validation  
✅ Customer360 Gold Layer  
✅ Churn Analysis  
✅ Fraud Detection  
✅ Campaign Analytics  
✅ Semantic Search  
✅ Multi-Collection Vector Retrieval  
✅ Local LLM Integration  
✅ AI-Powered Business Insights  
✅ Streamlit Interactive UI  

---

# 💬 Example AI Questions

```text
Which customers are at churn risk?

Which campaigns generated highest revenue?

What products have high return rates?

Which customers show fraud behavior?
```

---

# 🖥️ Streamlit AI Assistant

The platform includes an interactive AI-powered analytics assistant built with Streamlit.

Features:
- Natural language business queries
- AI-generated recommendations
- Semantic retrieval
- Interactive analytics

---

# 📸 Screenshots

## Streamlit AI Assistant

(Add screenshot here)

---

## AWS S3 Lakehouse

(Add screenshot here)

---

## AWS Glue Catalog

(Add screenshot here)

---

## Semantic Retrieval Results

(Add screenshot here)

---

# ⚙️ Setup Instructions

## 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/customer360-ai-platform.git
```

---

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 3. Install Ollama

Download:
https://ollama.com

---

## 4. Pull LLM Model

```bash
ollama pull mistral
```

---

## 5. Run Streamlit App

```bash
streamlit run app.py
```

---

# 📁 Project Structure

```text
customer360-ai-platform/
│
├── ai_rag/
│   ├── app.py
│   ├── chatbot.py
│   ├── smart_semantic_search.py
│   ├── multi_collection_embedding.py
│   ├── vectordb/
│   └── requirements.txt
│
├── notebooks/
│
├── screenshots/
│
├── architecture/
│
├── README.md
│
└── .gitignore
```

---

# 🔐 Security & Governance

- AWS IAM Policies
- S3-based storage security
- Glue Catalog metadata governance
- Data quality validations
- Local LLM inference (privacy-friendly)

---

# 🚀 Future Improvements

- Real-time streaming ingestion
- Kafka / Kinesis integration
- LangChain / LangGraph integration
- FastAPI backend
- Docker deployment
- CI/CD pipelines
- Cloud LLM integration
- Vector reranking
- Hybrid search

---

# 👨‍💻 Author

Masoom Gupta

---

# ⭐ If you liked this project

Please star the repository ⭐
