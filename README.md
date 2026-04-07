# AMEIE: Autonomous Multimodal Enterprise Intelligence Engine

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-green)
![Milvus](https://img.shields.io/badge/Milvus-2.3%2B-blueviolet)
![LangGraph](https://img.shields.io/badge/LangGraph-Enabled-orange)

**AMEIE** is an advanced, RAG-powered (Retrieval-Augmented Generation) agentic system designed for enterprise environments. It intelligently orchestrates complex multimodal queries using LangGraph, dynamically choosing between simple retrieval (ReAct) or complex multi-step reasoning (Plan-and-Execute) depending on the query's complexity. 

## ✨ Key Features
- **Intelligent Orchestration**: Uses LangGraph and Llama 3.1 8B (via Groq) to route and plan queries.
- **Hybrid Retrieval System**: Combines semantic (Dense) and lexical (Sparse) search using a scalable Milvus vector database, followed by a cross-encoder reranking strategy for high-precision context retrieval.
- **Real-Time Data Drift Monitoring**: Integrated with **Evidently AI** to automatically track data drift, hallucination metrics, and prediction stability.
- **Multimodal Document Ingestion**: Converts and chunks complex PDFs natively using PyMuPDF.
- **RESTful API**: Fast and scalable endpoints served via FastAPI and Uvicorn.

## 🏗️ Architecture Stack
1. **Agentic Layer**: LangChain Groq (`llama-3.1-8b-instant`), LangGraph
2. **Backend Engine**: FastAPI, Pydantic
3. **Retrieval**: Milvus Vector DB, Sentence-Transformers (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
4. **Monitoring / MLOps**: Evidently AI v0.4.33, Pandas
5. **Deployment**: Docker & Docker Compose

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- Docker & Docker Compose (If running via Docker)
- A [Groq API Key](https://console.groq.com/)

### Installation (Local Development)

1. **Clone the repository and enter the directory**:
   ```bash
   # cd your_folder_path
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   
   # Windows:
   .\.venv\Scripts\activate
   
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Environment Variables**:
   Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=gsk_YourActualKeyGoesHere
   ```

5. **Start the Database (Milvus)**:
   It is highly recommended to run Milvus via Docker:
   ```bash
   docker-compose up milvus -d
   ```

### Running the Application

To start the backend server with live-reloading:
```bash
uvicorn main:app --reload
```
The server will now be accessible at `http://localhost:8000`.

---

## 📖 API Usage

Once the server is running, you can access the interactive Swagger documentation at **[http://localhost:8000/docs](http://localhost:8000/docs)**.

### 1. Ask a Question `[POST /ask]`
Executes the agentic pipeline, retrieves context, and generates an answer.
```json
// POST http://localhost:8000/ask
{
    "query": "What are the capabilities of AMEIE?"
}
```

### 2. Generate Drift Report `[GET /monitoring/report]`
After routing a few queries through the `/ask` endpoint, use this endpoint to generate a visual monitoring report.
```json
// GET http://localhost:8000/monitoring/report
```
*This command will generate an `evidently_drift_report.html` file in the root directory which you can open directly in your browser.*

---

## 🐳 Running with Docker
To spin up both the FastAPI application and the Milvus Vector Database automatically without managing a local Python environment, ensure your `.env` file is set up and run:

```bash
docker-compose up --build
```
"# Ameie" 
