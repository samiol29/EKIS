# 🧠 EKIS: Enterprise Knowledge Intelligence System
### *A Dual-Architecture Capstone solving the "Black Box" problem in Enterprise Search.*

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)
![FAISS](https://img.shields.io/badge/Vector_DB-FAISS-green)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi)

---

## 📖 Executive Summary
**EKIS (Enterprise Knowledge Intelligence System)** is a capstone project about searching a small set of documents and answering questions from them.

Rather than a monolithic "black box," EKIS implements **two distinct, standalone architectures** to demonstrate the separation of concerns in modern AI engineering:
1.  **System A (Local):** A deterministic, privacy-first vector search engine (The "Engine").
2.  **System B (Cloud):** A cognitive, multi-agent reasoning framework (The "Brain").

---

## 🏗️ The Dual-Architecture Approach

### **System A: Local retriever (no LLM)**
*Runs on your own machine.*

* **Tech stack:** Python, FAISS (CPU), SentenceTransformers (`all-mpnet-base-v2`), a cross-encoder re-ranker, FastAPI.
* **What it does:** Extracts text from PDFs with `pypdf` and serves search at `/v1/search`. Each document is embedded as a single vector, and the model reads only its first 384 tokens.
* The retrieval models run locally after being downloaded on first use.

### **System B: Multi-agent pipeline (Google ADK)**
*A Kaggle notebook.*

> **Note:** `notebooks/ekis-google-capstone.ipynb` is the original 2025 capstone version and is kept unchanged. Its embedding model, `text-embedding-004`, [was shut down on January 14, 2026](https://ai.google.dev/gemini-api/docs/deprecations), so the notebook no longer runs as written.

* **Tech stack:** Google Agent Development Kit (ADK), Gemini 2.5 Flash-Lite.
* **What it does:** A sequential pipeline of agents (`Guardrail` -> `Retriever` -> `Writer`). Each query starts a new session.
* The local API, separately, saves session messages to a JSON file.

---

## 🚀 How the notebook works

### **1. Retrieval**
The notebook rewrites the query with an LLM, runs vector search, and adds chunks that match query words. This is not BM25 or HyDE.

### **2. Sequential pipeline**
1.  **🛡️ Guardrail Agent:** instructed to block unsafe or irrelevant queries.
2.  **🔍 Retriever Agent:** instructed to pass retrieved text through unchanged.
3.  **🧠 Writer Agent:** writes the final answer from that text.

These are prompt instructions; code does not enforce them.

### **3. Answer format**
The Writer Agent is prompted to show an analysis and cite file names. Citations are not checked.

---

## 📊 Evaluation

### **Embedding plot**
A PCA plot of the notebook's 39 chunk embeddings, coloured by source file.

![PCA](pca.png)

### **Checks**
A custom check in the notebook ran three cases: two passed, and one passed weakly because the expected keyword was missing.

---

## 💻 Quick Start: local API

From the repository root, with Python 3.12:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install fastapi python-multipart numpy faiss-cpu sentence-transformers pypdf pdfplumber python-docx cachetools
uvicorn api.retriever_api:app --port 8000
# API docs at http://localhost:8000/docs
```

**Known limitations**
- `requirements.txt` is incomplete, hence the second `pip install`.
- With the committed index, search returns results with empty text: the index does not match the stored documents.
