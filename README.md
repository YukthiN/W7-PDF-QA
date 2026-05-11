# W7-Book_QA

“I built a RAG pipeline that retrieves the most relevant book passages using embeddings and FAISS, and uses a quantized Mistral-7B model with a 32K context window to generate accurate, context-grounded answers without truncation.”


# 📚 Book Character Q&A + Summarization
### Week 7 Project — RAG Pipeline on T4 GPU

A Retrieval-Augmented Generation (RAG) system that lets you upload any book as a PDF and ask questions about characters, plot, themes, and get summaries — powered by Mistral-7B running on a free Google Colab T4 GPU.

---

## 🎯 What It Does

- Upload any book PDF (tested on Animal Farm + 1984 by George Orwell)
- Ask natural language questions: *"Who is Napoleon and what does he do?"*
- Get detailed, context-aware answers from the actual book text
- Generate character summaries and chapter overviews
- Interactive Q&A loop — ask unlimited questions in one session

---

## 🏗 Pipeline Architecture

```
PDF
 │
 ▼
Text Extraction (PyMuPDF)
 │   • Cleans headers, footers, TOC junk
 │   • Keeps only meaningful lines (≥ 40 chars)
 ▼
Chunking (LangChain RecursiveCharacterTextSplitter)
 │   • chunk_size    = 400 chars (~100 tokens each)
 │   • chunk_overlap = 50 chars
 │   • Separators: paragraph → sentence → word
 ▼
Embedding (sentence-transformers/all-MiniLM-L6-v2)
 │   • 6 transformer layers
 │   • 384-dimensional embeddings
 │   • Batch size 64 on T4 GPU
 │   • ~90 MB VRAM
 ▼
Vector Store (FAISS IndexFlatIP)
 │   • Cosine similarity search (inner product on normalized vectors)
 │   • Runs on CPU RAM — no GPU needed
 │   • Saved to disk (book_index.faiss + book_chunks.npy)
 ▼
Retrieval
 │   • top_k = 3 chunks per query
 │   • Score threshold ≥ 0.25
 │   • ~300 tokens of context per query
 ▼
Generation (Mistral-7B-Instruct-v0.2, 4-bit quantized)
 │   • 7 billion parameters
 │   • 4-bit NF4 quantization via bitsandbytes → ~4.5 GB VRAM
 │   • 32,768 token context window — no truncation
 │   • Mistral [INST] prompt format
 ▼
Answer / Summary
```

---

## 🧰 Tech Stack

| Component | Tool | Why |
|---|---|---|
| PDF parsing | PyMuPDF (fitz) | Fast, handles complex PDFs |
| Text chunking | LangChain `RecursiveCharacterTextSplitter` | Respects paragraph/sentence boundaries |
| Embedding model | `all-MiniLM-L6-v2` | 384-dim, 6 layers, ~90 MB, very fast |
| Vector database | FAISS `IndexFlatIP` | Exact cosine search, no approximation needed at this scale |
| LLM | `Mistral-7B-Instruct-v0.2` | 32k context, strong instruction following, fits T4 in 4-bit |
| Quantization | bitsandbytes NF4 4-bit | Reduces 7B model from ~14 GB to ~4.5 GB VRAM |
| Runtime | Google Colab T4 GPU (16 GB VRAM) | Free, accessible |

---

## 📊 Key Numbers

| Parameter | Value |
|---|---|
| Chunk size | 400 characters |
| Chunk overlap | 50 characters |
| Embedding dimensions | 384 |
| Embedding batch size | 64 |
| FAISS index type | IndexFlatIP (exact) |
| Chunks retrieved per query | 3 (top-k) |
| Similarity threshold | 0.25 cosine |
| LLM parameters | 7 billion |
| LLM layers | 32 (decoder-only transformer) |
| LLM attention heads | 32 |
| LLM context window | 32,768 tokens |
| VRAM — Mistral 4-bit | ~4.5 GB |
| VRAM — MiniLM embedder | ~90 MB |
| VRAM — Total on T4 | ~5.6 GB / 16 GB |
| Max new tokens (Q&A) | 350 |
| Max new tokens (Summary) | 450 |

---

## 🚀 How to Run

### Requirements
- Google Colab with T4 GPU runtime  
  `Runtime → Change runtime type → T4 GPU`

### Steps

1. Open `book_qa_summarization.ipynb` in Google Colab
2. Run **Cell 1** — installs all dependencies (~2 min)
3. Run **Cell 2** — imports and confirms T4 GPU
4. Run **Cell 3** — upload your PDF when prompted
5. Run **Cell 4** — chunks the text
6. Run **Cell 5** — embeds all chunks (~10–15 sec on T4)
7. Run **Cell 6** — builds and saves FAISS index
8. Run **Cell 7** — loads Mistral-7B in 4-bit (~3–4 min first time)
9. Run **Cell 8** — defines all RAG functions
10. Run **Cell 9** — runs preset Q&A questions
11. Run **Cell 10** — runs summarization
12. Run **Cell 11** — interactive Q&A loop (ask anything!)
13. Run **Cell 12** — VRAM usage report

### On Session Restart
Run Cells 1–3 and 7–8, then uncomment and run **Cell 13** to reload the saved FAISS index without re-embedding.

---

## 💬 Example Queries

```
Q: Who is Napoleon and what does he do on Animal Farm?
Q: What are the Seven Commandments and how do they change over time?
Q: What role does Snowball play and why is he driven out?
Q: Who is Winston Smith and what is his job in 1984?
Q: What themes are common to both Animal Farm and 1984?

summarize: Napoleon's rise to power
summarize: the ending of Animal Farm
```

---


## 📁 Files

```
├── book_qa_summarization.ipynb   # Main notebook
├── README.md                     # This file
├── book_index.faiss              # Saved FAISS index (generated at runtime)
└── book_chunks.npy               # Saved text chunks (generated at runtime)
```

---

## 📚 Curriculum Context

This project is part of a self-directed ML learning roadmap:

| Phase | Weeks | Topics |
|---|---|---|
| Phase 1 | 1–2 | Python, NumPy, Pandas, ML basics |
| Phase 2 | 3–4 | Scikit-learn, classical ML algorithms |
| Phase 3 | 5–6 | PyTorch, CNNs, Transfer Learning |
| **Phase 4** | **7–8** | **Transformers, RAG, LLM Apps ← you are here** |

---

## 🔗 References

- [Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [FAISS](https://github.com/facebookresearch/faiss)
- [LangChain Text Splitters](https://python.langchain.com/docs/modules/data_connection/document_transformers/)
- [bitsandbytes 4-bit quantization](https://huggingface.co/docs/transformers/quantization)
