#  Information Retrieval Assignment 3: Retrieval Augmented Generation (RAG)

**Group D** **Course:** Information Retrieval (Prof. Toon Calders)  
**Institution:** University of Antwerp  

---

##  Project Overview
This project implements a **Retrieval Augmented Generation (RAG)** system designed to answer student queries about the University of Antwerp's Computer Science Master's program. By combining dense vector retrieval with the generative capabilities of **GPT-4o**, the system provides accurate, citation-backed answers, significantly reducing the hallucinations common in standard LLMs.

###  Key Features
* **Robust Chunking:** Implements "Rich Headers" to preserve course context (Title, Credits, Lecturers) within every text chunk.
* **Dense Retrieval:** Uses `all-MiniLM-L6-v2` embeddings and **FAISS** (Exact Search) for high-precision document retrieval.
* **Grounded Generation:** Enforces strict prompts ("Do not invent facts") to ensure answers are based solely on retrieved university documents.
* **Automated Evaluation:** Features an "LLM-as-a-Judge" pipeline to quantitatively compare RAG performance against a Zero-Shot Baseline.

---

##  Project Structure

The repository is organized as follows:

```text
ir-assignment3/
│
├── data/                       # Input Corpus
│   ├── course-pages.json       # Course descriptions (PDFs converted to JSON)
│   └── website-scraped.json    # Supplementary website data
│
├── src/                        # Source Code
│   ├── config.py               # Global settings (Chunk size, Top-K, Paths)
│   ├── data_processing.py      # Data loading & Context-rich chunking logic
│   ├── retrieval.py            # FAISS Indexing & Semantic Search
│   ├── generation.py           # GPT-4o Interaction & Prompt Engineering
│   ├── evaluation.py           # Recall metrics & LLM Judge logic
│   └── main.py                 # Entry point script
│
├── results/                    # Output Artifacts
│   ├── evaluation_report.csv   # Recall scores & Judge comparisons
│   ├── error_analysis.csv      # Analysis of failures & hallucinations
│   ├── recall_plot.png         # Visualization of retrieval performance
│   └── rag_vs_baseline_pie.png # Visualization of answer quality
│
├── RAG.ipynb                   # Exploratory Notebook (Development & Analysis)
└── report.pdf                  # Final Project Report

## Instructions to run:
first install requirements and dependencies by running: pip install -r requirements.txt
Then, run the main file: python src/main.py.
