import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import config
import os
from openai import OpenAI
from generation import client # Use client from generation module
data_dir = os.path.join(os.getcwd(), "data")
def evaluate_system(retriever, generate_rag_fn, generate_base_fn):
    """
    Orchestrates the full evaluation: Recall, LLM Judge, and Error Analysis.
    
    ASSIGNMENT REQUIREMENT 4.5:
    - 1. Retrieval Quality (Recall@k)
    - 2. Answer Quality (Compare w/ Baseline)
    - 3. Error Analysis (Failures & Hallucinations)
    
    COURSE NOTES LINK:
    - Slide 34 (Evaluation): "Evaluation frameworks... often use LLMs as a judge."
    - We implement a custom "LLM as a Judge" prompt here.
    """
    print("\n--- 4.5 System Evaluation ---")

    # 1. METRICS DATASET (Ground Truth)
    eval_set = [
        {"query": "How many credits is the Master Thesis?", "keywords": ["30", "credits"]},
        {"query": "Who teaches the Data Mining course?", "keywords": ["Goethals", "Calders"]},
        {"query": "What are the prerequisites for Internet of Things?", "keywords": ["Python", "networks"]},
        {"query": "Is the 'Company Internship' exam contract possible?", "keywords": ["not possible", "Exam contract"]},
        {"query": "Who is the lecturer for Information Retrieval?", "keywords": ["Calders"]}
    ]

    recall_scores = {1: [], 3: [], 5: []}
    results_log = []

    for item in eval_set:
        q = item['query']
        
        # Run System
        rag_out = generate_rag_fn(q)
        base_ans = generate_base_fn(q)
        
        # --- A. Retrieval Quality (Recall) ---
        retrieved_txts = rag_out['context']['text'].tolist()
        for k in [1, 3, 5]:
            # Check if keyword exists in top-k chunks
            found = any(kw.lower() in " ".join(retrieved_txts[:k]).lower() for kw in item['keywords'])
            recall_scores[k].append(1 if found else 0)

        # --- B. Answer Quality (LLM Judge) ---
        judge_prompt = f"""
        Compare these two answers to the question: "{q}"
        Ground Truth Keywords: {item['keywords']}
        
        RAG Answer: "{rag_out['answer']}"
        Baseline Answer: "{base_ans}"
        
        1. Does RAG Answer contain the keywords? (Yes/No)
        2. Does Baseline Answer contain the keywords? (Yes/No)
        3. Which is better? (RAG/Baseline/Tie)
        4. Did Baseline hallucinate? (Yes/No)
        
        Return JSON: {{"rag_faithful": "...", "baseline_hallucinated": "...", "winner": "..."}}
        """
        
        try:
            resp = client.chat.completions.create(
                model=config.GENERATION_MODEL,
                messages=[{"role": "user", "content": judge_prompt}],
                response_format={"type": "json_object"}
            )
            metrics = json.loads(resp.choices[0].message.content)
        except:
            metrics = {"winner": "Error"}

        results_log.append({
            "Query": q,
            "RAG_Answer": rag_out['answer'],
            "Baseline_Answer": base_ans,
            "Winner": metrics.get("winner", "N/A"),
            "Baseline_Hallucinated": metrics.get("baseline_hallucinated", "N/A")
        })

    # --- SAVE METRICS ---
    # 1. Recall Plot
    avg_recall = {k: np.mean(v) for k, v in recall_scores.items()}
    plt.figure(figsize=(6,4))
    plt.bar([f"@{k}" for k in avg_recall.keys()], avg_recall.values(), color='skyblue')
    plt.title("Recall@k")
    plt.savefig(os.path.join(config.RESULTS_DIR, "recall_plot.png"))
    
    # 2. Main Report
    df_res = pd.DataFrame(results_log)
    df_res.to_csv(os.path.join(config.RESULTS_DIR, "evaluation_report.csv"), index=False)
    
    return df_res

def run_error_analysis(generate_rag_fn, generate_base_fn):
    """
    Generates specific cases for Requirement 4.5.3 (Error Analysis).
    """
    print("\n--- Generating Error Analysis Cases ---")
    
    # 1. Retrieval Failures (Ambiguous/Specific queries)
    failures = [
        {"q": "What is the exact ISBN of the 'Deep Learning' textbook?", "type": "Missing Detail"},
        {"q": "What is the email address of the lecturer?", "type": "Ambiguity"}
    ]
    
    # 2. Hallucinations (Fake courses)
    hallucinations = [
        {"q": "Who teaches 'Deep Learning for Underwater Robotics'?", "type": "Hallucination Check"}
    ]
    
    error_logs = []
    
    # Process Failures
    for item in failures:
        out = generate_rag_fn(item['q'])
        error_logs.append({
            "Query": item['q'],
            "Type": item['type'],
            "RAG_Output": out['answer'],
            "Note": "Retrieval Failed / Context Missing"
        })
        
    # Process Hallucinations
    for item in hallucinations:
        rag_out = generate_rag_fn(item['q'])
        base_out = generate_base_fn(item['q'])
        error_logs.append({
            "Query": item['q'],
            "Type": item['type'],
            "RAG_Output": rag_out['answer'],
            "Baseline_Output": base_out,
            "Note": "Baseline Hallucinated vs RAG Refusal"
        })
        
    df_err = pd.DataFrame(error_logs)
    df_err.to_csv(os.path.join(config.RESULTS_DIR, "error_analysis.csv"), index=False)
    print(" Error Analysis Saved.")
if __name__ == "__main__":
    import data_processing
    import retrieval
    from generation import generate_rag_answer, generate_baseline_answer

    # 1. Load / Chunk Data
    df_chunks = data_processing.load_and_chunk_robust([
        os.path.join(data_dir, "course-pages.json"),
        os.path.join(data_dir, "website-scraped.json")
    ])

    # 2. Build Retriever
    rag_retriever = retrieval.RAGRetriever()
    rag_retriever.build_index(df_chunks)

    # 3. Define wrapper functions
    def rag_fn(q):
        return generate_rag_answer(q, rag_retriever.retrieve(q, k=5))
    
    def base_fn(q):
        return generate_baseline_answer(q)

    # 4. Evaluate
    df_results = evaluate_system(rag_retriever, rag_fn, base_fn)

    # 5. Error Analysis
    run_error_analysis(rag_fn, base_fn)

    print("Evaluation Complete. Check results in:", "results directory")
