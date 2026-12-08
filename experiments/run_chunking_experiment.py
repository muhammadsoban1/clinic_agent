"""
MediCare Chunking Benchmark Experiment Runner.
Conforms strictly to Section C (Q6) of Assignment 2.

Compares:
- Config A: Chunk Size = 200 chars, Overlap = 50 chars
- Config B: Chunk Size = 500 chars, Overlap = 50 chars

Evaluated on 10 standardized clinical operational questions with ground-truth facts.
"""

import os
import sys
import json

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.rag_engine import ClinicRAGPipeline


CLINIC_BENCHMARK_QUESTIONS = [
    {
        "id": "CQ-01",
        "question": "What are the fasting hours required for fasting blood sugar and lipid profile tests?",
        "ground_truth_doc": "CLINIC-PREP-2026.md",
        "key_phrase": "ten (10) to twelve (12) hours"
    },
    {
        "id": "CQ-02",
        "question": "How much water must a patient drink prior to a pelvic ultrasound and what are the bladder instructions?",
        "ground_truth_doc": "CLINIC-PREP-2026.md",
        "key_phrase": "1 liter"
    },
    {
        "id": "CQ-03",
        "question": "What are the absolute contraindications for entering the MRI scan room?",
        "ground_truth_doc": "CLINIC-PREP-2026.md",
        "key_phrase": "pacemakers"
    },
    {
        "id": "CQ-04",
        "question": "What are the morning and evening outpatient OPD session operating hours?",
        "ground_truth_doc": "CLINIC-HOURS-2026.md",
        "key_phrase": "08:30 am to 01:30 pm"
    },
    {
        "id": "CQ-05",
        "question": "What is the fixed patient co-pay for doctor OPD consultations under the Sehat Sahulat Card?",
        "ground_truth_doc": "CLINIC-BILLING-2026.md",
        "key_phrase": "500"
    },
    {
        "id": "CQ-06",
        "question": "How many hours of advance notice are required to cancel an appointment with zero penalty?",
        "ground_truth_doc": "CLINIC-CANCEL-2026.md",
        "key_phrase": "twenty-four (24) hours"
    },
    {
        "id": "CQ-07",
        "question": "Can controlled opioid substances be prescribed during virtual telemedicine consultations?",
        "ground_truth_doc": "CLINIC-TELEMED-2026.md",
        "key_phrase": "prohibited"
    },
    {
        "id": "CQ-08",
        "question": "Are AI assistants and administrative staff permitted to give medical diagnoses to patients?",
        "ground_truth_doc": "CLINIC-SAFETY-2026.md",
        "key_phrase": "strictly prohibited"
    },
    {
        "id": "CQ-09",
        "question": "What are the cardiac red flag symptoms that require immediate emergency triage?",
        "ground_truth_doc": "CLINIC-SAFETY-2026.md",
        "key_phrase": "crushing chest pain"
    },
    {
        "id": "CQ-10",
        "question": "What is the discount policy for a follow-up consultation within 7 days?",
        "ground_truth_doc": "CLINIC-BILLING-2026.md",
        "key_phrase": "50%"
    }
]


def run_experiment():
    print("=" * 80)
    print("MEDICARE CLINIC RAG CHUNKING EXPERIMENT (Assignment 2 - Section C, Q6)")
    print("=" * 80)

    print("[1/3] Indexing Knowledge Base with Config A (Size 200, Overlap 50)...")
    pipe_200 = ClinicRAGPipeline(docs_dir="knowledge_base", chunk_size=200, chunk_overlap=50)
    print(f"      -> Total chunks: {len(pipe_200.chunks)}")

    print("[2/3] Indexing Knowledge Base with Config B (Size 500, Overlap 50)...")
    pipe_500 = ClinicRAGPipeline(docs_dir="knowledge_base", chunk_size=500, chunk_overlap=50)
    print(f"      -> Total chunks: {len(pipe_500.chunks)}")

    print("\n[3/3] Evaluating 10 Standardized Clinical Benchmark Questions...\n")

    results_table = []
    hits_200 = 0
    hits_500 = 0
    scores_200 = []
    scores_500 = []

    for q in CLINIC_BENCHMARK_QUESTIONS:
        qid = q["id"]
        query = q["question"]
        gt_doc = q["ground_truth_doc"]
        key_phrase = q["key_phrase"].lower()

        # Config A
        res_200 = pipe_200.retrieve(query, top_k=1)
        top_200 = res_200[0] if res_200 else None
        doc_200 = top_200["doc_id"] if top_200 else "NONE"
        score_200 = top_200["score"] if top_200 else 0.0
        hit_200 = (doc_200 == gt_doc)
        phrase_found_200 = key_phrase in top_200["content"].lower() if top_200 else False
        if hit_200 and phrase_found_200:
            hits_200 += 1
        scores_200.append(score_200)

        # Config B
        res_500 = pipe_500.retrieve(query, top_k=1)
        top_500 = res_500[0] if res_500 else None
        doc_500 = top_500["doc_id"] if top_500 else "NONE"
        score_500 = top_500["score"] if top_500 else 0.0
        hit_500 = (doc_500 == gt_doc)
        phrase_found_500 = key_phrase in top_500["content"].lower() if top_500 else False
        if hit_500 and phrase_found_500:
            hits_500 += 1
        scores_500.append(score_500)

        results_table.append({
            "id": qid,
            "question": query,
            "ground_truth": gt_doc,
            "config_200": {
                "top_doc": doc_200,
                "score": round(score_200, 3),
                "hit": hit_200,
                "captured_full_fact": phrase_found_200
            },
            "config_500": {
                "top_doc": doc_500,
                "score": round(score_500, 3),
                "hit": hit_500,
                "captured_full_fact": phrase_found_500
            }
        })

    print(f"{'QID':<6} | {'Target Policy':<22} | {'Cfg 200 Score':<14} | {'200 Fact?':<10} | {'Cfg 500 Score':<14} | {'500 Fact?'}")
    print("-" * 88)
    for r in results_table:
        print(f"{r['id']:<6} | {r['ground_truth']:<22} | {r['config_200']['score']:<14} | {str(r['config_200']['captured_full_fact']):<10} | {r['config_500']['score']:<14} | {str(r['config_500']['captured_full_fact'])}")

    avg_score_200 = sum(scores_200) / len(scores_200)
    avg_score_500 = sum(scores_500) / len(scores_500)
    hit_rate_200 = (hits_200 / len(CLINIC_BENCHMARK_QUESTIONS)) * 100.0
    hit_rate_500 = (hits_500 / len(CLINIC_BENCHMARK_QUESTIONS)) * 100.0

    print("=" * 88)
    print("CLINIC CHUNKING METRICS SUMMARY:")
    print(f"Total Benchmark Questions        : {len(CLINIC_BENCHMARK_QUESTIONS)}")
    print(f"Total Chunks Ingested (Size 200) : {len(pipe_200.chunks)}")
    print(f"Total Chunks Ingested (Size 500) : {len(pipe_500.chunks)}")
    print(f"Top-1 Full Fact Hit Rate (200)   : {hit_rate_200:.1f}% ({hits_200}/10)")
    print(f"Top-1 Full Fact Hit Rate (500)   : {hit_rate_500:.1f}% ({hits_500}/10)")
    print(f"Mean Cosine Similarity (200)     : {avg_score_200:.4f}")
    print(f"Mean Cosine Similarity (500)     : {avg_score_500:.4f}")
    print("=" * 88)

    os.makedirs("experiments/results", exist_ok=True)
    with open("experiments/results/chunking_experiment_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "config_200": {"hit_rate_pct": hit_rate_200, "mean_similarity": round(avg_score_200, 4), "total_chunks": len(pipe_200.chunks)},
            "config_500": {"hit_rate_pct": hit_rate_500, "mean_similarity": round(avg_score_500, 4), "total_chunks": len(pipe_500.chunks)},
            "results": results_table
        }, f, indent=2)

    print("Experiment metrics saved to 'experiments/results/chunking_experiment_results.json'.")


if __name__ == "__main__":
    run_experiment()
