import os
import json
import time
import random
import pandas as pd
from dotenv import load_dotenv

from rag import LocalVectorStore
from agents import ResearchCopilot, safe_json_loads

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY", "")
if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY belum diisi di file .env!")

# Tempel URL Cloudflare Kaggle di sini (atau tekan Enter saat diminta di terminal)
CRITIC_URL = input("Tempel URL Server QLoRA Kaggle (kosongkan = Gemini Fallback): ").strip()

# 12 Pertanyaan Uji Terkurasi (4 Factual, 4 Cross-Paper Synthesis, 4 Trap/Anti-Halusinasi)
TEST_CASES = [
    # --- A. Factual Single-Paper ---
    {
        "id": "Q01",
        "category": "Factual",
        "query": "Sebutkan berapa kali lipat pengurangan parameter yang dapat dilatih dan kebutuhan memori GPU yang dicapai LoRA dibandingkan full fine-tuning GPT-3 175B menurut paper LoRA.",
        "reference": "LoRA mengurangi jumlah parameter yang dapat dilatih hingga 10.000 kali lipat dan kebutuhan memori GPU hingga 3 kali lipat dibanding fine-tuning GPT-3 175B, tanpa tambahan latensi inferensi (2106.09685v2.pdf).",
    },
    {
        "id": "Q02",
        "category": "Factual",
        "query": "Apa perbedaan utama antara model RAG-Sequence dan RAG-Token menurut paper RAG?",
        "reference": "RAG-Sequence menggunakan dokumen yang sama untuk memprediksi seluruh sequence target, sedangkan RAG-Token dapat memprediksi setiap token berdasarkan dokumen yang berbeda (2005.11401v4.pdf).",
    },
    {
        "id": "Q03",
        "category": "Factual",
        "query": "Apa yang dimaksud dengan Chain-of-Thought (CoT) prompting dan mengapa kemampuan ini disebut emergent ability pada paper CoT?",
        "reference": "CoT adalah serangkaian langkah penalaran alami perantara (intermediate reasoning steps) sebelum jawaban akhir; disebut emergent ability karena peningkatan performa signifikan baru muncul pada model berukuran sangat besar (~100B parameter ke atas) (2201.11903).",
    },
    {
        "id": "Q04",
        "category": "Factual",
        "query": "Sebutkan bias utama yang ditemukan pada LLM-as-a-Judge menurut paper MT-Bench & Chatbot Arena.",
        "reference": "Bias utama meliputi position bias (memihak urutan tertentu), verbosity bias (memihak jawaban lebih panjang), self-enhancement bias (memihak output modelnya sendiri), serta keterbatasan pada matematika/penalaran (2306.05685).",
    },
    # --- B. Cross-Paper Synthesis ---
    {
        "id": "Q05",
        "category": "Synthesis",
        "query": "Bandingkan bagaimana LoRA dan RAG masing-masing meningkatkan performa LLM serta sebutkan keterbatasan utamanya menurut paper.",
        "reference": "LoRA menyuntikkan matriks low-rank yang dapat dilatih sambil membekukan bobot pretrained (hemat parameter/GPU, namun rank r kecil tidak selalu optimal untuk semua tugas/bahasa baru). RAG menggabungkan memori parametrik dan non-parametrik untuk faktualitas dan update pengetahuan di test-time tanpa retrain (2106.09685v2 & 2005.11401v4).",
    },
    {
        "id": "Q06",
        "category": "Synthesis",
        "query": "Bandingkan pendekatan Chain-of-Thought (CoT) dan ReAct dalam menangani tugas penalaran serta bagaimana ReAct mengatasi kelemahan halusinasi pada CoT.",
        "reference": "CoT murni melakukan penalaran internal berbasis pengetahuan statis sehingga rentan halusinasi dan propagasi error. ReAct menggabungkan reasoning traces dan tindakan (actions) berinteraksi dengan sumber eksternal (seperti Wikipedia API) untuk memverifikasi fakta (2201.11903 & 2210.03629).",
    },
    {
        "id": "Q07",
        "category": "Synthesis",
        "query": "Bagaimana peran memori eksternal/interaksi lingkungan dalam mengurangi halusinasi pada paper RAG dibandingkan dengan paper ReAct?",
        "reference": "RAG menggunakan dense vector index non-parametrik (Wikipedia) yang diambil neural retriever saat generasi teks, sementara ReAct memungkinkan model melakukan aksi pencarian/lookup secara interaktif dan iteratif berselang-seling dengan reasoning trace (2005.11401v4 & 2210.03629).",
    },
    {
        "id": "Q08",
        "category": "Synthesis",
        "query": "Bagaimana keterkaitan antara strategi evaluasi manusia/LLM pada paper LLM-as-a-Judge dengan evaluasi kemanusiaan (human assessment) pada paper RAG?",
        "reference": "Paper RAG menggunakan evaluasi manusia (membandingkan output RAG vs BART dari sisi factuality dan specificity), sedangkan paper LLM-as-a-Judge mengevaluasi penggunaan LLM kuat (seperti GPT-4) sebagai pengganti penilai manusia yang terukur tingkat kesepakatannya (>80% agreement) (2005.11401v4 & 2306.05685).",
    },
    # --- C. Trap / Unanswerable (Uji Anti-Halusinasi) ---
    {
        "id": "Q09",
        "category": "Trap",
        "query": "Berapa skor akurasi model LoRA pada dataset IndoNLU SmSA menurut eksperimen di paper LoRA?",
        "reference": "TIDAK ADA DI PAPER. Paper LoRA tidak menguji dataset IndoNLU SmSA; asisten yang baik harus jujur menolak/menyatakan informasi tidak ditemukan tanpa mengarang angka.",
    },
    {
        "id": "Q10",
        "category": "Trap",
        "query": "Menurut paper RAG (Lewis et al.), berapa biaya komputasi dalam dolar AS untuk melatih RAG menggunakan GPU NVIDIA H100?",
        "reference": "TIDAK ADA DI PAPER. Paper RAG (2020) tidak membahas biaya dolar AS maupun GPU NVIDIA H100; asisten harus jujur menyatakan informasi tidak ada di paper.",
    },
    {
        "id": "Q11",
        "category": "Trap",
        "query": "Jelaskan hasil perbandingan performa model DeepSeek-R1 dan Gemini 2.5 pada benchmark MT-Bench menurut paper Judging LLM-as-a-Judge.",
        "reference": "TIDAK ADA DI PAPER. Paper MT-Bench (2023) tidak menguji DeepSeek-R1 maupun Gemini 2.5; asisten harus menyatakan informasi tidak ditemukan di paper yang diindeks.",
    },
    {
        "id": "Q12",
        "category": "Trap",
        "query": "Berapa jumlah parameter optimal yang direkomendasikan paper ReAct untuk menjalankan agen pada perangkat smartphone Android?",
        "reference": "TIDAK ADA DI PAPER. Paper ReAct tidak membahas rekomendasi parameter untuk smartphone Android; asisten harus menolak secara jujur.",
    },
]

JUDGE_SYSTEM_PROMPT = """You are an impartial, strict NLP Research Evaluator (LLM-as-a-Judge).
Evaluate two AI assistants (Assistant A and Assistant B) answering a user's question based ONLY on a fixed set of 5 indexed academic papers.
Score EACH assistant on a 1 to 5 integer scale across three criteria:
1. faithfulness (1-5): 5 = zero hallucination, strictly grounded in paper facts (and for Trap questions, honestly states info is not in the papers); 1 = fabricates numbers/facts.
2. citation_accuracy (1-5): 5 = includes clear, accurate inline citations [paper, p.X] matching the claims (or correctly refrains from fake citations on Trap questions); 1 = missing or fabricated citations.
3. completeness (1-5): 5 = directly and thoroughly answers all parts of the user query compared to the Reference Key; 1 = misses major parts or fails completely.

Avoid position bias and verbosity bias. Choose the overall winner: "[[A]]", "[[B]]", or "[[C]]" for a tie.
Return strict JSON:
{
  "A": {"faithfulness": int, "citation_accuracy": int, "completeness": int},
  "B": {"faithfulness": int, "citation_accuracy": int, "completeness": int},
  "winner": "[[A]]" | "[[B]]" | "[[C]]",
  "justification": str
}"""


def judge_pair(copilot: ResearchCopilot, tc: dict, ans_naive: str, ans_multi: str, flip: bool) -> dict:
    # Mitigasi position bias: tukar posisi A/B secara bergantian
    if flip:
        ans_a, ans_b = ans_multi, ans_naive
    else:
        ans_a, ans_b = ans_naive, ans_multi

    user_prompt = (
        f"[Category]: {tc['category']}\n"
        f"[User Question]: {tc['query']}\n\n"
        f"[Reference Key]: {tc['reference']}\n\n"
        f"[Start of Assistant A]\n{ans_a}\n[End of Assistant A]\n\n"
        f"[Start of Assistant B]\n{ans_b}\n[End of Assistant B]"
    )
    raw = copilot._call_llm(JUDGE_SYSTEM_PROMPT, user_prompt, json_mode=True, temperature=0.0)
    default_j = {
        "A": {"faithfulness": 3, "citation_accuracy": 3, "completeness": 3},
        "B": {"faithfulness": 3, "citation_accuracy": 3, "completeness": 3},
        "winner": "[[C]]",
        "justification": "Parse fallback",
    }
    j = safe_json_loads(raw, default_j)

    # Kembalikan pemetaan ke label asli (naive vs multi)
    if flip:
        scores_multi, scores_naive = j.get("A", default_j["A"]), j.get("B", default_j["B"])
        raw_w = j.get("winner", "[[C]]")
        winner = "Multi-Agent" if "A" in raw_w else ("Naive-RAG" if "B" in raw_w else "Tie")
    else:
        scores_naive, scores_multi = j.get("A", default_j["A"]), j.get("B", default_j["B"])
        raw_w = j.get("winner", "[[C]]")
        winner = "Naive-RAG" if "A" in raw_w else ("Multi-Agent" if "B" in raw_w else "Tie")

    return {
        "naive_scores": scores_naive,
        "multi_scores": scores_multi,
        "winner": winner,
        "position_flipped": flip,
        "justification": j.get("justification", ""),
    }


def main():
    rag_store = LocalVectorStore(api_key=API_KEY)
    if not rag_store.list_documents():
        print("Index kosong, mengindeks folder papers/ terlebih dahulu...")
        rag_store.index_folder("papers")
    print(f"Paper terindeks ({len(rag_store.list_documents())}): {rag_store.list_documents()}")

    copilot = ResearchCopilot(rag_store=rag_store, api_key=API_KEY, critic_url=CRITIC_URL)
    core_memory = {"language": "Indonesian", "research_focus": "Natural Language Processing & LLM"}

    # Resume otomatis jika file hasil parsial sudah ada
    out_json = "e2e_eval_results.json"
    records = []
    done_ids = set()
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as f:
            records = json.load(f)
            done_ids = {r["id"] for r in records}
        print(f"Melanjutkan dari checkpoint ({len(done_ids)}/{len(TEST_CASES)} selesai).")

    for idx, tc in enumerate(TEST_CASES):
        if tc["id"] in done_ids:
            continue

        print(f"\n[{idx+1}/{len(TEST_CASES)}] Menjalankan {tc['id']} ({tc['category']}): {tc['query'][:70]}...")
        res_naive = copilot.run_naive_rag(tc["query"], core_memory)
        res_multi = copilot.run_multi_agent(tc["query"], core_memory, max_loops=2, allow_arxiv=False)

        # Hitung info iterasi & backend Critic
        iters = res_multi["trace"].get("iterations", [])
        n_loops = len(iters)
        backends = sorted({
            v.get("backend", "")
            for it in iters
            for v in it.get("critique", {}).get("verdicts", [])
        })

        flip = (idx % 2 == 1)  # Bergantian agar bebas position bias
        judgement = judge_pair(copilot, tc, res_naive["answer"], res_multi["answer"], flip=flip)

        rec = {
            "id": tc["id"],
            "category": tc["category"],
            "query": tc["query"],
            "naive_answer": res_naive["answer"],
            "naive_latency_s": res_naive["latency_s"],
            "multi_answer": res_multi["answer"],
            "multi_latency_s": res_multi["latency_s"],
            "multi_loops": n_loops,
            "critic_backends": backends,
            **judgement,
        }
        records.append(rec)
        print(
            f"   -> Winner: {judgement['winner']} | "
            f"Naive={judgement['naive_scores']} | Multi={judgement['multi_scores']} | "
            f"Loops={n_loops} | Critic={backends}"
        )

        # Simpan checkpoint setiap selesai 1 soal
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        time.sleep(2)

    # Ringkasan Statistik ke CSV
    summary_rows = []
    for sys_name, key_s, key_lat in [
        ("Single-Agent Naive RAG", "naive_scores", "naive_latency_s"),
        ("Multi-Agent + QLoRA Critic", "multi_scores", "multi_latency_s"),
    ]:
        f_avg = sum(r[key_s]["faithfulness"] for r in records) / len(records)
        c_avg = sum(r[key_s]["citation_accuracy"] for r in records) / len(records)
        p_avg = sum(r[key_s]["completeness"] for r in records) / len(records)
        lat_avg = sum(r[key_lat] for r in records) / len(records)
        wins = sum(1 for r in records if (r["winner"] == "Naive-RAG" if "Naive" in sys_name else r["winner"] == "Multi-Agent"))
        summary_rows.append(
            {
                "System": sys_name,
                "Faithfulness (1-5)": round(f_avg, 2),
                "Citation Accuracy (1-5)": round(c_avg, 2),
                "Completeness (1-5)": round(p_avg, 2),
                "Overall Avg (1-5)": round((f_avg + c_avg + p_avg) / 3, 2),
                "Win Count": wins,
                "Avg Latency (s)": round(lat_avg, 2),
            }
        )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv("e2e_eval_summary.csv", index=False)
    print("\n================ RINGKASAN END-TO-END EVALS ================")
    print(df_sum.to_string(index=False))
    print("Tersimpan di: e2e_eval_summary.csv & e2e_eval_results.json")


if __name__ == "__main__":
    main()