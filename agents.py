import re
import json
import time
from typing import List, Dict, Any, Optional

import requests
from google import genai
from google.genai import types

from rag import LocalVectorStore, search_arxiv_api

LLM_MODEL = "gemini-3.5-flash-lite"


def safe_json_loads(text: str, default: Any) -> Any:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # Escape backslash liar (misal \Delta, \in, \ll) yang bikin json.loads crash
    sanitized = re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", text)
    for candidate in (text, sanitized):
        try:
            return json.loads(candidate)
        except Exception:
            match = re.search(r"\{.*\}", candidate, flags=re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except Exception:
                    pass
    return default


class ResearchCopilot:
    def __init__(self, rag_store: LocalVectorStore, api_key: str, critic_url: str = ""):
        self.rag = rag_store
        self.client = genai.Client(api_key=api_key)
        self.critic_url = critic_url.strip().rstrip("/")

    def _call_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
        temperature: float = 0.2,
    ) -> str:
        config_kwargs: Dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        for attempt in range(5):
            try:
                resp = self.client.models.generate_content(
                    model=LLM_MODEL,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                return resp.text or ""
            except Exception as e:
                err_str = str(e)
                if attempt == 4:
                    raise e
                if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                    m = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, flags=re.IGNORECASE)
                    wait_s = float(m.group(1)) + 3.0 if m else 20.0
                    print(f"[LLM Rate Limit 429] Jeda otomatis {wait_s:.1f}s...")
                    time.sleep(wait_s)
                else:
                    time.sleep(2 * (attempt + 1))
        return ""

    # ---------------------------------------------------------
    # AGENT 1: ORCHESTRATOR / PLANNER
    # ---------------------------------------------------------
    def planner_agent(self, query: str, core_memory: Dict[str, str], allow_arxiv: bool) -> Dict[str, Any]:
        docs = self.rag.list_documents()
        latest_doc = docs[-1] if docs else "None"  # <--- UPDATE 1
        system_prompt = (
            "You are the Orchestrator/Planner Agent of a Multi-Agent Research Copilot. "
            "Analyze the user query and available local PDF papers. "
            "Decompose the query into 1 to 3 concise English search sub-queries optimized for scientific paper retrieval. "
            "If the user refers to 'the new paper' or 'recently added paper', include the filename/ID of Most Recently Added Paper in the sub-query. "
            "Set need_arxiv=true ONLY if external ArXiv search is allowed AND the local papers clearly do not cover the topic. "
            'Return strict JSON: {"reasoning": str, "sub_queries": [str], "need_arxiv": bool, "arxiv_query": str}'
        )
        user_prompt = (
            f"User Core Memory: {json.dumps(core_memory, ensure_ascii=False)}\n"
            f"Indexed Local Papers (oldest to newest): {docs}\n"
            f"Most Recently Added Paper: {latest_doc}\n"  # <--- UPDATE 1
            f"Allow External ArXiv Tool: {allow_arxiv}\n"
            f"User Query: {query}"
        )
        raw = self._call_llm(system_prompt, user_prompt, json_mode=True, temperature=0.1)
        plan = safe_json_loads(
            raw,
            {
                "reasoning": "Fallback direct retrieval.",
                "sub_queries": [query],
                "need_arxiv": False,
                "arxiv_query": "",
            },
        )
        if not plan.get("sub_queries"):
            plan["sub_queries"] = [query]
        plan["need_arxiv"] = bool(plan.get("need_arxiv", False)) and allow_arxiv
        return plan

    # ---------------------------------------------------------
    # AGENT 2: RETRIEVER (TOOL WORKER)
    # ---------------------------------------------------------
    def retriever_agent(self, plan: Dict[str, Any], top_k: int = 6) -> List[Dict[str, Any]]:
        sub_queries = plan.get("sub_queries", [])[:3]
        if not sub_queries:
            return []

        per_sub_k = max(2, top_k // len(sub_queries))
        selected: Dict[str, Dict[str, Any]] = {}
        overflow: List[Dict[str, Any]] = []

        for sq in sub_queries:
            hits = self.rag.search(sq, top_k=top_k)
            taken = 0
            for hit in hits:
                cid = hit["chunk_id"]
                if cid in selected:
                    continue
                if taken < per_sub_k:
                    selected[cid] = hit
                    taken += 1
                else:
                    overflow.append(hit)

        for hit in sorted(overflow, key=lambda x: x["score"], reverse=True):
            if len(selected) >= top_k:
                break
            if hit["chunk_id"] not in selected:
                selected[hit["chunk_id"]] = hit

        ranked = list(selected.values())[:top_k]

        if plan.get("need_arxiv") and plan.get("arxiv_query"):
            try:
                arxiv_hits = search_arxiv_api(plan["arxiv_query"], max_results=2)
                ranked.extend(arxiv_hits)
            except Exception:
                pass

        return ranked

    # ---------------------------------------------------------
    # AGENT 3: SYNTHESIZER (CHAINED COMPLEX PROMPT)
    # ---------------------------------------------------------
    def synthesizer_agent(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        core_memory: Dict[str, str],
        critique_feedback: Optional[str] = None,
    ) -> Dict[str, Any]:
        context_block = "\n\n".join(
            f"[ID: {i+1} | Source: {c['doc_name']} | Page: {c['page']}]\n{c['text']}"
            for i, c in enumerate(chunks)
        )

        # CHAIN STEP 1: Evidence Extraction (Grounded Notes)
        step1_sys = (
            "You are Step 1 of a Research Synthesizer Agent (Evidence Extractor). "
            "Extract ONLY factual findings, definitions, metrics, or methods from the provided excerpts "
            "that are relevant to the user query. Always preserve the exact tag [ID: X | Source, p.Y] next to each note. "
            "Do NOT extrapolate or use outside knowledge. If an aspect is not in the excerpts, explicitly state that. "
            "Write all mathematical notations in simple plain text (e.g., W0 + BA, p(y|x), r << min(d,k)) without LaTeX or backslashes."  # <--- UPDATE 2
        )
        step1_user = f"Query: {query}\n\nRetrieved Excerpts:\n{context_block}"
        extracted_notes = self._call_llm(step1_sys, step1_user, json_mode=False, temperature=0.1)

        # CHAIN STEP 2: Final Synthesis + Atomic English Claims for Verification
        lang = core_memory.get("language", "Indonesian")
        focus = core_memory.get("research_focus", "NLP & Artificial Intelligence")
        revision_block = (
            f"\n\nCRITICAL FEEDBACK FROM CRITIC AGENT (YOU MUST FIX ALL FLAGGED CLAIMS):\n{critique_feedback}\n"
            "Remove or strictly soften any claim marked REFUTED or NOT_ENOUGH_INFO so every statement is 100% backed by the excerpts."
            if critique_feedback
            else ""
        )

        step2_sys = (
            "You are Step 2 of a Research Synthesizer Agent. "
            f"Write a clear, structured academic answer in {lang} tailored to a researcher focused on {focus}. "
            "Rules:\n"
            "1. Rely STRICTLY on the extracted evidence notes. Never invent metrics, methods, or citations.\n"
            "2. Include inline citations like [paper_name.pdf, p.X].\n"
            "3. If the provided papers do not contain enough information, state clearly that the information is not found.\n"
            "4. Extract 2 to 3 key atomic POSITIVE factual claims from your answer in ENGLISH (for the English SciFact Critic model). "  # <--- UPDATE 2
            "Do NOT include meta-claims or negative statements like 'Information about X is not found'. "
            "Map each claim to the EXACT excerpt_id (integer X from [ID: X]) that directly proves that claim.\n"
            f"5. ALWAYS write the 'answer' strictly in {lang}. Write math symbols in plain text (e.g., W0 + BA, p(y|x), h_t) — NEVER use LaTeX syntax, dollar signs ($), or backslashes.\n"  # <--- UPDATE 2
            'Return strict JSON: {"answer": str, "claims": [{"claim": str, "excerpt_id": int}]}'
        )
        step2_user = (
            f"User Query: {query}\n\n"
            f"Extracted Evidence Notes:\n{extracted_notes}"
            f"{revision_block}"
        )
        raw = self._call_llm(step2_sys, step2_user, json_mode=True, temperature=0.2)
        parsed = safe_json_loads(raw, {"answer": extracted_notes, "claims": []})
        parsed["extracted_notes"] = extracted_notes
        return parsed

    # ---------------------------------------------------------
    # AGENT 4: CRITIC / VERIFIER (QLoRA SERVER + GEMINI FALLBACK)
    # ---------------------------------------------------------
    def _verify_single_claim_qlora(self, claim: str, title: str, excerpt: str) -> Optional[Dict[str, Any]]:
        if not self.critic_url:
            return None
        try:
            resp = requests.post(
                f"{self.critic_url}/verify",
                json={"claim": claim, "title": title, "excerpt": excerpt},
                timeout=45,  # <--- UPDATE 3
            )
            if resp.status_code == 200:
                data = resp.json()
                verdict = str(data.get("verdict", "NOT_ENOUGH_INFO")).upper()
                if verdict not in {"SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"}:
                    verdict = "NOT_ENOUGH_INFO"
                return {
                    "verdict": verdict,
                    "evidence_quote": data.get("evidence_quote", ""),
                    "reason": data.get("reason", ""),
                    "backend": "QLoRA Fine-Tuned (Qwen2.5-3B)",
                }
        except Exception:
            return None
        return None

    def _verify_single_claim_gemini(self, claim: str, title: str, excerpt: str) -> Dict[str, Any]:
        sys_prompt = (
            "You are a strict Scientific Claim Verifier (Critic Agent). "
            "Verify whether the EXCERPT strictly SUPPORTS, REFUTES, or provides NOT_ENOUGH_INFO for the CLAIM. "
            'Respond ONLY with JSON: {"verdict": "SUPPORTED"|"REFUTED"|"NOT_ENOUGH_INFO", "evidence_quote": str, "reason": str}'
        )
        user_prompt = f"CLAIM: {claim}\nTITLE: {title}\nEXCERPT: {excerpt}"
        raw = self._call_llm(sys_prompt, user_prompt, json_mode=True, temperature=0.0)
        obj = safe_json_loads(
            raw,
            {"verdict": "NOT_ENOUGH_INFO", "evidence_quote": "", "reason": "Parse error fallback."},
        )
        verdict = str(obj.get("verdict", "NOT_ENOUGH_INFO")).upper()
        if verdict not in {"SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"}:
            verdict = "NOT_ENOUGH_INFO"
        return {
            "verdict": verdict,
            "evidence_quote": obj.get("evidence_quote", ""),
            "reason": obj.get("reason", ""),
            "backend": "Gemini Critic (Fallback)",
        }

    def critic_agent(self, claims: List[Dict[str, Any]], chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        verdicts = []
        issues = []

        for item in claims[:3]:  # <--- UPDATE 4 (maks 3 klaim utama agar demo cepat)
            claim_text = str(item.get("claim", "")).strip()
            if not claim_text:
                continue

            ex_idx = int(item.get("excerpt_id", 1)) - 1
            if ex_idx < 0 or ex_idx >= len(chunks):
                ex_idx = 0
            chunk = chunks[ex_idx]

            res = self._verify_single_claim_qlora(claim_text, chunk["doc_name"], chunk["text"])
            if res is None:
                res = self._verify_single_claim_gemini(claim_text, chunk["doc_name"], chunk["text"])

            entry = {
                "claim": claim_text,
                "source": f"{chunk['doc_name']} (p.{chunk['page']})",
                **res,
            }
            verdicts.append(entry)
            if entry["verdict"] != "SUPPORTED":
                issues.append(
                    f"- Claim: \"{claim_text}\" -> Verdict: {entry['verdict']} (Reason: {entry['reason']})"
                )

        passed = len(issues) == 0
        return {
            "passed": passed,
            "verdicts": verdicts,
            "feedback": "\n".join(issues),
        }

    # ---------------------------------------------------------
    # PIPELINE A: MULTI-AGENT + VERIFICATION LOOP
    # ---------------------------------------------------------
    def run_multi_agent(
        self,
        query: str,
        core_memory: Dict[str, str],
        top_k: int = 6,
        max_loops: int = 2,
        allow_arxiv: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.time()
        trace: Dict[str, Any] = {"mode": "Multi-Agent + Critic", "iterations": []}

        # 1. Planner
        plan = self.planner_agent(query, core_memory, allow_arxiv=allow_arxiv)
        trace["plan"] = plan

        # 2. Retriever
        chunks = self.retriever_agent(plan, top_k=top_k)
        trace["retrieved_chunks"] = chunks

        if not chunks:
            return {
                "answer": "Belum ada dokumen paper yang terindeks. Silakan indeks folder `papers/`, unggah PDF, atau masukkan ID ArXiv di sidebar.",
                "trace": trace,
                "latency_s": round(time.time() - t0, 2),
            }

        # 3 & 4. Synthesizer <-> Critic Loop
        feedback = None
        final_answer = ""

        for loop_idx in range(1, max_loops + 1):
            synth = self.synthesizer_agent(query, chunks, core_memory, critique_feedback=feedback)
            final_answer = synth.get("answer", "")
            claims = synth.get("claims", [])

            if claims:
                critique = self.critic_agent(claims, chunks)
            else:
                critique = {"passed": True, "verdicts": [], "feedback": ""}

            trace["iterations"].append(
                {
                    "loop": loop_idx,
                    "draft_answer": final_answer,
                    "extracted_notes": synth.get("extracted_notes", ""),
                    "critique": critique,
                }
            )

            if critique["passed"]:
                break
            feedback = critique["feedback"]

        return {
            "answer": final_answer,
            "trace": trace,
            "latency_s": round(time.time() - t0, 2),
        }

    # ---------------------------------------------------------
    # PIPELINE B: SINGLE-AGENT NAIVE RAG (BASELINE EVALUASI)
    # ---------------------------------------------------------
    def run_naive_rag(self, query: str, core_memory: Dict[str, str], top_k: int = 6) -> Dict[str, Any]:
        t0 = time.time()
        chunks = self.rag.search(query, top_k=top_k)
        if not chunks:
            return {
                "answer": "Belum ada dokumen paper yang terindeks.",
                "trace": {"mode": "Single-Agent Naive RAG", "retrieved_chunks": []},
                "latency_s": round(time.time() - t0, 2),
            }

        context_block = "\n\n".join(
            f"[{c['doc_name']}, p.{c['page']}]\n{c['text']}" for c in chunks
        )
        lang = core_memory.get("language", "Indonesian")
        sys_prompt = f"You are a helpful research assistant. Answer the question in {lang} using the provided context."
        user_prompt = f"Context:\n{context_block}\n\nQuestion: {query}"
        answer = self._call_llm(sys_prompt, user_prompt, json_mode=False, temperature=0.3)

        return {
            "answer": answer,
            "trace": {"mode": "Single-Agent Naive RAG", "retrieved_chunks": chunks},
            "latency_s": round(time.time() - t0, 2),
        }