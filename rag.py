import os
import re
import json
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Any, Optional

import fitz  # PyMuPDF
import numpy as np
import requests
from google import genai
from google.genai import types

EMBED_MODEL = "gemini-embedding-001"
STORAGE_DIR = Path("storage")
META_PATH = STORAGE_DIR / "index_meta.json"
VECS_PATH = STORAGE_DIR / "index_vecs.npy"


def clean_text(text: str) -> str:
    text = re.sub(r"-\s*\n\s*", "", text)  # gabung kata terpotong hyphen
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pdf_chunks(
    doc_name: str,
    pdf_path: Optional[str] = None,
    pdf_bytes: Optional[bytes] = None,
    chunk_size: int = 2200,
    overlap: int = 300,
) -> List[Dict[str, Any]]:
    """Ekstrak teks PDF per halaman lalu potong menjadi chunk dengan metadata halaman."""
    if pdf_bytes is not None:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    elif pdf_path is not None:
        doc = fitz.open(pdf_path)
    else:
        raise ValueError("Harus menyertakan pdf_path atau pdf_bytes.")

    chunks = []
    step = max(1, chunk_size - overlap)
    chunk_idx = 0

    for page_num in range(len(doc)):
        raw = doc[page_num].get_text("text")
        text = clean_text(raw)
        if len(text) < 80:
            continue

        start = 0
        while start < len(text):
            piece = text[start : start + chunk_size].strip()
            if len(piece) >= 80:
                chunks.append(
                    {
                        "chunk_id": f"{doc_name}::p{page_num+1}::c{chunk_idx}",
                        "doc_name": doc_name,
                        "page": page_num + 1,
                        "text": piece,
                        "source_type": "local_pdf",
                    }
                )
                chunk_idx += 1
            if start + chunk_size >= len(text):
                break
            start += step

    doc.close()
    return chunks


class LocalVectorStore:
    """Vector database ringan berbasis NumPy + JSON (cosine similarity)."""

    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.chunks: List[Dict[str, Any]] = []
        self.vectors: Optional[np.ndarray] = None
        STORAGE_DIR.mkdir(exist_ok=True)
        self.load()

    def load(self):
        if META_PATH.exists() and VECS_PATH.exists():
            with open(META_PATH, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
            self.vectors = np.load(VECS_PATH)

    def save(self):
        with open(META_PATH, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)
        if self.vectors is not None:
            np.save(VECS_PATH, self.vectors)

    def clear(self):
        self.chunks = []
        self.vectors = None
        if META_PATH.exists():
            META_PATH.unlink()
        if VECS_PATH.exists():
            VECS_PATH.unlink()

    def list_documents(self) -> List[str]:
        return list(dict.fromkeys(c["doc_name"] for c in self.chunks))

    def _embed_batch(self, texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> np.ndarray:
        all_vecs = []
        batch_size = 25
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            for attempt in range(6):
                try:
                    resp = self.client.models.embed_content(
                        model=EMBED_MODEL,
                        contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type),
                    )
                    for emb in resp.embeddings:
                        all_vecs.append(emb.values)
                    break
                except Exception as e:
                    err_str = str(e)
                    is_rate_limit = "429" in err_str or "RESOURCE_EXHAUSTED" in err_str
                    if attempt == 5:
                        raise e
                    if is_rate_limit:
                        m = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, flags=re.IGNORECASE)
                        wait_s = float(m.group(1)) + 3.0 if m else 35.0
                        print(f"[Rate Limit 429] Jeda otomatis {wait_s:.1f} detik, lalu lanjut...")
                        time.sleep(wait_s)
                    else:
                        time.sleep(3 * (attempt + 1))

        arr = np.array(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.clip(norms, 1e-12, None)

    def add_pdf(self, doc_name: str, pdf_path: Optional[str] = None, pdf_bytes: Optional[bytes] = None) -> int:
        if doc_name in self.list_documents():
            return 0  # sudah terindeks, skip duplikat

        new_chunks = extract_pdf_chunks(doc_name=doc_name, pdf_path=pdf_path, pdf_bytes=pdf_bytes)
        if not new_chunks:
            return 0

        new_vecs = self._embed_batch([c["text"] for c in new_chunks], task_type="RETRIEVAL_DOCUMENT")
        self.chunks.extend(new_chunks)
        if self.vectors is None or len(self.vectors) == 0:
            self.vectors = new_vecs
        else:
            self.vectors = np.vstack([self.vectors, new_vecs])
        self.save()
        return len(new_chunks)

    def index_folder(self, folder_path: str = "papers") -> Dict[str, int]:
        folder = Path(folder_path)
        stats = {}
        if not folder.exists():
            return stats
        for pdf_file in sorted(folder.glob("*.pdf")):
            added = self.add_pdf(doc_name=pdf_file.name, pdf_path=str(pdf_file))
            stats[pdf_file.name] = added
        return stats

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.chunks or self.vectors is None or len(self.chunks) == 0:
            return []
        q_vec = self._embed_batch([query], task_type="RETRIEVAL_QUERY")[0]
        scores = self.vectors @ q_vec
        top_idxs = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_idxs:
            item = dict(self.chunks[int(idx)])
            item["score"] = float(scores[int(idx)])
            results.append(item)
        return results


def search_arxiv_api(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """Tool ArXiv Search: mencari abstrak paper terbaru langsung dari ArXiv API."""
    encoded = urllib.parse.quote(query)
    url = f"http://export.arxiv.org/api/query?search_query=all:{encoded}&start=0&max_results={max_results}"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    papers = []
    for entry in root.findall("atom:entry", ns):
        title = clean_text(entry.findtext("atom:title", default="", namespaces=ns))
        summary = clean_text(entry.findtext("atom:summary", default="", namespaces=ns))
        entry_id = entry.findtext("atom:id", default="", namespaces=ns)
        arxiv_id = entry_id.split("/abs/")[-1] if "/abs/" in entry_id else entry_id
        papers.append(
            {
                "chunk_id": f"arxiv::{arxiv_id}",
                "doc_name": f"ArXiv:{arxiv_id} ({title[:45]}...)",
                "page": 1,
                "text": f"Title: {title}. Abstract: {summary}",
                "score": 0.75,
                "source_type": "arxiv_api",
            }
        )
    return papers


def download_arxiv_pdf(id_or_url: str) -> tuple[str, bytes]:
    """Unduh PDF langsung dari ID atau URL ArXiv untuk demo on-the-fly."""
    match = re.search(r"(\d{4}\.\d{4,5}(?:v\d+)?)", id_or_url.strip())
    if not match:
        raise ValueError("Format ID/URL ArXiv tidak dikenali. Contoh: 2106.09685 atau https://arxiv.org/abs/2106.09685")
    arxiv_id = match.group(1)
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    resp = requests.get(pdf_url, timeout=30, headers={"User-Agent": "ResearchCopilot/1.0"})
    resp.raise_for_status()
    return f"arxiv_{arxiv_id}.pdf", resp.content