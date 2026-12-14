import os
import streamlit as st
from dotenv import load_dotenv

from rag import LocalVectorStore, download_arxiv_pdf
from agents import ResearchCopilot

load_dotenv()

st.set_page_config(page_title="Multi-Agent Research Copilot", page_icon="📚", layout="wide")
st.title("📚 Multi-Agent Research Copilot")
st.caption("Asisten Riset Berbasis RAG & Verifikasi Klaim QLoRA")

# Ambil API Key dari .env atau Streamlit Secrets
default_api_key = os.getenv("GEMINI_API_KEY", "")
if not default_api_key:
    try:
        default_api_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        default_api_key = ""

# ---------------------------------------------------------
# SIDEBAR: KONFIGURASI, MEMORY, & KNOWLEDGE BASE
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Konfigurasi Sistem")
    if default_api_key:
        api_key = default_api_key
        st.success("🔑 API Key aktif")
    else:
        api_key = st.text_input("Gemini API Key", value="", type="password")
        if not api_key:
            st.warning("Masukkan Gemini API Key terlebih dahulu.")
            st.stop()

    mode = st.radio(
        "Mode Arsitektur",
        ["Multi-Agent + Critic", "Single-Agent Naive RAG (Baseline)"],
        index=0,
    )

    critic_url = st.text_input(
        "URL Server QLoRA Critic",
        placeholder="https://xxxx.trycloudflare.com (opsional)",
        help="Isi URL server Kaggle untuk memakai Qwen2.5-3B QLoRA. Kosongkan untuk Gemini Fallback.",
    )
    allow_arxiv = st.checkbox("Aktifkan ArXiv Search API", value=False)
    max_loops = st.slider("Maks. Total Iterasi (Draft + Revisi)", 1, 3, 2)

    critic_url = st.text_input(
        "URL Server QLoRA Critic (Kaggle/Colab)",
        placeholder="https://xxxx.trycloudflare.com (kosong = Fallback Gemini)",
        help="Jika diisi, Critic Agent memakai model Qwen2.5-3B LoRA kamu. Jika kosong/offline, otomatis fallback ke Gemini.",
    )
    allow_arxiv = st.checkbox("Izinkan Planner memanggil ArXiv Search API", value=False)
    max_loops = st.slider("Maks. Iterasi Revisi Critic", 1, 3, 2)

    st.divider()
    st.header("🧠 Core Memory (Profil Peneliti)")
    language = st.selectbox("Bahasa Jawaban", ["Indonesian", "English"], index=0)
    research_focus = st.text_input("Fokus Riset", value="Natural Language Processing & LLM")
    core_memory = {"language": language, "research_focus": research_focus}

    st.divider()
    st.header("📂 Knowledge Base (Archival Memory)")

    if "rag_store" not in st.session_state or st.session_state.get("last_key") != api_key:
        st.session_state.rag_store = LocalVectorStore(api_key=api_key)
        st.session_state.last_key = api_key

    rag_store: LocalVectorStore = st.session_state.rag_store

    # 1. Indeks 5 PDF default di folder papers/
    if st.button("📥 Indeks Folder `papers/`", use_container_width=True):
        with st.spinner("Mengekstrak & mengindeks PDF di folder `papers/`..."):
            stats = rag_store.index_folder("papers")
        if stats:
            st.success(f"Selesai! Chunks baru: {stats}")
        else:
            st.info("Folder `papers/` kosong atau tidak ditemukan.")

    # 2. Upload PDF random (Demo Live Dosen)
    uploaded_files = st.file_uploader("Upload PDF Baru", type=["pdf"], accept_multiple_files=True)
    if uploaded_files and st.button("➕ Indeks PDF Terunggah", use_container_width=True):
        with st.spinner("Mengindeks PDF yang diunggah..."):
            total_new = 0
            for uf in uploaded_files:
                total_new += rag_store.add_pdf(doc_name=uf.name, pdf_bytes=uf.read())
        st.success(f"Berhasil mengindeks {total_new} chunk baru!")

    # 3. Indeks langsung dari URL / ID ArXiv
    arxiv_input = st.text_input("Tambah Paper dari ID/URL ArXiv", placeholder="misal: 2106.09685")
    if arxiv_input and st.button("🌐 Unduh & Indeks dari ArXiv", use_container_width=True):
        try:
            with st.spinner(f"Mengunduh & mengindeks {arxiv_input}..."):
                fname, pdf_bytes = download_arxiv_pdf(arxiv_input)
                added = rag_store.add_pdf(doc_name=fname, pdf_bytes=pdf_bytes)
            st.success(f"Berhasil mengindeks `{fname}` ({added} chunk).")
        except Exception as e:
            st.error(f"Gagal mengunduh ArXiv: {e}")

    # Daftar dokumen terindeks
    docs = rag_store.list_documents()
    st.markdown(f"**Terindeks ({len(docs)} paper, {len(rag_store.chunks)} chunks):**")
    for d in docs:
        st.markdown(f"- `{d}`")

    if docs and st.button("🗑️ Bersihkan Index", use_container_width=True):
        rag_store.clear()
        st.rerun()

# ---------------------------------------------------------
# HELPER RENDER EXECUTION TRACE
# ---------------------------------------------------------
def render_trace(trace: dict, latency_s: float):
    with st.expander(f"🔍 Lihat Jejak Kerja Agen ({trace.get('mode')}) — {latency_s}s"):
        if "plan" in trace:
            st.markdown("**1. Orchestrator / Planner Agent**")
            st.json(trace["plan"])

        chunks = trace.get("retrieved_chunks", [])
        st.markdown(f"**2. Retriever Agent ({len(chunks)} potongan sumber diambil)**")
        for i, c in enumerate(chunks, 1):
            st.markdown(
                f"- **[{i}] `{c['doc_name']}` (hal. {c['page']})** — *score: {c.get('score', 0):.3f}*  \n"
                f"  _{c['text'][:240]}..._"
            )

        iterations = trace.get("iterations", [])
        if iterations:
            st.markdown("**3 & 4. Synthesizer (Chained Prompt) ↔ Critic Agent Loop**")
            for it in iterations:
                crit = it["critique"]
                status = "✅ LOLOS VERIFIKASI" if crit["passed"] else "⚠️ REVISI DIPICU"
                st.markdown(f"#### Iterasi {it['loop']} — {status}")
                if crit["verdicts"]:
                    for v in crit["verdicts"]:
                        badge = {"SUPPORTED": "🟢", "REFUTED": "🔴", "NOT_ENOUGH_INFO": "🟡"}.get(v["verdict"], "⚪")
                        st.markdown(
                            f"- {badge} **{v['verdict']}** (`{v['backend']}`) | Sumber: `{v['source']}`  \n"
                            f"  **Klaim:** {v['claim']}  \n"
                            f"  **Alasan:** {v['reason']}"
                        )
                else:
                    st.info("Tidak ada klaim spesifik yang diaudit (jawaban berupa penolakan/klarifikasi).")

# ---------------------------------------------------------
# MAIN CHAT INTERFACE
# ---------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("trace"):
            render_trace(msg["trace"], msg.get("latency_s", 0.0))

if prompt := st.chat_input("Tanyakan sesuatu tentang paper yang terindeks (misal: Bandingkan metode LoRA dan RAG)..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    copilot = ResearchCopilot(rag_store=rag_store, api_key=api_key, critic_url=critic_url)

    with st.chat_message("assistant"):
        with st.spinner(f"Menjalankan {mode}..."):
            if mode == "Multi-Agent + Critic":
                result = copilot.run_multi_agent(
                    query=prompt,
                    core_memory=core_memory,
                    max_loops=max_loops,
                    allow_arxiv=allow_arxiv,
                )
            else:
                result = copilot.run_naive_rag(query=prompt, core_memory=core_memory)

        st.markdown(result["answer"])
        render_trace(result["trace"], result["latency_s"])

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "trace": result["trace"],
            "latency_s": result["latency_s"],
        }
    )