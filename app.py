# app.py — UI Streamlit untuk RAG memakai RAGPipeline (rag_pipeline.py)

import traceback
from pathlib import Path
import streamlit as st

# === gunakan pipeline Anda ===
from rag_pipeline import RAGPipeline, FileConfig
import chromadb
from chromadb.utils import embedding_functions

# ---- Konfigurasi konsisten dengan pipeline ----
PERSIST_DIR = "./chroma_db"
COLLECTION_NAME = "enterprise_docs"
DOCUMENTS_DIR = "./documents"

# Ekstensi media (untuk toggle)
MEDIA_EXTS = {".mp3", ".wav", ".m4a", ".mp4", ".avi", ".mov", ".mkv", ".webm"}

# ---- Cache pipeline agar tidak re-init setiap interaksi ----
@st.cache_resource(show_spinner=False)
def get_pipeline():
    cfg = FileConfig(
        chunk_size=1000,
        chunk_overlap=200,
        whisper_model_size="base",  # hanya dipakai kalau proses media aktif & dependensi ada
    )
    return RAGPipeline(
        persist_directory=PERSIST_DIR,
        collection_name=COLLECTION_NAME,
        config=cfg,
    )

# Helper: akses koleksi Chroma yang sama (berguna untuk clear)
@st.cache_resource(show_spinner=False)
def get_collection():
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    embed_fn = embedding_functions.DefaultEmbeddingFunction()
    try:
        return client.get_collection(name=COLLECTION_NAME, embedding_function=embed_fn)
    except Exception:
        return client.create_collection(name=COLLECTION_NAME, embedding_function=embed_fn)

# ---- UI ----
st.set_page_config(page_title="RAG + ChromaDB", page_icon="🤖", layout="wide")
st.title("🤖 RAG Pipeline + ChromaDB (Terpadu)")
st.caption("Upload → Ingest ke ChromaDB → Tanya-jawab dari dokumen Anda (semua lewat RAGPipeline)")

pipe = get_pipeline()   # <— SATU sumber kebenaran

with st.sidebar:
    st.header("⚙️ Pengaturan")
    st.write(f"Persist dir: `{PERSIST_DIR}`")
    st.write(f"Koleksi: `{COLLECTION_NAME}`")
    st.write(f"Folder dokumen: `{DOCUMENTS_DIR}`")

    chunk_size = st.number_input("Chunk size", 200, 4000, pipe.config.chunk_size, 100)
    chunk_overlap = st.number_input("Chunk overlap", 0, 1000, pipe.config.chunk_overlap, 50)
    n_results = st.slider("Top-K hasil (retrieval)", 1, 10, 3)
    process_media = st.toggle(
        "Proses media (audio/video)",
        value=False,
        help="Berat & butuh whisper/moviepy/pydub. Matikan jika tidak perlu."
    )

    # Upload -> simpan ke ./documents
    st.markdown("---")
    uploaded = st.file_uploader(
        "📂 Upload dokumen (banyak file sekaligus)",
        type=[
            "pdf","docx","pptx","txt","md","csv","xls","xlsx","json",
            "html","htm","mp3","wav","m4a","mp4","avi","mov","mkv","webm"
        ],
        accept_multiple_files=True
    )
    if uploaded:
        save_dir = Path(DOCUMENTS_DIR)
        save_dir.mkdir(parents=True, exist_ok=True)
        for f in uploaded:
            (save_dir / f.name).write_bytes(f.read())
        st.success(f"{len(uploaded)} file tersimpan ke `{DOCUMENTS_DIR}`")

    st.markdown("---")
    if st.button("🧹 Bersihkan koleksi"):
        client = chromadb.PersistentClient(path=PERSIST_DIR)
        try:
            client.delete_collection(COLLECTION_NAME)
            # reset cache koleksi
            get_collection.clear()
            st.success("Koleksi dihapus.")
        except Exception:
            st.warning("Koleksi belum ada / sudah terhapus.")
        st.rerun()

col1, col2 = st.columns(2)

with col1:
    st.subheader("📥 Ingest Dokumen")
    st.write(f"Dokumen akan diproses dari: `{DOCUMENTS_DIR}`")
    if st.button("🚀 Proses Dokumen Sekarang"):
        # sinkronkan parameter chunking ke pipeline yg dicache
        pipe.config.chunk_size = int(chunk_size)
        pipe.config.chunk_overlap = int(chunk_overlap)

        # Jika proses media OFF, singkirkan ekstensi media dari daftar supported_types agar tidak diproses
        if not process_media:
            pipe.config.supported_types = [ext for ext in pipe.config.supported_types if ext not in MEDIA_EXTS]
        else:
            # pastikan semua ext default ada (jaga-jaga kalau pernah dikurangi)
            default_exts = [
                '.pdf', '.docx', '.pptx', '.xlsx', '.txt', '.csv',
                '.json', '.html', '.eml', '.md',
                '.mp3', '.wav', '.m4a', '.mp4', '.avi', '.mov', '.mkv', '.webm'
            ]
            pipe.config.supported_types = default_exts

        with st.spinner("Memproses & menyimpan embedding ke ChromaDB..."):
            try:
                res = pipe.process_directory(DOCUMENTS_DIR, batch_size=10)
                st.success("Selesai ingest.")
                st.json(res)
            except Exception:
                st.error("Gagal ingest.")
                st.code(traceback.format_exc())

with col2:
    st.subheader("🔎 Tanya Jawab (Retrieval)")
    q = st.text_input("Pertanyaan Anda", placeholder="Contoh: What is TechCorp Solutions?")
    if st.button("Cari Jawaban"):
        if not q.strip():
            st.warning("Tulis pertanyaannya dulu.")
        else:
            try:
                out = pipe.db_manager.query(
                    collection_name=COLLECTION_NAME,
                    query_texts=[q],
                    n_results=n_results
                )
                docs = out.get("documents", [[]])[0]
                metas = out.get("metadatas", [[]])[0]
                if not docs:
                    st.info("Tidak ada hasil relevan.")
                else:
                    for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
                        with st.expander(f"Hasil {i} • Source: {meta.get('source', 'Unknown')}"):
                            st.write(doc)
                            st.caption(f"Chunk #{meta.get('chunk_index')} • size={meta.get('chunk_size')}")
            except Exception:
                st.error("Error saat query.")
                st.code(traceback.format_exc())

st.markdown("---")
st.caption(
    "Tips: jika hasil tidak nyambung, hapus koleksi lewat tombol di sidebar lalu ingest ulang. "
    "Matikan 'Proses media' bila dependensi belum terpasang atau ingin UI lebih responsif."
)
