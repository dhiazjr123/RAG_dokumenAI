import os
import logging
from typing import List, Dict, Optional
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass
import hashlib
import tempfile
import csv
import json
import email

# File processing
import pypdf
from docx import Document
import pandas as pd
from pptx import Presentation
import xml.etree.ElementTree as ET  # (opsional, dipertahankan jika nanti dipakai)
from bs4 import BeautifulSoup
import markdown

# Vector operations
import chromadb
from chromadb.utils import embedding_functions
import numpy as np

# Text processing
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document as LangchainDocument


# ==========================
# ChromaDB Manager
# ==========================
class ChromaDBManager:
    """Manages interactions with ChromaDB"""

    def __init__(self, persist_directory: str):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.logger = logging.getLogger(__name__)
        # Default small/fast embedding function
        self.embedding_function = embedding_functions.DefaultEmbeddingFunction()
        # Initialize collection during setup (default name)
        self.initialize_collection("enterprise_docs")

    def initialize_collection(self, collection_name: str):
        """Initialize collection during setup"""
        try:
            collection = self.client.get_collection(
                name=collection_name,
                embedding_function=self.embedding_function
            )
            self.logger.info(f"Using existing collection: {collection_name}")
        except Exception:
            collection = self.client.create_collection(
                name=collection_name,
                embedding_function=self.embedding_function
            )
            self.logger.info(f"Created new collection: {collection_name}")
        return collection

    def get_or_create_collection(self, collection_name: str):
        """Get existing collection or create new one"""
        try:
            return self.client.get_collection(
                name=collection_name,
                embedding_function=self.embedding_function
            )
        except Exception:
            return self.client.create_collection(
                name=collection_name,
                embedding_function=self.embedding_function
            )

    def add_documents(self, collection_name: str, documents: List[LangchainDocument]):
        """Add documents to the collection"""
        try:
            collection = self.get_or_create_collection(collection_name)
            if not documents:
                return

            docs = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            ids = [
                f"{doc.metadata['file_hash']}_{doc.metadata['chunk_index']}"
                for doc in documents
            ]

            collection.add(
                documents=docs,
                metadatas=metadatas,
                ids=ids
            )
            self.logger.info(f"Added {len(documents)} documents to collection {collection_name}")
        except Exception as e:
            self.logger.error(f"Error adding documents to ChromaDB: {str(e)}")
            raise

    def query(self, collection_name: str, query_texts: List[str], n_results: int = 5):
        """Query the collection"""
        try:
            collection = self.get_or_create_collection(collection_name)
            results = collection.query(
                query_texts=query_texts,
                n_results=n_results
            )
            return results
        except Exception as e:
            self.logger.error(f"Error querying ChromaDB: {str(e)}")
            raise


# ==========================
# Config
# ==========================
@dataclass
class FileConfig:
    """Configuration for file processing"""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    supported_types: List[str] = None
    whisper_model_size: str = "base"  # tiny, base, small, medium, large
    device: str = "cpu"               # default aman; akan auto-set CUDA jika tersedia

    def __post_init__(self):
        self.supported_types = [
            # Dokumen
            '.pdf', '.docx', '.pptx', '.xlsx', '.txt', '.csv',
            '.json', '.html', '.eml', '.md',
            # Media (opsional)
            '.mp3', '.wav', '.m4a', '.mp4', '.avi', '.mov', '.mkv', '.webm'
        ]


# ==========================
# Media Processor (lazy import)
# ==========================
class MediaProcessor:
    """Handles audio and video processing using Whisper (opsional)"""

    def __init__(self, config: FileConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)

        # Lazy import untuk torch/whisper/moviepy/pydub
        # Tidak akan mematikan app jika modul tidak ada — hanya menonaktifkan fitur media.
        self._torch = None
        self.whisper = None
        self.mp = None
        self.AudioSegment = None

        # torch (opsional)
        try:
            import torch as _torch
            self._torch = _torch
            if _torch.cuda.is_available():
                self.config.device = "cuda"
            else:
                self.config.device = "cpu"
        except Exception as e:
            self.logger.warning(f"torch tidak tersedia: {e}")
            self.config.device = "cpu"

        # whisper (opsional)
        try:
            import whisper as _whisper
            self.whisper = _whisper.load_model(self.config.whisper_model_size, device=self.config.device)
        except Exception as e:
            self.logger.warning(f"whisper tidak tersedia: {e}")
            self.whisper = None

        # moviepy (opsional)
        try:
            from moviepy import editor as mp
            self.mp = mp
        except Exception as e:
            # fallback: import gaya lama
            try:
                import moviepy.editor as mp
                self.mp = mp
            except Exception as e2:
                self.logger.warning(f"MoviePy tidak tersedia: {e} / {e2}")
                self.mp = None

        # pydub (opsional)
        try:
            from pydub import AudioSegment
            self.AudioSegment = AudioSegment
        except Exception as e:
            self.logger.warning(f"pydub tidak tersedia: {e}")
            self.AudioSegment = None

    def _ensure_media_ready(self):
        if not self.whisper:
            raise RuntimeError("Fitur media nonaktif: whisper belum tersedia.")
        if not self.AudioSegment and self.mp is None:
            # salah satu cukup; tapi untuk video kita perlu moviepy
            self.logger.warning("pydub tidak ada; hanya bisa memproses video -> audio via moviepy.")
        # imageio-ffmpeg sering dibutuhkan MoviePy
        if self.mp is None:
            raise RuntimeError("Fitur media nonaktif: MoviePy belum tersedia (install 'moviepy' + 'imageio-ffmpeg').")

    def extract_audio_from_video(self, video_path: str) -> str:
        """Extract audio from video file (butuh moviepy)"""
        if not self.mp:
            raise RuntimeError("MoviePy belum terpasang.")
        try:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
                video = self.mp.VideoFileClip(video_path)
                if video.audio is None:
                    raise RuntimeError("Video tidak memiliki audio track.")
                # gunakan writer audio default (butuh imageio-ffmpeg)
                video.audio.write_audiofile(temp_audio.name, logger=None)
                video.close()
                return temp_audio.name
        except Exception as e:
            self.logger.error(f"Error extracting audio from video {video_path}: {str(e)}")
            raise

    def convert_audio_to_wav(self, audio_path: str) -> str:
        """Convert any audio format to WAV (butuh pydub)"""
        if not self.AudioSegment:
            raise RuntimeError("pydub belum terpasang.")
        try:
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
                audio = self.AudioSegment.from_file(audio_path)
                audio.export(temp_audio.name, format='wav')
                return temp_audio.name
        except Exception as e:
            self.logger.error(f"Error converting audio {audio_path}: {str(e)}")
            raise

    def transcribe_audio(self, audio_path: str, original_file_path: str) -> str:
        """Transcribe audio using Whisper"""
        if not self.whisper:
            raise RuntimeError("whisper belum terpasang.")
        try:
            # pastikan WAV
            if not audio_path.endswith('.wav'):
                audio_path = self.convert_audio_to_wav(audio_path)

            result = self.whisper.transcribe(audio_path, verbose=False)
            transcription = ""
            for segment in result.get('segments', []):
                ts = f"[{self._format_timestamp(segment['start'])} -> {self._format_timestamp(segment['end'])}] "
                transcription += ts + segment.get('text', '') + "\n"

            # cleanup temp file (kalau convert)
            if audio_path != original_file_path and os.path.exists(audio_path):
                os.unlink(audio_path)

            return transcription.strip()
        except Exception as e:
            self.logger.error(f"Error transcribing audio {audio_path}: {str(e)}")
            # cleanup jika sempat buat temp
            if audio_path != original_file_path and os.path.exists(audio_path):
                try:
                    os.unlink(audio_path)
                except Exception:
                    pass
            raise

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        """Format seconds into HH:MM:SS"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        seconds = int(seconds % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


# ==========================
# Document Processor
# ==========================
class DocumentProcessor:
    """Handles document processing and text extraction"""

    def __init__(self, config: FileConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap
        )
        self.media_processor = MediaProcessor(config)

    def get_file_hash(self, file_path: str) -> str:
        """Generate SHA-256 hash of file"""
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    def process_pdf(self, file_path: str) -> str:
        """Process PDF file"""
        text = ""
        with open(file_path, 'rb') as file:
            pdf = pypdf.PdfReader(file)
            for page in pdf.pages:
                extracted = page.extract_text() or ""
                text += extracted + "\n"
        return text.strip()

    def process_docx(self, file_path: str) -> str:
        """Process Word document"""
        doc = Document(file_path)
        return "\n".join([paragraph.text for paragraph in doc.paragraphs]).strip()

    def process_pptx(self, file_path: str) -> str:
        """Process PowerPoint presentation"""
        prs = Presentation(file_path)
        lines = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text:
                    lines.append(shape.text)
        return "\n".join(lines).strip()

    def process_xlsx(self, file_path: str) -> str:
        """Process Excel file (ambil 50 baris pertama per sheet)"""
        df_texts = []
        xls = pd.ExcelFile(file_path)
        for sheet in xls.sheet_names:
            df = xls.parse(sheet).head(50)
            df_texts.append(f"# Sheet: {sheet}\n{df.to_csv(index=False)}")
        return "\n\n".join(df_texts).strip()

    def process_text(self, file_path: str) -> str:
        """Process text file"""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            return file.read()

    def process_csv(self, file_path: str) -> str:
        """Process CSV file (gabung baris)"""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            csv_reader = csv.reader(file)
            return "\n".join([",".join(row) for row in csv_reader])

    def process_json(self, file_path: str) -> str:
        """Process JSON file"""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            data = json.load(file)
            return json.dumps(data, indent=2, ensure_ascii=False)

    def process_html(self, file_path: str) -> str:
        """Process HTML file (text only)"""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            soup = BeautifulSoup(file, 'lxml')  # gunakan lxml jika tersedia
            return soup.get_text(separator="\n")

    def process_eml(self, file_path: str) -> str:
        """Process email file"""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            msg = email.message_from_file(file)
            return f"Subject: {msg.get('subject','')}\nFrom: {msg.get('from','')}\nTo: {msg.get('to','')}\n\n{msg.get_payload()}"

    def process_markdown(self, file_path: str) -> str:
        """Process Markdown file (biarkan plain text agar tidak jadi HTML)"""
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as file:
            return file.read()

    def process_media(self, file_path: str) -> str:
        """Process audio and video files → transkripsi text (opsional)"""
        file_ext = Path(file_path).suffix.lower()
        try:
            # Pastikan dependensi media siap
            self.media_processor._ensure_media_ready()

            # Video → extract audio → transcribe
            if file_ext in ['.mp4', '.avi', '.mov', '.mkv', '.webm']:
                audio_path = self.media_processor.extract_audio_from_video(file_path)
                return self.media_processor.transcribe_audio(audio_path, file_path)

            # Audio langsung → transcribe
            elif file_ext in ['.mp3', '.wav', '.m4a']:
                return self.media_processor.transcribe_audio(file_path, file_path)

            else:
                raise ValueError(f"Unsupported media format: {file_ext}")

        except Exception as e:
            self.logger.error(f"Error processing media file {file_path}: {str(e)}")
            raise

    def process_file(self, file_path: str) -> List[LangchainDocument]:
        """Process a file and return chunks"""
        file_ext = Path(file_path).suffix.lower()

        if file_ext not in self.config.supported_types:
            raise ValueError(f"Unsupported file type: {file_ext}")

        processors = {
            '.pdf': self.process_pdf,
            '.docx': self.process_docx,
            '.pptx': self.process_pptx,
            '.xlsx': self.process_xlsx,
            '.txt': self.process_text,
            '.csv': self.process_csv,
            '.json': self.process_json,
            '.html': self.process_html,
            '.eml': self.process_eml,
            '.md': self.process_markdown,
            '.mp3': self.process_media,
            '.wav': self.process_media,
            '.m4a': self.process_media,
            '.mp4': self.process_media,
            '.avi': self.process_media,
            '.mov': self.process_media,
            '.mkv': self.process_media,
            '.webm': self.process_media
        }

        processor = processors.get(file_ext)
        if not processor:
            raise ValueError(f"No processor found for {file_ext}")

        text = processor(file_path)
        file_hash = self.get_file_hash(file_path)

        chunks = self.text_splitter.split_text(text)
        return [
            LangchainDocument(
                page_content=chunk,
                metadata={
                    "source": file_path,
                    "file_type": file_ext,
                    "chunk_index": i,
                    "file_hash": file_hash,
                    "processed_date": datetime.now().isoformat(),
                    "is_media_file": file_ext in ['.mp3', '.wav', '.m4a', '.mp4', '.avi', '.mov', '.mkv', '.webm']
                }
            )
            for i, chunk in enumerate(chunks)
        ]


# ==========================
# RAG Pipeline
# ==========================
class RAGPipeline:
    """Main pipeline for RAG document processing"""

    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "enterprise_docs",
        config: Optional[FileConfig] = None
    ):
        self.config = config or FileConfig()
        self.processor = DocumentProcessor(self.config)
        self.db_manager = ChromaDBManager(persist_directory)
        self.collection_name = collection_name
        self.logger = logging.getLogger(__name__)

    def process_directory(self, directory_path: str, batch_size: int = 10):
        """Process all supported files in a directory with batching"""
        try:
            processed_files = []
            failed_files = []
            current_batch = []

            for root, _, files in os.walk(directory_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    if Path(file_path).suffix.lower() in self.config.supported_types:
                        try:
                            # Media → proses langsung (hindari batch, lebih berat)
                            if Path(file_path).suffix.lower() in ['.mp3', '.wav', '.m4a', '.mp4', '.avi', '.mov', '.mkv', '.webm']:
                                documents = self.processor.process_file(file_path)
                                self.db_manager.add_documents(self.collection_name, documents)
                                processed_files.append(file_path)
                                self.logger.info(f"Successfully processed media file {file_path}")
                            else:
                                current_batch.append(file_path)

                            # Process batch ketika mencapai batch_size
                            if len(current_batch) >= batch_size:
                                self._process_batch(current_batch, processed_files, failed_files)
                                current_batch = []

                        except Exception as e:
                            self.logger.error(f"Failed to process {file_path}: {str(e)}")
                            failed_files.append((file_path, str(e)))

            # Process sisa batch
            if current_batch:
                self._process_batch(current_batch, processed_files, failed_files)

            return {
                "processed_files": processed_files,
                "failed_files": failed_files,
                "total_processed": len(processed_files),
                "total_failed": len(failed_files)
            }
        except Exception as e:
            self.logger.error(f"Error processing directory {directory_path}: {str(e)}")
            raise

    def _process_batch(self, batch: List[str], processed_files: List[str], failed_files: List[tuple]):
        """Process a batch of files"""
        for file_path in batch:
            try:
                documents = self.processor.process_file(file_path)
                self.db_manager.add_documents(self.collection_name, documents)
                processed_files.append(file_path)
                self.logger.info(f"Successfully processed {file_path}")
            except Exception as e:
                self.logger.error(f"Failed to process {file_path}: {str(e)}")
                failed_files.append((file_path, str(e)))


# ==========================
# Logging util
# ==========================
def setup_logging(
    log_file: str = "rag_pipeline.log",
    log_level: int = logging.INFO,
    log_format: str = "%(asctime)s - %(levelname)s - %(message)s"
):
    """Setup logging configuration"""
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )


# ==========================
# Manual run
# ==========================
if __name__ == "__main__":
    setup_logging()

    # Custom configuration (ubah sesuai kebutuhan)
    config = FileConfig(
        chunk_size=1000,
        chunk_overlap=200,
        whisper_model_size="base"
    )

    pipeline = RAGPipeline(
        persist_directory="./chroma_db",
        collection_name="enterprise_docs",
        config=config
    )

    result = pipeline.process_directory("./documents", batch_size=10)
    print(f"Processing complete. Results: {result}")
