import hashlib
import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import psycopg
from langchain_community.document_compressors import FlashrankRerank
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_postgres.vectorstores import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever
except ImportError:
    from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever

from app.config import DATABASE_URL, SMALL_DOC_CHAR_LIMIT
from app.memory.stm import get_pool
from app.rag.embeddings import embeddings
from app.rag.loaders import load_file

logger = logging.getLogger(__name__)


def get_pg_connection_url(url: str = DATABASE_URL) -> str:
    """Format standard PostgreSQL connection string for SQLAlchemy/psycopg."""
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


# Lazy PGVector vector store for RAG knowledge base
_vectorstore: Optional[PGVector] = None


def get_vectorstore() -> PGVector:
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = PGVector(
            embeddings=embeddings,
            collection_name="rag_knowledge_base",
            connection=get_pg_connection_url(),
            use_jsonb=True,
        )
    return _vectorstore

# Text splitter & lazy cross-encoder reranker
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
_reranker = None


def get_reranker() -> FlashrankRerank:
    global _reranker
    if _reranker is None:
        _reranker = FlashrankRerank(top_n=6)
    return _reranker


class HybridRAG:
    """Hybrid RAG with small-document direct fast-path, lazy per-thread LRU/TTL caching,
    SHA-256 upload deduplication, and cached BM25 + PGVector + FlashRank retrieval for large docs.
    """

    def __init__(self, max_cached_threads: int = 128, cache_ttl_seconds: float = 300.0):
        self._vectorstore = None
        self.max_cached_threads = max_cached_threads
        self.cache_ttl_seconds = cache_ttl_seconds
        # OrderedDict[thread_id, (timestamp, chunks, files)]
        self._cache: OrderedDict[str, Tuple[float, List[Document], List[str]]] = OrderedDict()
        # Cached BM25 retrievers keyed by thread_id
        self._bm25_cache: Dict[str, BM25Retriever] = {}
        # Backwards-compatible properties populated lazily
        self.thread_chunks: Dict[str, List[Document]] = {}
        self.thread_files: Dict[str, List[str]] = {}

    @property
    def vectorstore(self):
        if self._vectorstore is None:
            self._vectorstore = get_vectorstore()
        return self._vectorstore

    @vectorstore.setter
    def vectorstore(self, value):
        self._vectorstore = value

    def _evict_if_needed(self) -> None:
        while len(self._cache) > self.max_cached_threads:
            old_tid, _ = self._cache.popitem(last=False)
            self._bm25_cache.pop(old_tid, None)
            self.thread_chunks.pop(old_tid, None)
            self.thread_files.pop(old_tid, None)

    def _load_thread_from_db(self, thread_id: str) -> Tuple[List[Document], List[str]]:
        """Lazily load chunks and filenames for a single thread from PGVector."""
        tid = str(thread_id)
        chunks: List[Document] = []
        files: List[str] = []
        try:
            with get_pool().connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT e.document, e.cmetadata
                        FROM langchain_pg_embedding e
                        JOIN langchain_pg_collection c ON e.collection_id = c.uuid
                        WHERE c.name = 'rag_knowledge_base'
                          AND e.cmetadata->>'thread_id' = %s
                        ORDER BY
                            COALESCE((e.cmetadata->>'chunk_index')::int, 0) ASC,
                            e.id ASC
                        """,
                        (tid,),
                    )
                    for row in cur.fetchall():
                        if isinstance(row, dict):
                            doc_text, meta = row.get("document", ""), row.get("cmetadata")
                        else:
                            doc_text, meta = row
                        meta = meta or {}
                        chunks.append(Document(page_content=doc_text, metadata=meta))
                        fname = meta.get("filename")
                        if fname and fname not in files:
                            files.append(fname)
        except Exception as exc:
            logger.warning("Could not load thread %s documents from PGVector: %s", tid, exc)
        return chunks, files

    def _get_thread_state(self, thread_id: str) -> Tuple[List[Document], List[str]]:
        """Return (chunks, files) for a thread using a bounded TTL cache."""
        tid = str(thread_id)
        now = time.monotonic()
        entry = self._cache.get(tid)
        if entry is not None:
            ts, chunks, files = entry
            if now - ts <= self.cache_ttl_seconds:
                self._cache.move_to_end(tid)
                return chunks, files

        chunks, files = self._load_thread_from_db(tid)
        self._cache[tid] = (now, chunks, files)
        self._cache.move_to_end(tid)
        self.thread_chunks[tid] = chunks
        self.thread_files[tid] = files
        self._bm25_cache.pop(tid, None)
        self._evict_if_needed()
        return chunks, files

    def _invalidate_thread_cache(self, thread_id: str) -> None:
        tid = str(thread_id)
        self._cache.pop(tid, None)
        self._bm25_cache.pop(tid, None)
        self.thread_chunks.pop(tid, None)
        self.thread_files.pop(tid, None)

    def _delete_filename_in_thread(self, thread_id: str, filename: str) -> None:
        """Delete previous chunks for a filename in a thread when re-uploaded with updated content."""
        try:
            with get_pool().connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        DELETE FROM langchain_pg_embedding e
                        USING langchain_pg_collection c
                        WHERE e.collection_id = c.uuid
                          AND c.name = 'rag_knowledge_base'
                          AND e.cmetadata->>'thread_id' = %s
                          AND e.cmetadata->>'filename' = %s
                        """,
                        (str(thread_id), filename),
                    )
        except Exception as exc:
            logger.warning("Error replacing old chunks for %s in thread %s: %s", filename, thread_id, exc)

    def ingest_documents(
        self,
        file_paths: Optional[List[str]] = None,
        documents: Optional[List[Document]] = None,
        thread_id: Optional[str] = None,
    ) -> Dict[str, object]:
        """Split documents into chunks, deduplicate by SHA-256 hash, and index into PGVector."""
        raw_documents: List[Document] = []
        saved_filenames: List[str] = []

        if documents:
            raw_documents.extend(documents)
            for doc in documents:
                fname = doc.metadata.get("filename") or doc.metadata.get("source") or "unknown"
                if fname not in saved_filenames:
                    saved_filenames.append(fname)

        if file_paths:
            for file_path in file_paths:
                loaded = load_file(file_path, thread_id=thread_id)
                raw_documents.extend(loaded)
                name = Path(file_path).name
                if name not in saved_filenames:
                    saved_filenames.append(name)

        if not raw_documents:
            return {"chunks": 0, "files": [], "deduplicated": False}

        # Ensure every doc has a deterministic content_hash and thread_id
        for doc in raw_documents:
            if thread_id and not doc.metadata.get("thread_id"):
                doc.metadata["thread_id"] = str(thread_id)
            if not doc.metadata.get("content_hash"):
                doc.metadata["content_hash"] = hashlib.sha256(
                    (doc.page_content or "").encode("utf-8")
                ).hexdigest()

        deduplicated = False
        docs_to_index = raw_documents
        if thread_id:
            existing_chunks, _ = self._get_thread_state(thread_id)
            existing_hashes = {
                c.metadata.get("content_hash")
                for c in existing_chunks
                if c.metadata.get("content_hash")
            }
            existing_by_file: Dict[str, set] = {}
            for c in existing_chunks:
                fn = c.metadata.get("filename")
                if fn:
                    existing_by_file.setdefault(fn, set()).add(c.metadata.get("content_hash"))

            filtered_docs: List[Document] = []
            replaced_files: set[str] = set()
            for doc in raw_documents:
                doc_hash = doc.metadata.get("content_hash")
                fname = doc.metadata.get("filename") or doc.metadata.get("source") or "unknown"
                if doc_hash and doc_hash in existing_hashes:
                    deduplicated = True
                    continue
                if fname in existing_by_file and fname not in replaced_files:
                    self._delete_filename_in_thread(thread_id, fname)
                    replaced_files.add(fname)
                filtered_docs.append(doc)
            docs_to_index = filtered_docs

        if not docs_to_index:
            return {"chunks": 0, "files": saved_filenames, "deduplicated": deduplicated}

        chunks = text_splitter.split_documents(docs_to_index)
        for idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = idx

        self.vectorstore.add_documents(chunks)

        if thread_id:
            tid = str(thread_id)
            existing_chunks, existing_files = self._get_thread_state(tid)
            # Filter out replaced files if any were replaced
            new_file_hashes = {
                c.metadata.get("filename"): c.metadata.get("content_hash")
                for c in chunks
                if c.metadata.get("filename")
            }
            kept_chunks = [
                c for c in existing_chunks
                if c.metadata.get("filename") not in new_file_hashes
                or c.metadata.get("content_hash") == new_file_hashes.get(c.metadata.get("filename"))
            ]
            updated_chunks = kept_chunks + chunks
            updated_files = list(existing_files)
            for name in saved_filenames:
                if name not in updated_files:
                    updated_files.append(name)

            self._cache[tid] = (time.monotonic(), updated_chunks, updated_files)
            self._cache.move_to_end(tid)
            self.thread_chunks[tid] = updated_chunks
            self.thread_files[tid] = updated_files
            self._bm25_cache.pop(tid, None)
            self._evict_if_needed()

        return {"chunks": len(chunks), "files": saved_filenames, "deduplicated": deduplicated}

    def get_thread_files(self, thread_id: str) -> List[str]:
        """Return the names of files uploaded to a specific chat thread."""
        if not thread_id:
            return []
        _, files = self._get_thread_state(thread_id)
        return list(files)

    def get_small_thread_context(
        self,
        thread_id: str,
        max_chars: int = SMALL_DOC_CHAR_LIMIT,
    ) -> Optional[str]:
        """If the thread's documents fit within max_chars, return the full ordered text
        directly without embedding or reranking latency."""
        if not thread_id:
            return None
        chunks, _ = self._get_thread_state(thread_id)
        if not chunks:
            return None
        total_chars = sum(len(c.page_content or "") for c in chunks)
        if total_chars > max_chars:
            return None

        by_file: Dict[str, List[Document]] = {}
        for c in chunks:
            fname = c.metadata.get("filename") or c.metadata.get("source") or "Document"
            by_file.setdefault(fname, []).append(c)

        sections: List[str] = []
        for fname, file_chunks in by_file.items():
            ordered = sorted(file_chunks, key=lambda d: d.metadata.get("chunk_index", 0))
            merged = self._merge_overlapping_chunks([d.page_content for d in ordered])
            sections.append(f"--- Document: {fname} ---\n{merged}")
        return "\n\n".join(sections)

    @staticmethod
    def _merge_overlapping_chunks(texts: List[str]) -> str:
        """Merge consecutive chunks while removing overlapping boundary text."""
        if not texts:
            return ""
        merged = texts[0]
        for nxt in texts[1:]:
            if not nxt:
                continue
            overlap = 0
            max_check = min(len(merged), len(nxt), 250)
            for size in range(max_check, 20, -1):
                if merged.endswith(nxt[:size]):
                    overlap = size
                    break
            if overlap:
                merged += nxt[overlap:]
            else:
                merged += "\n" + nxt
        return merged

    def delete_thread_documents(self, thread_id: str) -> None:
        """Purge indexed chunks and documents for a thread from PGVector and cache."""
        tid = str(thread_id)
        self._invalidate_thread_cache(tid)
        try:
            with get_pool().connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        DELETE FROM langchain_pg_embedding e
                        USING langchain_pg_collection c
                        WHERE e.collection_id = c.uuid
                          AND c.name = 'rag_knowledge_base'
                          AND e.cmetadata->>'thread_id' = %s
                        """,
                        (tid,),
                    )
        except Exception as exc:
            logger.error("Error deleting documents from PGVector for thread %s: %s", thread_id, exc)

    def _get_bm25_retriever(self, thread_id: str, chunks: List[Document]) -> BM25Retriever:
        tid = str(thread_id)
        retriever = self._bm25_cache.get(tid)
        if retriever is None:
            retriever = BM25Retriever.from_documents(chunks)
            retriever.k = 10
            self._bm25_cache[tid] = retriever
        return retriever

    def _create_hybrid_retriever(self, chunks: List[Document], thread_id: str):
        """Combine cached BM25 keyword matching with PGVector dense search, then rerank."""
        sparse_retriever = self._get_bm25_retriever(thread_id, chunks)
        dense_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": 10, "filter": {"thread_id": str(thread_id)}}
        )
        hybrid_ensemble = EnsembleRetriever(
            retrievers=[sparse_retriever, dense_retriever],
            weights=[0.5, 0.5],
        )
        return ContextualCompressionRetriever(
            base_compressor=get_reranker(),
            base_retriever=hybrid_ensemble,
        )

    def query(self, query_text: str, thread_id: Optional[str] = None) -> str:
        """Search documents strictly scoped to this thread's uploaded files.
        Small documents (<= SMALL_DOC_CHAR_LIMIT) bypass embedding/rerank for <50ms full coverage."""
        if not thread_id:
            return "No documents available in knowledge base for this chat yet. Please upload files first."

        chunks, _ = self._get_thread_state(thread_id)
        if not chunks:
            return "No documents available in knowledge base for this chat yet. Please upload files first."

        # Fast path for small documents (e.g. 1-3 page resumes)
        small_ctx = self.get_small_thread_context(thread_id)
        if small_ctx is not None:
            return small_ctx

        retriever = self._create_hybrid_retriever(chunks, thread_id)
        try:
            matched_docs = retriever.invoke(query_text)
        except Exception:
            matched_docs = self.vectorstore.similarity_search(
                query_text, k=6, filter={"thread_id": str(thread_id)}
            )

        if not matched_docs:
            return "No relevant information found in the attached documents for this chat."

        formatted_passages = [
            f"--- Document Source {i}: {doc.metadata.get('filename', 'Unknown')} ---\n{doc.page_content}"
            for i, doc in enumerate(matched_docs, start=1)
        ]
        return "\n\n".join(formatted_passages)


# Global singleton instance used across the app
rag_system = HybridRAG()
