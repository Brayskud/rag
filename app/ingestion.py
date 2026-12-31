"""
ingestion.py - RAG document ingestion pipeline for the SolveSchools AI assistant.

Usage from another file (e.g. main.py):

    from ingestion import RAGIngestionPipeline

    pipeline = RAGIngestionPipeline(docs_path="docs", persist_directory="db/chroma_db")
    vectorstore = pipeline.build()          # builds fresh, or loads existing store
    retriever = pipeline.as_retriever(search_kwargs={"k": 4})

Admin operations (used by the admin panel through api.py):

    pipeline.list_documents()
    pipeline.save_and_embed(filename, data_bytes)
    pipeline.delete_document(relative_path)

You can also run it directly from the command line to (re)build the index:

    python ingestion.py
    python ingestion.py --rebuild
"""

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import threading
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
)
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_voyageai import VoyageAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Maps file extension -> (loader class, kwargs for that loader).
LOADER_REGISTRY = {
    ".txt": (TextLoader, {"autodetect_encoding": True}),
    ".pdf": (PyPDFLoader, {}),
    ".docx": (Docx2txtLoader, {}),
    ".md": (TextLoader, {"encoding": "utf-8"}),
}

MANIFEST_FILENAME = "ingestion_manifest.json"

# override=True: values in .env win over stale system environment variables.
load_dotenv(override=True)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


class RAGIngestionPipeline:
    """
    Loads documents, splits them into chunks, embeds them, and stores/retrieves
    them from a persistent Chroma vector store.
    """

    def __init__(
        self,
        docs_path: str = "../docs",
        persist_directory: str = "../db/chroma_db",
        embedding_model: str = "voyage-4",
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        file_extensions: Optional[List[str]] = None,
        batch_size: int = 100,
    ):
        if not os.getenv("VOYAGE_API_KEY"):
            raise EnvironmentError(
                "VOYAGE_API_KEY is not set. Add it to your .env file before running ingestion."
            )

        self.docs_path = docs_path
        self.persist_directory = persist_directory
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.batch_size = batch_size

        self.file_extensions = [ext.lower() for ext in (file_extensions or list(LOADER_REGISTRY))]
        unsupported = [ext for ext in self.file_extensions if ext not in LOADER_REGISTRY]
        if unsupported:
            raise ValueError(
                f"Unsupported file extension(s): {unsupported}. "
                f"Supported: {list(LOADER_REGISTRY)}"
            )

        self._embedding_model_name = embedding_model
        self._embeddings: Optional[VoyageAIEmbeddings] = None
        self._vectorstore: Optional[Chroma] = None

        # Serialises admin operations (upload / delete) so two requests
        # can't modify the docs folder and the manifest at the same time.
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    # Lazily-created embedding client
    # ------------------------------------------------------------------ #
    @property
    def embeddings(self) -> VoyageAIEmbeddings:
        if self._embeddings is None:
            self._embeddings = VoyageAIEmbeddings(model=self._embedding_model_name)
        return self._embeddings

    # ------------------------------------------------------------------ #
    # File discovery + change detection
    # ------------------------------------------------------------------ #
    def _discover_files(self) -> Dict[str, Path]:
        """Returns {relative_path: absolute_path} for every matching file on disk."""
        if not os.path.isdir(self.docs_path):
            raise FileNotFoundError(
                f"The directory '{self.docs_path}' does not exist. "
                "Create it and add your source files."
            )

        base = Path(self.docs_path)
        files: Dict[str, Path] = {}
        for ext in self.file_extensions:
            for path in base.rglob(f"*{ext}"):
                if path.is_file():
                    rel_path = str(path.relative_to(base)).replace(os.sep, "/")
                    files[rel_path] = path
        return files

    @staticmethod
    def _hash_file(path: Path) -> str:
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                hasher.update(block)
        return hasher.hexdigest()

    def _manifest_path(self) -> Path:
        return Path(self.persist_directory) / MANIFEST_FILENAME

    def _load_manifest(self) -> dict:
        """{relative_path: {"hash": ..., "chunk_ids": [...]}} from the last sync."""
        path = self._manifest_path()
        if not path.exists():
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            logger.warning("Could not read manifest at %s — treating as empty", path)
            return {}

    def _save_manifest(self, manifest: dict) -> None:
        path = self._manifest_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    def _load_single_file(self, path: Path) -> List[Document]:
        loader_cls, loader_kwargs = LOADER_REGISTRY[path.suffix.lower()]
        return loader_cls(str(path), **loader_kwargs).load()

    # ------------------------------------------------------------------ #
    # Split
    # ------------------------------------------------------------------ #
    def _split_documents(self, documents: List[Document]) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n\n", "\n\n", "\n \n", "\n", ". ", " ", ""],
        )
        sections = []
        for doc in documents:
            if str(doc.metadata.get("source", "")).lower().endswith(".md"):
                for part in re.split(r"(?m)^(?=## )", doc.page_content):
                    part = part.strip().removesuffix("---").strip()
                    if part:
                        sections.append(Document(page_content=part, metadata=dict(doc.metadata)))
            else:
                sections.append(doc)
        return splitter.split_documents(sections)
    # ------------------------------------------------------------------ #
    # Sync
    # ------------------------------------------------------------------ #
    def sync(self) -> Chroma:
        """
        Bring the vector store in line with what's currently in docs_path:
        new files are embedded, changed files are re-embedded, deleted files
        have their chunks removed, unchanged files are skipped.
        """
        with self._lock:
            Path(self.persist_directory).mkdir(parents=True, exist_ok=True)

            vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings,
                collection_metadata={"hnsw:space": "cosine"},
            )

            manifest = self._load_manifest()
            current_files = self._discover_files()

            if not current_files and not manifest:
                raise FileNotFoundError(
                    f"No files matching {self.file_extensions} were found in '{self.docs_path}'."
                )

            new_or_changed = []
            unchanged = 0
            for rel_path, abs_path in current_files.items():
                file_hash = self._hash_file(abs_path)
                record = manifest.get(rel_path)
                if record and record.get("hash") == file_hash:
                    unchanged += 1
                    continue
                new_or_changed.append((rel_path, abs_path, file_hash))

            deleted = [rel_path for rel_path in manifest if rel_path not in current_files]

            if not new_or_changed and not deleted:
                logger.info("No changes detected (%d file(s) unchanged). Nothing to do.", unchanged)
                self._vectorstore = vectorstore
                return vectorstore

            logger.info(
                "Sync: %d new/changed file(s), %d deleted file(s), %d unchanged",
                len(new_or_changed), len(deleted), unchanged,
            )

            ids_to_delete: List[str] = []
            for rel_path, _, _ in new_or_changed:
                old_record = manifest.get(rel_path)
                if old_record:
                    ids_to_delete.extend(old_record.get("chunk_ids", []))
            for rel_path in deleted:
                ids_to_delete.extend(manifest.get(rel_path, {}).get("chunk_ids", []))

            if ids_to_delete:
                logger.info("Removing %d stale chunk(s)", len(ids_to_delete))
                vectorstore.delete(ids=ids_to_delete)

            for rel_path, abs_path, file_hash in new_or_changed:
                try:
                    documents = self._load_single_file(abs_path)
                except Exception:
                    logger.exception("Failed to load '%s' — skipping", rel_path)
                    continue

                chunks = self._split_documents(documents)
                chunk_ids = [f"{rel_path}::{i}" for i in range(len(chunks))]

                for start in range(0, len(chunks), self.batch_size):
                    batch = chunks[start:start + self.batch_size]
                    batch_ids = chunk_ids[start:start + self.batch_size]
                    try:
                        vectorstore.add_documents(batch, ids=batch_ids)
                    except Exception as exc:
                        logger.exception("Failed to embed '%s'", rel_path)
                        raise RuntimeError(f"Embedding failed for '{rel_path}'") from exc

                manifest[rel_path] = {"hash": file_hash, "chunk_ids": chunk_ids}
                logger.info("Embedded '%s' (%d chunk(s))", rel_path, len(chunks))

            for rel_path in deleted:
                manifest.pop(rel_path, None)
                logger.info("Removed from index (file no longer exists): %s", rel_path)

            self._save_manifest(manifest)
            self._vectorstore = vectorstore
            logger.info("Sync complete.")
            return vectorstore

    def build(self, force_rebuild: bool = False) -> Chroma:
        """Build or update the vector store (first run embeds everything, later runs sync)."""
        if force_rebuild and os.path.exists(self.persist_directory):
            logger.info("force_rebuild=True: removing existing store at %s", self.persist_directory)
            shutil.rmtree(self.persist_directory)

        return self.sync()

    # ------------------------------------------------------------------ #
    # Admin operations (used by the admin panel)
    # ------------------------------------------------------------------ #
    def _safe_path(self, rel_path: str) -> Path:
        """Resolve rel_path inside docs_path; reject anything that escapes it."""
        base = Path(self.docs_path).resolve()
        target = (base / rel_path).resolve()
        if base not in target.parents:
            raise ValueError("Invalid file path")
        return target

    def list_documents(self) -> List[dict]:
        with self._lock:
            manifest = self._load_manifest()
            result = []
            for rel_path, abs_path in sorted(self._discover_files().items()):
                stat = abs_path.stat()
                record = manifest.get(rel_path)
                result.append({
                    "name": rel_path,
                    "size": stat.st_size,
                    "modified": int(stat.st_mtime),
                    "chunks": len(record.get("chunk_ids", [])) if record else 0,
                    "embedded": bool(record and record.get("hash") == self._hash_file(abs_path)),
                })
            return result

    def save_and_embed(self, filename: str, data: bytes) -> dict:
        name = re.sub(r"[^A-Za-z0-9._ -]", "_", Path(filename).name).strip()
        ext = Path(name).suffix.lower()
        if not name or ext not in self.file_extensions:
            raise ValueError(f"Unsupported file type. Allowed: {', '.join(self.file_extensions)}")
        if not data:
            raise ValueError("The uploaded file is empty.")

        with self._lock:
            target = self._safe_path(name)
            previous = target.read_bytes() if target.exists() else None
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

            try:
                self.sync()  # embeds only this new/changed file
                record = self._load_manifest().get(name)
                if not record or not record.get("chunk_ids"):
                    raise ValueError(
                        "No readable text was found in this file (is it a scanned PDF or image-only?)."
                    )
            except Exception:
                self._rollback_upload(name, target, previous)
                raise

            return {"name": name, "chunks": len(record["chunk_ids"]), "replaced": previous is not None}

    def _rollback_upload(self, name: str, target: Path, previous: Optional[bytes]) -> None:
        try:
            if previous is None:
                target.unlink(missing_ok=True)
                manifest = self._load_manifest()
                record = manifest.pop(name, None)
                if record and record.get("chunk_ids") and self._vectorstore is not None:
                    self._vectorstore.delete(ids=record["chunk_ids"])
                self._save_manifest(manifest)
            else:
                target.write_bytes(previous)
                self.sync()
        except Exception:
            logger.exception("Rollback failed for '%s'", name)

    def delete_document(self, rel_path: str) -> None:
        """Delete the embeddings first, then the original file."""
        with self._lock:
            target = self._safe_path(rel_path)
            key = str(target.relative_to(Path(self.docs_path).resolve())).replace(os.sep, "/")
            manifest = self._load_manifest()
            record = manifest.pop(key, None)

            if record is None and not target.exists():
                raise FileNotFoundError(rel_path)

            if record and record.get("chunk_ids"):
                self.vectorstore.delete(ids=record["chunk_ids"])
            self._save_manifest(manifest)
            if target.exists():
                target.unlink()

    # ------------------------------------------------------------------ #
    @property
    def vectorstore(self) -> Chroma:
        if self._vectorstore is None:
            raise RuntimeError("Vector store not built yet. Call .build() first.")
        return self._vectorstore

    def as_retriever(self, **kwargs):
        """Convenience passthrough so callers don't need to touch vectorstore directly."""
        return self.vectorstore.as_retriever(**kwargs)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG vector store.")
    parser.add_argument("--docs-path", default="docs")
    parser.add_argument("--persist-directory", default="db/chroma_db")
    parser.add_argument(
        "--rebuild", action="store_true",
        help="Wipe the store and re-embed everything from scratch",
    )
    args = parser.parse_args()

    pipeline = RAGIngestionPipeline(
        docs_path=args.docs_path,
        persist_directory=args.persist_directory,
    )
    pipeline.build(force_rebuild=args.rebuild)


if __name__ == "__main__":
    _cli()