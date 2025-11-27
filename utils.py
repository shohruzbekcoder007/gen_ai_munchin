# -*- coding: utf-8 -*-
"""
Utility Functions
Helper functions for RAG system
"""
import os
import logging
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
import hashlib


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """Setup logging system"""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    handlers = [logging.StreamHandler()]

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding='utf-8'))

    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=log_format,
        handlers=handlers
    )

    return logging.getLogger(__name__)


def get_file_hash(file_path: str) -> str:
    """Generate MD5 hash for a file"""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def get_file_type(file_path: str) -> str:
    """Get file extension"""
    return Path(file_path).suffix.lower()


def format_file_size(size_bytes: int) -> str:
    """Convert bytes to human readable format"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def get_timestamp() -> str:
    """Get current timestamp"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def validate_file(file_path: str, allowed_extensions: List[str] = None) -> Dict[str, Any]:
    """Validate file and return information"""
    path = Path(file_path)

    if not path.exists():
        return {"valid": False, "error": "File not found"}

    if not path.is_file():
        return {"valid": False, "error": "Not a file"}

    file_ext = path.suffix.lower()
    if allowed_extensions and file_ext not in allowed_extensions:
        return {
            "valid": False,
            "error": f"File type not supported. Allowed: {', '.join(allowed_extensions)}"
        }

    file_size = path.stat().st_size

    return {
        "valid": True,
        "name": path.name,
        "extension": file_ext,
        "size": file_size,
        "size_formatted": format_file_size(file_size),
        "path": str(path.absolute()),
        "hash": get_file_hash(file_path)
    }


def clean_text(text: str) -> str:
    """Clean and normalize text"""
    # Remove extra whitespace
    text = " ".join(text.split())

    # Clean special characters
    text = text.replace('\x00', '')
    text = text.replace('\r\n', '\n')

    return text.strip()


def create_chunk_metadata(
    doc_name: str,
    chunk_index: int,
    total_chunks: int,
    source_page: int = None
) -> Dict[str, Any]:
    """Create metadata for chunk"""
    metadata = {
        "document_name": doc_name,
        "chunk_index": chunk_index,
        "total_chunks": total_chunks,
        "timestamp": get_timestamp(),
    }

    if source_page is not None:
        metadata["page"] = source_page

    return metadata


def format_retrieval_results(results: List[Dict[str, Any]]) -> str:
    """Format retrieval results"""
    if not results:
        return "No results found."

    formatted = []
    for i, result in enumerate(results, 1):
        content = result.get("content", "")
        metadata = result.get("metadata", {})
        score = result.get("score", 0.0)

        formatted.append(f"\n--- Result {i} ---")
        formatted.append(f"Document: {metadata.get('document_name', 'Unknown')}")
        formatted.append(f"Chunk: {metadata.get('chunk_index', '?')}/{metadata.get('total_chunks', '?')}")
        if "page" in metadata:
            formatted.append(f"Page: {metadata['page']}")
        formatted.append(f"Similarity: {score:.4f}")
        formatted.append(f"\nText:\n{content[:200]}...")

    return "\n".join(formatted)


def handle_errors(default_return=None):
    """Decorator for error handling"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger = logging.getLogger(__name__)
                logger.error(f"Error in {func.__name__}: {str(e)}")
                return default_return
        return wrapper
    return decorator


def print_progress_bar(iteration, total, prefix='', suffix='', length=50, fill='#'):
    """
    Terminal progress bar
    """
    percent = f"{100 * (iteration / float(total)):.1f}"
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    print(f'\r{prefix} |{bar}| {percent}% {suffix}', end='\r')
    if iteration == total:
        print()


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """Truncate text"""
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def calculate_document_stats(text: str) -> Dict[str, int]:
    """Calculate document statistics"""
    words = text.split()
    return {
        "characters": len(text),
        "words": len(words),
        "lines": text.count('\n') + 1,
        "paragraphs": len([p for p in text.split('\n\n') if p.strip()])
    }


if __name__ == "__main__":
    # Testing
    logger = setup_logging()
    logger.info("Utils module tested")

    # Test text
    test_text = "This   is   a   test   text   with   extra   spaces."
    cleaned = clean_text(test_text)
    print(f"Original: '{test_text}'")
    print(f"Cleaned: '{cleaned}'")

    # Test stats
    stats = calculate_document_stats("Hello world.\nThis is a test.\n\nNew paragraph.")
    print(f"Stats: {stats}")
