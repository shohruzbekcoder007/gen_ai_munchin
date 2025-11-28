# -*- coding: utf-8 -*-
"""
Configuration file - all settings
RAG System Configuration
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file
load_dotenv()

# Base directory
BASE_DIR = Path(__file__).parent

# OpenAI Settings
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-ada-002")
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))

# AstraDB Settings
ASTRA_DB_API_ENDPOINT = os.getenv("ASTRA_DB_API_ENDPOINT", "")
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN", "")
ASTRA_DB_KEYSPACE = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "rag_documents")

# Document Processing Settings
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# Retrieval Settings
TOP_K = int(os.getenv("TOP_K", "3"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "2000"))

# Server Configuration
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
DEBUG = os.getenv("DEBUG", "True").lower() == "true"

# Data Paths
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
DOCUMENTS_DIR = Path(os.getenv("DOCUMENTS_DIR", "./data/documents"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./data/uploads"))

# Security
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-key-change-in-production")

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = os.getenv("LOG_FILE", "./logs/app.log")


def create_directories():
    """Create necessary directories"""
    directories = [
        DATA_DIR,
        DOCUMENTS_DIR,
        UPLOAD_DIR,
        Path(LOG_FILE).parent
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"[OK] Directory created or exists: {directory}")


def validate_config():
    """Validate configuration settings"""
    errors = []

    if not OPENAI_API_KEY:
        errors.append("OPENAI_API_KEY not set. Create .env file and add your API key.")

    if not ASTRA_DB_API_ENDPOINT:
        errors.append("ASTRA_DB_API_ENDPOINT not set. Add your AstraDB API endpoint to .env file.")

    if not ASTRA_DB_APPLICATION_TOKEN:
        errors.append("ASTRA_DB_APPLICATION_TOKEN not set. Add your AstraDB token to .env file.")

    if CHUNK_SIZE < 100:
        errors.append(f"CHUNK_SIZE too small: {CHUNK_SIZE}. Minimum should be 100.")

    if CHUNK_OVERLAP >= CHUNK_SIZE:
        errors.append(f"CHUNK_OVERLAP ({CHUNK_OVERLAP}) must be less than CHUNK_SIZE ({CHUNK_SIZE}).")

    if errors:
        print("[WARNING] Configuration errors:")
        for error in errors:
            print(f"  - {error}")
        return False

    print("[OK] Configuration is valid")
    return True


def print_config():
    """Display current configuration"""
    print("\n" + "="*50)
    print("RAG SYSTEM CONFIGURATION")
    print("="*50)
    print(f"OpenAI Model: {OPENAI_MODEL}")
    print(f"Embedding Model: {EMBEDDING_MODEL}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Chunk Size: {CHUNK_SIZE}")
    print(f"Chunk Overlap: {CHUNK_OVERLAP}")
    print(f"Top K Results: {TOP_K}")
    print(f"AstraDB Endpoint: {ASTRA_DB_API_ENDPOINT[:30]}..." if ASTRA_DB_API_ENDPOINT else "Not set")
    print(f"AstraDB Keyspace: {ASTRA_DB_KEYSPACE}")
    print(f"Collection Name: {COLLECTION_NAME}")
    print(f"Server: {HOST}:{PORT}")
    print(f"Debug Mode: {DEBUG}")
    print("="*50 + "\n")


if __name__ == "__main__":
    create_directories()
    validate_config()
    print_config()
