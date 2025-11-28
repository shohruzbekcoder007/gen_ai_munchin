# -*- coding: utf-8 -*-
"""
Upload Documents to AstraDB with Vector Embeddings
Clean collection and upload with proper embeddings
"""

import os
from dotenv import load_dotenv
from pathlib import Path

# Load environment
load_dotenv(override=True)

print("\n" + "="*70)
print("ASTRADB UPLOAD WITH EMBEDDINGS")
print("="*70 + "\n")

# Configuration
from main import RAGSystem

# File to upload
file_path = "data/documents/covid_data_rag_v2.txt"

print(f"[CONFIG]")
print(f"  File: {file_path}")
print(f"  Collection: {os.getenv('COLLECTION_NAME')}")
print(f"  Embedding Model: {os.getenv('EMBEDDING_MODEL')}")
print(f"  Chunk Size: {os.getenv('CHUNK_SIZE')}")
print(f"\n" + "-"*70 + "\n")

# Check if file exists
if not os.path.exists(file_path):
    print(f"[ERROR] File not found: {file_path}")
    print("\nAvailable files in data/documents:")
    docs_dir = Path("data/documents")
    if docs_dir.exists():
        for f in docs_dir.iterdir():
            print(f"  - {f.name}")
    exit(1)

try:
    print("[1/4] Initializing RAG System...")
    rag = RAGSystem()

    if not rag.vectorstore:
        print("[ERROR] Failed to connect to AstraDB!")
        exit(1)

    print("[OK] Connected to AstraDB\n")

    # Step 2: Clear collection
    print("[2/4] Clearing existing collection...")
    try:
        result = rag.delete_collection()
        if result.get('success'):
            print("[OK] Collection cleared")
        else:
            print(f"[!] Clear warning: {result.get('error', 'Unknown')}")
    except Exception as e:
        print(f"[!] Clear warning: {e}")

    # Reinitialize to recreate collection
    print("\n[*] Reinitializing RAG system...")
    rag = RAGSystem()
    print("[OK] RAG system reinitialized\n")

    # Step 3: Load document
    print(f"[3/4] Loading and processing document...")
    print(f"  Reading: {file_path}")

    result = rag.load_document(file_path)

    if result['success']:
        print(f"\n[OK] Document loaded successfully!")
        print(f"\n[STATISTICS]")
        print(f"  File: {result['file_name']}")
        print(f"  Size: {result['file_size']}")
        print(f"  Chunks created: {result['chunks_created']}")
        print(f"  Words: {result['statistics']['words']}")
        print(f"  Characters: {result['statistics']['characters']}")
    else:
        print(f"\n[ERROR] Failed to load document: {result['error']}")
        exit(1)

    # Step 4: Test query
    print(f"\n[4/4] Testing query...")
    test_question = "What is this data about?"

    query_result = rag.query(test_question, top_k=3, return_sources=True)

    if query_result['success']:
        print(f"\n[OK] Query successful!")
        print(f"\n[TEST QUESTION] {test_question}")
        print(f"\n[ANSWER]")
        print(query_result['answer'])

        if 'sources' in query_result:
            print(f"\n[SOURCES] Found {query_result['sources_count']} source(s)")
            for i, source in enumerate(query_result['sources'][:2], 1):
                print(f"\n  Source {i}:")
                print(f"    {source['content'][:150]}...")
    else:
        print(f"\n[ERROR] Query failed: {query_result['error']}")

    print("\n" + "="*70)
    print("[SUCCESS] Upload completed!")
    print("="*70)
    print("\nYou can now use the chatbot with the uploaded data.")
    print(f"Run: streamlit run chat.py\n")

except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
    exit(1)
