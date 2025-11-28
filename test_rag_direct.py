# -*- coding: utf-8 -*-
"""
Direct RAG System Test - No Cache
Test AstraDB connection and query
"""

import os
import sys
from dotenv import load_dotenv

# Force reload environment
load_dotenv(override=True)

print("\n" + "="*70)
print("DIRECT RAG SYSTEM TEST")
print("="*70 + "\n")

# Show current config
print("[CONFIG]")
print(f"  EMBEDDING_MODEL: {os.getenv('EMBEDDING_MODEL')}")
print(f"  COLLECTION_NAME: {os.getenv('COLLECTION_NAME')}")
print(f"  ASTRA_DB_KEYSPACE: {os.getenv('ASTRA_DB_KEYSPACE')}")
print(f"  API_ENDPOINT: {os.getenv('ASTRA_DB_API_ENDPOINT')[:50]}...")
print("\n" + "-"*70 + "\n")

try:
    print("[*] Importing RAGSystem...")
    from main import RAGSystem

    print("[*] Initializing RAGSystem...")
    rag = RAGSystem()

    print("\n[OK] RAG System initialized successfully!")

    # Check vectorstore
    if rag.vectorstore:
        print("[OK] Vectorstore connected!")
    else:
        print("[ERROR] Vectorstore is None!")
        sys.exit(1)

    # Get stats
    print("\n[*] Getting collection stats...")
    stats = rag.get_collection_stats()
    print(f"[STATS] {stats}")

    # Test query
    print("\n" + "="*70)
    print("TESTING QUERY")
    print("="*70 + "\n")

    test_question = "What information is available?"
    print(f"[Q] {test_question}")
    print("\n[*] Querying...")

    result = rag.query(test_question, top_k=3, return_sources=True)

    if result['success']:
        print(f"\n[OK] Query successful!")
        print(f"\n[ANSWER]")
        print(result['answer'])

        if 'sources' in result:
            print(f"\n[SOURCES] Found {result['sources_count']} source(s)")
            for i, source in enumerate(result['sources'], 1):
                print(f"\n  Source {i}:")
                print(f"    Content: {source['content'][:100]}...")
                print(f"    Metadata: {source['metadata']}")
    else:
        print(f"\n[ERROR] Query failed: {result['error']}")

    print("\n" + "="*70)
    print("[SUCCESS] Test completed!")
    print("="*70 + "\n")

except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
