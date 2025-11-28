# -*- coding: utf-8 -*-
"""
Check Vector Dimension in AstraDB
"""

import os
from dotenv import load_dotenv
from astrapy import DataAPIClient

load_dotenv()

api_endpoint = os.getenv("ASTRA_DB_API_ENDPOINT")
token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
keyspace = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace")

print("\n" + "="*70)
print("VECTOR DIMENSION CHECK")
print("="*70 + "\n")

try:
    client = DataAPIClient(token)
    database = client.get_database(api_endpoint, keyspace=keyspace)
    collection = database.get_collection("project")

    # Get one document
    doc = collection.find_one({})

    if doc:
        print("[OK] Found document")
        print(f"\n[DOCUMENT FIELDS]")
        for key in doc.keys():
            if key == '$vector':
                vector_len = len(doc[key]) if isinstance(doc[key], list) else 'N/A'
                print(f"  - {key}: VECTOR with {vector_len} dimensions")
            else:
                value_preview = str(doc[key])[:80] if len(str(doc[key])) > 80 else str(doc[key])
                print(f"  - {key}: {value_preview}")

        # Check specific vector dimension
        if '$vector' in doc:
            actual_dim = len(doc['$vector'])
            expected_dim = 3072
            print(f"\n[DIMENSION CHECK]")
            print(f"  Expected: {expected_dim}")
            print(f"  Actual: {actual_dim}")

            if actual_dim == expected_dim:
                print(f"  Status: [OK] MATCH!")
            else:
                print(f"  Status: [ERROR] MISMATCH!")
                print(f"\n[ACTION REQUIRED]")
                print(f"  The collection has vectors with {actual_dim} dimensions")
                print(f"  but your embedding model produces {expected_dim} dimensions.")
                print(f"\n  Options:")
                print(f"  1. Change EMBEDDING_MODEL to match {actual_dim} dimensions")
                print(f"  2. Delete and recreate the collection")
    else:
        print("[ERROR] No documents found")

    print("\n" + "="*70 + "\n")

except Exception as e:
    print(f"\n[ERROR] {e}\n")
