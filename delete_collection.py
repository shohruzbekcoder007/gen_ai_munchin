# -*- coding: utf-8 -*-
"""
Delete Collection from AstraDB
Complete removal to recreate with correct settings
"""

import os
from dotenv import load_dotenv
from astrapy import DataAPIClient

load_dotenv()

api_endpoint = os.getenv("ASTRA_DB_API_ENDPOINT")
token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
keyspace = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace")
collection_name = "project"  # Force delete 'project' collection

print("\n" + "="*70)
print("DELETE COLLECTION FROM ASTRADB")
print("="*70 + "\n")

print(f"[*] Collection to delete: {collection_name}")
print(f"[*] Keyspace: {keyspace}")
print(f"[*] Endpoint: {api_endpoint[:50]}...")

try:
    client = DataAPIClient(token)
    database = client.get_database(api_endpoint, keyspace=keyspace)

    # List collections before
    print(f"\n[*] Collections BEFORE deletion:")
    collections = list(database.list_collection_names())
    for c in collections:
        print(f"    - {c}")

    if collection_name not in collections:
        print(f"\n[!] Collection '{collection_name}' does not exist!")
        exit(0)

    # Delete collection
    print(f"\n[*] Deleting collection '{collection_name}'...")
    database.drop_collection(collection_name)
    print(f"[OK] Collection deleted successfully!")

    # List collections after
    print(f"\n[*] Collections AFTER deletion:")
    collections_after = list(database.list_collection_names())
    if collections_after:
        for c in collections_after:
            print(f"    - {c}")
    else:
        print(f"    (no collections)")

    print("\n" + "="*70)
    print("[SUCCESS] Collection deleted!")
    print("="*70)
    print(f"\nYou can now run: python upload_with_embeddings.py\n")

except Exception as e:
    print(f"\n[ERROR] {e}")
    import traceback
    traceback.print_exc()
