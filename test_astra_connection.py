# -*- coding: utf-8 -*-
"""
AstraDB Connection Test Script
Check all collections and their contents
"""

import os
from dotenv import load_dotenv
from astrapy import DataAPIClient
from astrapy.constants import VectorMetric
from astrapy.ids import UUID
import json

# Load environment variables
load_dotenv()

def test_astra_connection():
    """Test AstraDB connection and explore collections"""

    print("\n" + "="*70)
    print("ASTRA DB CONNECTION TEST")
    print("="*70 + "\n")

    # Get credentials from .env
    api_endpoint = os.getenv("ASTRA_DB_API_ENDPOINT")
    token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
    keyspace = os.getenv("ASTRA_DB_KEYSPACE", "default_keyspace")

    print(f"[*] API Endpoint: {api_endpoint}")
    print(f"[*] Token: {token[:20]}..." if token else "[X] Token not found")
    print(f"[*] Keyspace: {keyspace or '(empty/default)'}")
    print("\n" + "-"*70 + "\n")

    if not api_endpoint or not token:
        print("[ERROR] Missing API endpoint or token in .env file!")
        return

    try:
        # Initialize the client
        print("[*] Connecting to AstraDB...")
        client = DataAPIClient(token)

        # Get database (keyspace is set separately if needed)
        if keyspace:
            database = client.get_database(api_endpoint, keyspace=keyspace)
        else:
            database = client.get_database(api_endpoint)

        print("[OK] Successfully connected to AstraDB!\n")

        # List all collections
        print("LISTING ALL COLLECTIONS:")
        print("-"*70)

        collections = list(database.list_collection_names())

        if not collections:
            print("[!] No collections found in this database/keyspace.")
            print("\nTIPS:")
            print("   1. Check if keyspace name is correct")
            print("   2. Create a collection first in AstraDB Console")
            print("   3. Try different keyspace/namespace\n")
            return

        print(f"Found {len(collections)} collection(s):\n")

        for idx, coll_name in enumerate(collections, 1):
            print(f"{idx}. [{coll_name}]")

        print("\n" + "="*70 + "\n")

        # Check each collection
        for coll_name in collections:
            print(f"EXPLORING COLLECTION: '{coll_name}'")
            print("-"*70)

            try:
                collection = database.get_collection(coll_name)

                # Get collection info
                print("[*] Getting collection info...")
                try:
                    # Try to get collection definition
                    collections_info = list(database.list_collections())
                    for coll_info in collections_info:
                        if coll_info.name == coll_name:
                            print(f"[INFO] Collection settings:")
                            print(f"   - Dimension: {coll_info.options.vector.dimension if coll_info.options.vector else 'N/A'}")
                            print(f"   - Metric: {coll_info.options.vector.metric if coll_info.options.vector else 'N/A'}")
                            break
                except Exception as e:
                    print(f"[!] Could not get collection info: {e}")

                # Try to count documents (may not be supported)
                print("[*] Attempting to count documents...")

                # Get some sample documents
                sample_docs = list(collection.find(limit=5))

                print(f"[OK] Found {len(sample_docs)} sample document(s)")

                if sample_docs:
                    print("\nSAMPLE DOCUMENTS:")
                    for i, doc in enumerate(sample_docs, 1):
                        print(f"\n   Document #{i}:")
                        print(f"   ID: {doc.get('_id', 'N/A')}")

                        # Show all fields except vector
                        for key, value in doc.items():
                            if key == '$vector':
                                vector_len = len(value) if isinstance(value, list) else 'N/A'
                                print(f"   - {key}: [vector with {vector_len} dimensions]")
                            elif key == 'content' or key == 'text':
                                # Show truncated content
                                content_preview = str(value)[:150] + "..." if len(str(value)) > 150 else str(value)
                                print(f"   - {key}: {content_preview}")
                            else:
                                print(f"   - {key}: {value}")
                else:
                    print("\n[!] Collection exists but is EMPTY!")

            except Exception as e:
                print(f"[ERROR] Error exploring collection '{coll_name}': {e}")

            print("\n" + "="*70 + "\n")

        # Summary
        print("SUMMARY:")
        print("-"*70)
        print(f"Total Collections: {len(collections)}")
        for coll_name in collections:
            try:
                collection = database.get_collection(coll_name)
                sample_count = len(list(collection.find(limit=1)))
                status = "[OK] Has data" if sample_count > 0 else "[!] Empty"
                print(f"   - {coll_name}: {status}")
            except:
                print(f"   - {coll_name}: [ERROR]")

        print("\n" + "="*70)

    except Exception as e:
        print(f"\n[ERROR] CONNECTION ERROR: {e}")
        print("\nTROUBLESHOOTING:")
        print("   1. Check if API endpoint is correct")
        print("   2. Verify token is valid and not expired")
        print("   3. Check if keyspace/namespace exists")
        print("   4. Make sure database is active in AstraDB Console\n")


if __name__ == "__main__":
    test_astra_connection()
