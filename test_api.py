# -*- coding: utf-8 -*-
"""
API Test Script
"""
import requests
import json

BASE_URL = "http://localhost:8000"

print("="*60)
print("RAG API TEST")
print("="*60)

# 1. Health check
print("\n1. Testing /health endpoint...")
try:
    response = requests.get(f"{BASE_URL}/health")
    print(f"   Status: {response.status_code}")
    print(f"   Response: {json.dumps(response.json(), indent=2)}")
except Exception as e:
    print(f"   Error: {e}")

# 2. Upload document
print("\n2. Testing /upload endpoint...")
try:
    with open("test_document.txt", "rb") as f:
        files = {"file": ("test_document.txt", f, "text/plain")}
        response = requests.post(f"{BASE_URL}/upload", files=files)
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"   File: {data['details']['file_name']}")
        print(f"   Chunks: {data['details']['chunks_created']}")
    else:
        print(f"   Response: {response.text}")
except Exception as e:
    print(f"   Error: {e}")

# 3. Query
print("\n3. Testing /query endpoint...")
try:
    payload = {
        "question": "What is RAG?",
        "top_k": 2,
        "return_sources": True
    }
    response = requests.post(f"{BASE_URL}/query", json=payload)
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"   Question: {data['question']}")
        print(f"   Answer: {data['answer'][:150]}...")
        print(f"   Sources: {data.get('sources_count', 0)}")
    else:
        print(f"   Response: {response.text}")
except Exception as e:
    print(f"   Error: {e}")

# 4. Stats
print("\n4. Testing /stats endpoint...")
try:
    response = requests.get(f"{BASE_URL}/stats")
    print(f"   Status: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"   Documents: {data['statistics']['total_documents']}")
    else:
        print(f"   Response: {response.text}")
except Exception as e:
    print(f"   Error: {e}")

print("\n" + "="*60)
print("TEST COMPLETED")
print("="*60)
