# -*- coding: utf-8 -*-
"""
FastAPI Server - REST API for RAG System
"""

import os
import shutil
from pathlib import Path
from typing import Optional, List
import logging

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Local imports
import config
from main import RAGSystem
from utils import (
    setup_logging,
    validate_file,
    format_file_size,
    get_timestamp
)

# Logger
logger = setup_logging(config.LOG_LEVEL, config.LOG_FILE)

# FastAPI app
app = FastAPI(
    title="RAG System API",
    description="Retrieval-Augmented Generation System - AI-powered document processing",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# RAG system (global instance)
rag_system: Optional[RAGSystem] = None


# Pydantic models
class QueryRequest(BaseModel):
    """Request model for queries"""
    question: str = Field(..., min_length=1, description="User question")
    top_k: Optional[int] = Field(3, ge=1, le=10, description="Number of results to return")
    return_sources: Optional[bool] = Field(True, description="Return sources")

    class Config:
        json_schema_extra = {
            "example": {
                "question": "What is RAG?",
                "top_k": 3,
                "return_sources": True
            }
        }


class SearchRequest(BaseModel):
    """Request model for search"""
    query: str = Field(..., min_length=1, description="Search query")
    top_k: Optional[int] = Field(3, ge=1, le=10, description="Number of results")

    class Config:
        json_schema_extra = {
            "example": {
                "query": "machine learning",
                "top_k": 5
            }
        }


# Startup event
@app.on_event("startup")
async def startup_event():
    """On server startup"""
    global rag_system

    logger.info("="*60)
    logger.info("RAG SYSTEM SERVER STARTING")
    logger.info("="*60)

    # Configuration
    config.create_directories()
    if not config.validate_config():
        logger.error("Configuration error! Please fill .env file")
        return

    # Create RAG system
    try:
        rag_system = RAGSystem()
        logger.info("[OK] RAG System successfully created")

        # Statistics
        stats = rag_system.get_collection_stats()
        logger.info(f"[OK] Vector Store: {stats.get('total_documents', 0)} documents")

    except Exception as e:
        logger.error(f"Error creating RAG system: {e}")
        rag_system = None

    logger.info(f"[OK] Server address: http://{config.HOST}:{config.PORT}")
    logger.info(f"[OK] API Docs: http://{config.HOST}:{config.PORT}/docs")
    logger.info("="*60)


@app.on_event("shutdown")
async def shutdown_event():
    """On server shutdown"""
    logger.info("Server shutting down...")


# Routes
@app.get("/", response_class=HTMLResponse)
async def root():
    """Main page"""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>RAG System API</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                max-width: 800px;
                margin: 50px auto;
                padding: 20px;
                background: #f5f5f5;
            }
            .container {
                background: white;
                padding: 30px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            h1 { color: #333; }
            .endpoint {
                background: #f9f9f9;
                padding: 15px;
                margin: 10px 0;
                border-left: 4px solid #007bff;
                border-radius: 5px;
            }
            .method {
                color: #007bff;
                font-weight: bold;
            }
            a {
                color: #007bff;
                text-decoration: none;
            }
            a:hover {
                text-decoration: underline;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🤖 RAG System API</h1>
            <p>Retrieval-Augmented Generation System</p>

            <h2>📚 API Endpoints</h2>

            <div class="endpoint">
                <span class="method">GET</span> <code>/</code>
                <p>Main page (this page)</p>
            </div>

            <div class="endpoint">
                <span class="method">GET</span> <code>/health</code>
                <p>Check server health</p>
            </div>

            <div class="endpoint">
                <span class="method">POST</span> <code>/upload</code>
                <p>Upload document (PDF, TXT, HTML)</p>
            </div>

            <div class="endpoint">
                <span class="method">POST</span> <code>/query</code>
                <p>Ask question and get answer</p>
            </div>

            <div class="endpoint">
                <span class="method">POST</span> <code>/search</code>
                <p>Similarity search (search only)</p>
            </div>

            <div class="endpoint">
                <span class="method">GET</span> <code>/stats</code>
                <p>Vector store statistics</p>
            </div>

            <div class="endpoint">
                <span class="method">DELETE</span> <code>/collection</code>
                <p>Clear collection</p>
            </div>

            <h2>📖 Documentation</h2>
            <p>
                <a href="/docs" target="_blank">Swagger UI</a> |
                <a href="/redoc" target="_blank">ReDoc</a>
            </p>

            <h2>ℹ️ Version</h2>
            <p>v1.0.0 - Munich AI Project</p>
        </div>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.get("/health")
async def health_check():
    """Server health check"""
    return {
        "status": "healthy",
        "timestamp": get_timestamp(),
        "rag_system_initialized": rag_system is not None,
        "config": {
            "model": config.OPENAI_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "top_k": config.TOP_K
        }
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload document and add to vector store

    - **file**: PDF, TXT or HTML file
    """
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not available")

    # Check file type
    allowed_extensions = ['.pdf', '.txt', '.html', '.htm']
    file_ext = Path(file.filename).suffix.lower()

    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"File type not supported. Allowed: {', '.join(allowed_extensions)}"
        )

    try:
        # Create upload directory
        config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

        # Save file
        upload_path = config.UPLOAD_DIR / file.filename
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        logger.info(f"File saved: {upload_path}")

        # Load to RAG system
        result = rag_system.load_document(str(upload_path))

        if result["success"]:
            return {
                "success": True,
                "message": "Document successfully uploaded",
                "details": result
            }
        else:
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))

    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
async def query_documents(request: QueryRequest):
    """
    Ask question and get answer (RAG pipeline)

    - **question**: User question
    - **top_k**: Number of contexts to return (default: 3)
    - **return_sources**: Return sources (default: true)
    """
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not available")

    try:
        result = rag_system.query(
            question=request.question,
            top_k=request.top_k,
            return_sources=request.return_sources
        )

        if result["success"]:
            return result
        else:
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))

    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/search")
async def similarity_search(request: SearchRequest):
    """
    Similarity search - search only (no LLM)

    - **query**: Search query
    - **top_k**: Number of results (default: 3)
    """
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not available")

    try:
        results = rag_system.similarity_search(
            query=request.query,
            top_k=request.top_k
        )

        return {
            "success": True,
            "query": request.query,
            "results_count": len(results),
            "results": results
        }

    except Exception as e:
        logger.error(f"Search error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_statistics():
    """Vector store statistics"""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not available")

    try:
        stats = rag_system.get_collection_stats()
        return {
            "success": True,
            "statistics": stats,
            "timestamp": get_timestamp()
        }

    except Exception as e:
        logger.error(f"Statistics error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/collection")
async def delete_collection():
    """Delete collection (all documents)"""
    if not rag_system:
        raise HTTPException(status_code=503, detail="RAG system not available")

    try:
        result = rag_system.delete_collection()

        if result["success"]:
            return {
                "success": True,
                "message": "Collection successfully deleted"
            }
        else:
            raise HTTPException(status_code=400, detail=result.get("error", "Unknown error"))

    except Exception as e:
        logger.error(f"Delete error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
async def list_documents():
    """List uploaded documents"""
    try:
        upload_dir = Path(config.UPLOAD_DIR)

        if not upload_dir.exists():
            return {"documents": [], "count": 0}

        documents = []
        for file_path in upload_dir.iterdir():
            if file_path.is_file():
                stat = file_path.stat()
                documents.append({
                    "name": file_path.name,
                    "size": format_file_size(stat.st_size),
                    "extension": file_path.suffix,
                    "path": str(file_path)
                })

        return {
            "success": True,
            "count": len(documents),
            "documents": documents
        }

    except Exception as e:
        logger.error(f"List error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={
            "success": False,
            "error": "Endpoint not found",
            "path": str(request.url.path)
        }
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    logger.error(f"Internal server error: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": "Server error"
        }
    )


# Main
def main():
    """Start server"""
    print("\n" + "="*60)
    print("RAG SYSTEM SERVER")
    print("="*60)
    print(f"Host: {config.HOST}")
    print(f"Port: {config.PORT}")
    print(f"Debug: {config.DEBUG}")
    print(f"\nAPI Docs: http://{config.HOST}:{config.PORT}/docs")
    print(f"Main Page: http://{config.HOST}:{config.PORT}/")
    print("="*60 + "\n")

    uvicorn.run(
        "server:app",
        host=config.HOST,
        port=config.PORT,
        reload=config.DEBUG,
        log_level=config.LOG_LEVEL.lower()
    )


if __name__ == "__main__":
    main()
