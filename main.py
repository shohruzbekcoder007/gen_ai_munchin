# -*- coding: utf-8 -*-
"""
RAG (Retrieval-Augmented Generation) System
Main logic and functions
"""

import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

# LangChain imports
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredHTMLLoader
)
from langchain_astradb import AstraDBVectorStore
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Local imports
import config
from utils import (
    setup_logging,
    get_file_hash,
    validate_file,
    clean_text,
    create_chunk_metadata,
    calculate_document_stats,
    print_progress_bar
)

# Logger setup
logger = setup_logging(config.LOG_LEVEL, config.LOG_FILE)


class RAGSystem:
    """
    RAG (Retrieval-Augmented Generation) System

    This class performs the following functions:
    1. Load and process documents
    2. Split text into chunks
    3. Generate embeddings
    4. Store in vector database
    5. Search and retrieval
    6. Generate answers with LLM
    """

    def __init__(
        self,
        api_key: str = None,
        model_name: str = None,
        embedding_model: str = None,
        astra_db_endpoint: str = None,
        astra_db_token: str = None,
        astra_db_keyspace: str = None,
        collection_name: str = None
    ):
        """
        Initialize RAG system

        Args:
            api_key: OpenAI API key
            model_name: LLM model name
            embedding_model: Embedding model name
            astra_db_endpoint: AstraDB API endpoint
            astra_db_token: AstraDB application token
            astra_db_keyspace: AstraDB keyspace
            collection_name: Collection name
        """
        # Validate configuration
        config.create_directories()
        config.validate_config()

        # Set parameters
        self.api_key = api_key or config.OPENAI_API_KEY
        self.model_name = model_name or config.OPENAI_MODEL
        self.embedding_model_name = embedding_model or config.EMBEDDING_MODEL
        self.astra_db_endpoint = astra_db_endpoint or config.ASTRA_DB_API_ENDPOINT
        self.astra_db_token = astra_db_token or config.ASTRA_DB_APPLICATION_TOKEN
        self.astra_db_keyspace = astra_db_keyspace or config.ASTRA_DB_KEYSPACE
        self.collection_name = collection_name or config.COLLECTION_NAME

        # Set OpenAI API key
        os.environ["OPENAI_API_KEY"] = self.api_key

        # Create embedding model
        logger.info(f"Creating embedding model: {self.embedding_model_name}")
        self.embeddings = OpenAIEmbeddings(
            model=self.embedding_model_name,
            openai_api_key=self.api_key
        )

        # Create LLM
        logger.info(f"Creating LLM: {self.model_name}")
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=config.TEMPERATURE,
            openai_api_key=self.api_key
        )

        # Text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        # Vector store
        self.vectorstore = None
        self._initialize_vectorstore()

        logger.info("[OK] RAG System successfully created")

    def _initialize_vectorstore(self):
        """Initialize AstraDB vector store"""
        try:
            # Determine embedding dimension based on model
            self.dimension = 1536  # text-embedding-3-small default
            if "ada-002" in self.embedding_model_name:
                self.dimension = 1536
            elif "text-embedding-3-large" in self.embedding_model_name:
                self.dimension = 3072

            logger.info(f"Using embedding dimension: {self.dimension}")

            # Connect to AstraDB - use correct parameter names
            if self.astra_db_keyspace:
                self.vectorstore = AstraDBVectorStore(
                    collection_name=self.collection_name,
                    embedding=self.embeddings,
                    api_endpoint=self.astra_db_endpoint,
                    token=self.astra_db_token,
                    namespace=self.astra_db_keyspace
                )
            else:
                self.vectorstore = AstraDBVectorStore(
                    collection_name=self.collection_name,
                    embedding=self.embeddings,
                    api_endpoint=self.astra_db_endpoint,
                    token=self.astra_db_token
                )
            logger.info(f"[OK] Vector store connected to AstraDB: {self.collection_name} (dimension: {self.dimension})")
        except Exception as e:
            logger.warning(f"Vector store not created: {e}")
            self.vectorstore = None

    def load_document(self, file_path: str) -> Dict[str, Any]:
        """
        Load document and add to vector store

        Args:
            file_path: File path

        Returns:
            Dict: Loading results
        """
        logger.info(f"Loading document: {file_path}")

        # Validate file
        allowed_extensions = ['.pdf', '.txt', '.html', '.htm']
        validation = validate_file(file_path, allowed_extensions)

        if not validation["valid"]:
            logger.error(f"File error: {validation['error']}")
            return {"success": False, "error": validation["error"]}

        try:
            # Load file
            documents = self._load_file(file_path)

            if not documents:
                return {"success": False, "error": "Document is empty or cannot be read"}

            # Statistics
            total_text = " ".join([doc.page_content for doc in documents])
            stats = calculate_document_stats(total_text)

            logger.info(f"Document loaded: {stats['words']} words, {stats['characters']} characters")

            # Split into chunks
            chunks = self._split_documents(documents, validation["name"])

            logger.info(f"Chunks created: {len(chunks)} pieces")

            # Add to vector store
            self._add_to_vectorstore(chunks)

            return {
                "success": True,
                "file_name": validation["name"],
                "file_size": validation["size_formatted"],
                "chunks_created": len(chunks),
                "statistics": stats,
                "file_hash": validation["hash"]
            }

        except Exception as e:
            logger.error(f"Error loading document: {str(e)}")
            return {"success": False, "error": str(e)}

    def _load_file(self, file_path: str) -> List[Document]:
        """Load file based on format"""
        file_ext = Path(file_path).suffix.lower()

        loaders = {
            '.pdf': PyPDFLoader,
            '.txt': TextLoader,
            '.html': UnstructuredHTMLLoader,
            '.htm': UnstructuredHTMLLoader
        }

        loader_class = loaders.get(file_ext)
        if not loader_class:
            raise ValueError(f"Unsupported file type: {file_ext}")

        loader = loader_class(file_path)
        return loader.load()

    def _split_documents(self, documents: List[Document], doc_name: str) -> List[Document]:
        """Split documents into chunks"""
        all_chunks = []

        for doc_idx, document in enumerate(documents):
            # Clean text
            clean_content = clean_text(document.page_content)

            # Split into chunks
            chunks = self.text_splitter.create_documents(
                texts=[clean_content],
                metadatas=[document.metadata]
            )

            # Add metadata for each chunk
            for chunk_idx, chunk in enumerate(chunks):
                chunk.metadata.update(
                    create_chunk_metadata(
                        doc_name=doc_name,
                        chunk_index=chunk_idx,
                        total_chunks=len(chunks),
                        source_page=document.metadata.get("page", doc_idx)
                    )
                )
                all_chunks.append(chunk)

        return all_chunks

    def _add_to_vectorstore(self, chunks: List[Document]):
        """Add chunks to vector store"""
        if not chunks:
            return

        try:
            if self.vectorstore is None:
                # Create new vector store
                if self.astra_db_keyspace:
                    self.vectorstore = AstraDBVectorStore.from_documents(
                        documents=chunks,
                        embedding=self.embeddings,
                        collection_name=self.collection_name,
                        api_endpoint=self.astra_db_endpoint,
                        token=self.astra_db_token,
                        namespace=self.astra_db_keyspace
                    )
                else:
                    self.vectorstore = AstraDBVectorStore.from_documents(
                        documents=chunks,
                        embedding=self.embeddings,
                        collection_name=self.collection_name,
                        api_endpoint=self.astra_db_endpoint,
                        token=self.astra_db_token
                    )
                logger.info("New AstraDB vector store created")
            else:
                # Add to existing vector store
                self.vectorstore.add_documents(chunks)
                logger.info(f"{len(chunks)} chunks added to AstraDB vector store")

        except Exception as e:
            logger.error(f"Error adding to vector store: {e}")
            raise

    def format_docs(self, docs):
        """Format documents for context"""
        return "\n\n".join(doc.page_content for doc in docs)

    def query(
        self,
        question: str,
        top_k: int = None,
        return_sources: bool = True
    ) -> Dict[str, Any]:
        """
        Answer question (RAG pipeline)

        Args:
            question: User question
            top_k: Number of results to return
            return_sources: Whether to return sources

        Returns:
            Dict: Answer and metadata
        """
        if not self.vectorstore:
            return {
                "success": False,
                "error": "Vector store is empty. Please load a document first."
            }

        top_k = top_k or config.TOP_K

        logger.info(f"Question: {question}")

        try:
            # Create retriever
            retriever = self.vectorstore.as_retriever(
                search_kwargs={"k": top_k}
            )

            # Get source documents first to check if database has data
            source_docs = retriever.invoke(question)

            if not source_docs:
                return {
                    "success": False,
                    "error": "No documents found in AstraDB. Please upload data to the 'project' collection first."
                }

            # Prompt template
            template = """You are a helpful AI assistant. Answer the question based on the given context.

If the answer is not in the context, say "I don't have information about that." Don't try to make up an answer.

Context:
{context}

Question: {question}

Answer:"""

            prompt = ChatPromptTemplate.from_template(template)

            # Create RAG chain using LCEL
            rag_chain = (
                {"context": retriever | self.format_docs, "question": RunnablePassthrough()}
                | prompt
                | self.llm
                | StrOutputParser()
            )

            # Get answer
            answer = rag_chain.invoke(question)

            # Format result
            response = {
                "success": True,
                "question": question,
                "answer": answer,
            }

            # Add sources if requested
            if return_sources and source_docs:
                sources = []
                for doc in source_docs:
                    # Handle both Document and dict types
                    if hasattr(doc, 'page_content'):
                        content = doc.page_content[:200] + "..."
                        metadata = doc.metadata if hasattr(doc, 'metadata') else {}
                    elif isinstance(doc, dict):
                        content = doc.get('page_content', doc.get('content', 'No content'))[:200] + "..."
                        metadata = doc.get('metadata', {})
                    else:
                        content = str(doc)[:200] + "..."
                        metadata = {}

                    sources.append({
                        "content": content,
                        "metadata": metadata
                    })
                response["sources"] = sources
                response["sources_count"] = len(sources)

            logger.info(f"Answer generated: {len(response['answer'])} characters")
            return response

        except Exception as e:
            logger.error(f"Error during query: {str(e)}")
            return {"success": False, "error": str(e)}

    def similarity_search(
        self,
        query: str,
        top_k: int = None
    ) -> List[Dict[str, Any]]:
        """
        Similarity search (retrieval only, no LLM)

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List: Search results
        """
        if not self.vectorstore:
            return []

        top_k = top_k or config.TOP_K

        try:
            results = self.vectorstore.similarity_search_with_score(query, k=top_k)

            formatted_results = []
            for doc, score in results:
                formatted_results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score)
                })

            return formatted_results

        except Exception as e:
            logger.error(f"Error in similarity search: {e}")
            return []

    def get_collection_stats(self) -> Dict[str, Any]:
        """Get vector store statistics"""
        if not self.vectorstore:
            return {"total_documents": 0}

        try:
            # AstraDB doesn't have a direct count method, so we estimate
            return {
                "total_documents": "Connected",
                "collection_name": self.collection_name,
                "embedding_model": self.embedding_model_name,
                "database": "AstraDB"
            }
        except Exception as e:
            logger.error(f"Error getting statistics: {e}")
            return {"error": str(e)}

    def delete_collection(self):
        """Delete collection from AstraDB"""
        try:
            if self.vectorstore:
                self.vectorstore.clear()
                logger.info("Collection cleared from AstraDB")
                return {"success": True}
        except Exception as e:
            logger.error(f"Error clearing collection: {e}")
            return {"success": False, "error": str(e)}


def main():
    """Main function - for testing"""
    print("\n" + "="*60)
    print("RAG SYSTEM - Test Mode")
    print("="*60 + "\n")

    # Create system
    try:
        rag = RAGSystem()
    except Exception as e:
        print(f"[Error] Failed to create RAG system: {e}")
        print("\nPlease make sure:")
        print("1. Create .env file (copy from .env.example)")
        print("2. Add your OPENAI_API_KEY to .env file")
        return

    # Statistics
    stats = rag.get_collection_stats()
    print(f"[Stats] Vector Store: {stats.get('total_documents', 0)} documents\n")

    # Interactive mode
    print("Commands:")
    print("  - 'load <file_path>' - Load document")
    print("  - 'query <question>' - Ask question")
    print("  - 'search <query>' - Search")
    print("  - 'stats' - Statistics")
    print("  - 'clear' - Clear collection")
    print("  - 'exit' - Exit\n")

    while True:
        try:
            user_input = input(">>> ").strip()

            if not user_input:
                continue

            if user_input.lower() == 'exit':
                print("Goodbye!")
                break

            elif user_input.lower() == 'stats':
                stats = rag.get_collection_stats()
                print(f"\n[Stats] {stats}\n")

            elif user_input.lower() == 'clear':
                confirm = input("Delete collection? (yes/no): ")
                if confirm.lower() == 'yes':
                    result = rag.delete_collection()
                    print(f"\n{result}\n")

            elif user_input.startswith('load '):
                file_path = user_input[5:].strip()
                result = rag.load_document(file_path)
                print(f"\n[OK] Result: {result}\n")

            elif user_input.startswith('query '):
                question = user_input[6:].strip()
                result = rag.query(question)
                if result["success"]:
                    print(f"\n[Q] Question: {result['question']}")
                    print(f"[A] Answer: {result['answer']}\n")
                    if "sources" in result:
                        print(f"[Sources] {result['sources_count']} sources\n")
                else:
                    print(f"\n[Error] {result['error']}\n")

            elif user_input.startswith('search '):
                query = user_input[7:].strip()
                results = rag.similarity_search(query)
                print(f"\n[Search] Found: {len(results)} results\n")
                for i, res in enumerate(results, 1):
                    print(f"{i}. Score: {res['score']:.4f}")
                    print(f"   {res['content'][:100]}...\n")

            else:
                print("Invalid command. 'exit' - to quit\n")

        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n[Error] {e}\n")


if __name__ == "__main__":
    main()
