# -*- coding: utf-8 -*-
"""
RAG Chat Interface - Streamlit UI
Interactive chat interface for RAG system
"""

import streamlit as st
import os
from pathlib import Path
import time

# Import RAG system
from main import RAGSystem
import config

# Page configuration
st.set_page_config(
    page_title="RAG Chat System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stat-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .source-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
    }
    .stChatMessage {
        background-color: #red;
        border-radius: 10px;
        padding: 10px;
        margin: 5px 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(ttl=60)
def init_rag_system():
    """Initialize RAG system (cached with 60s TTL)"""
    try:
        import os
        # Force reload environment variables
        from dotenv import load_dotenv
        load_dotenv(override=True)

        return RAGSystem()
    except Exception as e:
        st.error(f"Error initializing RAG system: {e}")
        st.info("Please check your .env file and ensure OPENAI_API_KEY is set correctly.")
        return None


def display_source(source, idx):
    """Display source document"""
    with st.expander(f"📄 Source {idx + 1}: {source['metadata'].get('document_name', 'Unknown')}"):
        st.markdown(f"**Chunk:** {source['metadata'].get('chunk_index', '?')}/{source['metadata'].get('total_chunks', '?')}")
        if 'page' in source['metadata']:
            st.markdown(f"**Page:** {source['metadata']['page']}")
        st.markdown("**Content:**")
        st.text(source['content'])


def main():
    """Main chat application"""

    # Header
    st.markdown('<div class="main-header">🤖 RAG Chat System</div>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")

        # Initialize RAG system
        if 'rag' not in st.session_state:
            with st.spinner("Initializing RAG system..."):
                st.session_state.rag = init_rag_system()

        if st.session_state.rag is None:
            st.error("RAG system not initialized!")
            st.stop()

        # Statistics
        st.subheader("📊 Statistics")
        stats = st.session_state.rag.get_collection_stats()

        col1, col2 = st.columns(2)
        with col1:
            st.metric("Documents", stats.get('total_documents', 0))
        with col2:
            st.metric("Model", config.OPENAI_MODEL.split('-')[-1].upper())

        st.divider()

        st.info("📚 **Chatbot reads from AstraDB**\n\nData is pre-loaded in the database.")

        st.divider()

        # Settings
        st.subheader("🎛️ Settings")

        top_k = st.slider(
            "Number of sources",
            min_value=1,
            max_value=10,
            value=3,
            help="How many relevant chunks to retrieve"
        )

        show_sources = st.checkbox(
            "Show sources",
            value=True,
            help="Display source documents with answers"
        )

        st.divider()

        # Clear chat button
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        # Clear collection button
        if st.button("⚠️ Clear All Documents", use_container_width=True):
            if st.session_state.rag:
                result = st.session_state.rag.delete_collection()
                if result['success']:
                    st.success("✅ All documents cleared!")
                    st.rerun()
                else:
                    st.error(f"❌ Error: {result['error']}")

    # Main chat area
    # Initialize chat history
    if 'messages' not in st.session_state:
        st.session_state.messages = []

    # Display welcome message if no messages
    if len(st.session_state.messages) == 0:
        st.info("""
        👋 **Welcome to RAG Chat System!**

        Ask questions about the data stored in AstraDB.

        **Example questions:**
        - What information is available in the database?
        - Can you summarize the key points?
        - Tell me about [specific topic]
        """)

    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Display sources if available
            if "sources" in message and message["sources"]:
                st.markdown("---")
                st.markdown(f"**📚 Sources ({len(message['sources'])} found):**")
                for idx, source in enumerate(message["sources"]):
                    display_source(source, idx)

    # Chat input
    if prompt := st.chat_input("Ask a question about the data in AstraDB..."):

        # Add user message to chat
        st.session_state.messages.append({"role": "user", "content": prompt})

        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = st.session_state.rag.query(
                    question=prompt,
                    top_k=top_k,
                    return_sources=show_sources
                )

            if response['success']:
                # Display answer
                st.markdown(response['answer'])

                # Display sources
                if show_sources and 'sources' in response:
                    st.markdown("---")
                    st.markdown(f"**📚 Sources ({response['sources_count']} found):**")
                    for idx, source in enumerate(response['sources']):
                        display_source(source, idx)

                # Add assistant message to chat
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response['answer'],
                    "sources": response.get('sources', [])
                })
            else:
                error_msg = f"❌ Error: {response['error']}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })


if __name__ == "__main__":
    main()
