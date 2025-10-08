import streamlit as st
import time
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

class SimpleRAGChat:
    def __init__(self):
        self.setup_components()
    
    def setup_components(self):
        """Initialize all components for the RAG system"""
        try:
            # ChromaDB Client
            self.client = chromadb.PersistentClient(path="chroma_storage")
            
            # Get the collection WITHOUT custom embedding function
            # ChromaDB should already have the embeddings from your previous setup
            self.collection = self.client.get_collection("excel_documents")
            
            # Test if collection works
            doc_count = self.collection.count()
            print(f"✅ Collection loaded with {doc_count} documents")
            
            # LLM (Ollama) - with error handling
            try:
                self.llm = ChatOllama(
                    model="llama2:7b", 
                    temperature=0.3,
                    num_predict=1000
                )
                print("✅ Ollama model loaded")
            except Exception as e:
                print(f"⚠️ Ollama not available: {e}")
                self.llm = None
            
            # Prompt Template
            self.prompt = ChatPromptTemplate.from_template("""
You are an expert assistant analyzing Excel data. Use the provided context to answer the user's question accurately.

CONTEXT FROM EXCEL FILES:
{context}

USER QUESTION: {question}

GUIDELINES:
- Answer based ONLY on the provided context from Excel files
- If the context doesn't contain relevant information, say "I couldn't find relevant information in the Excel data."
- Be precise, factual, and helpful
- Reference specific data points when possible
- Format your response clearly with bullet points or sections if helpful

ANSWER:
""")
            
            st.success("✅ RAG system initialized successfully!")
            
        except Exception as e:
            st.error(f"❌ Error initializing RAG system: {e}")
            raise
    
    def search_documents(self, query, n_results=5):
        """Search for relevant documents in ChromaDB"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )
            return results
        except Exception as e:
            st.error(f"❌ Search error: {e}")
            return {"documents": [[]], "metadatas": [[]], "distances": [[]]}
    
    def generate_answer(self, query, search_results):
        """Generate answer using LLM with retrieved context"""
        try:
            if not search_results["documents"][0]:
                return "I couldn't find any relevant information in the Excel data to answer your question.", []
            
            # If Ollama is not available, return simple results
            if self.llm is None:
                simple_answer = "**Relevant Data Found:**\n\n"
                sources = []
                
                for i, (doc, metadata, distance) in enumerate(zip(
                    search_results["documents"][0],
                    search_results["metadatas"][0],
                    search_results["distances"][0]
                )):
                    similarity = (1 - distance) * 100
                    simple_answer += f"**Result {i+1}** ({similarity:.1f}% match)\n"
                    simple_answer += f"**Source:** {metadata.get('source_file', 'Unknown')}\n"
                    simple_answer += f"**Content:** {doc}\n\n"
                    
                    sources.append({
                        "source": metadata.get('source_file', 'Unknown'),
                        "row": metadata.get('row_number', 'N/A'),
                        "content": doc[:200] + "..." if len(doc) > 200 else doc,
                        "similarity": f"{similarity:.1f}%"
                    })
                
                return simple_answer, sources
            
            # Prepare context with sources for LLM
            context_parts = []
            sources = []
            
            for i, (doc, metadata, distance) in enumerate(zip(
                search_results["documents"][0],
                search_results["metadatas"][0],
                search_results["distances"][0]
            )):
                similarity = (1 - distance) * 100
                context_parts.append(f"📍 SOURCE {i+1} ({similarity:.1f}% relevant)\nFile: {metadata.get('source_file', 'Unknown')}\nRow: {metadata.get('row_number', 'N/A')}\nContent: {doc}")
                
                sources.append({
                    "source": metadata.get('source_file', 'Unknown'),
                    "row": metadata.get('row_number', 'N/A'),
                    "content": doc[:200] + "..." if len(doc) > 200 else doc,
                    "similarity": f"{similarity:.1f}%"
                })
            
            context = "\n\n" + "\n\n".join(context_parts) + "\n\n"
            
            # Generate response using LangChain
            chain = self.prompt | self.llm | StrOutputParser()
            response = chain.invoke({
                "context": context, 
                "question": query
            })
            
            return response, sources
            
        except Exception as e:
            return f"❌ Error generating response: {str(e)}", []

def main():
    st.set_page_config(
        page_title="Excel-RAG Chat Assistant", 
        page_icon="💬", 
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("💬 Excel-RAG Chat Assistant")
    st.markdown("Chat with your Excel files using AI-powered search")
    
    # Initialize session state
    if "rag_system" not in st.session_state:
        with st.spinner("🚀 Initializing AI Assistant..."):
            try:
                st.session_state.rag_system = SimpleRAGChat()
                st.success("✅ System ready!")
            except Exception as e:
                st.error(f"❌ Failed to initialize: {e}")
                st.session_state.rag_system = None
    
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant", 
                "content": "Hello! I'm your Excel AI Assistant. I can help you search and analyze data from your Excel files. Ask me anything about your data!",
                "sources": []
            }
        ]
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Dashboard")
        
        if st.session_state.rag_system:
            try:
                doc_count = st.session_state.rag_system.collection.count()
                st.success(f"✅ System Ready - {doc_count} documents")
            except:
                st.success("✅ System Ready")
        else:
            st.error("❌ System Offline")
        
        st.header("🔧 Settings")
        show_sources = st.checkbox("Show Source Documents", value=True)
        n_results = st.slider("Search Results", 1, 10, 5)
        
        st.header("💡 Sample Queries")
        sample_queries = [
            "Show me all invoices",
            "What meeting notes do you have?",
            "Find information about projects",
            "Show financial data",
            "List contact information"
        ]
        
        for query in sample_queries:
            if st.button(f"\"{query}\"", key=query):
                st.session_state.sample_query = query
                st.rerun()
        
        if st.button("🗑️ Clear Chat History", type="secondary"):
            st.session_state.messages = [
                {
                    "role": "assistant", 
                    "content": "Chat history cleared! How can I help you with your Excel data?",
                    "sources": []
                }
            ]
            st.rerun()
    
    # Handle sample query from sidebar
    if "sample_query" in st.session_state:
        query = st.session_state.pop("sample_query")
        # Add to chat input
        st.chat_input("💬 Ask about your Excel data...", value=query)
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources for assistant messages
            if (message["role"] == "assistant" and 
                show_sources and 
                "sources" in message and 
                message["sources"]):
                
                with st.expander(f"📁 Source Documents ({len(message['sources'])} found)"):
                    for i, source in enumerate(message["sources"]):
                        st.markdown(f"**📄 Source {i+1}** · `{source['similarity']} match`")
                        st.markdown(f"**File:** `{source['source']}`")
                        st.markdown(f"**Row:** `{source['row']}`")
                        st.markdown(f"**Content:** {source['content']}")
                        st.markdown("---")
    
    # Chat input
    if prompt := st.chat_input("💬 Ask about your Excel data..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message immediately
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display assistant response
        if st.session_state.rag_system:
            with st.chat_message("assistant"):
                with st.spinner("🔍 Searching Excel data..."):
                    try:
                        start_time = time.time()
                        
                        # Step 1: Search for relevant documents
                        search_results = st.session_state.rag_system.search_documents(
                            prompt, n_results
                        )
                        
                        # Step 2: Generate answer
                        answer, sources = st.session_state.rag_system.generate_answer(
                            prompt, search_results
                        )
                        
                        processing_time = time.time() - start_time
                        
                        # Display answer
                        st.markdown(answer)
                        
                        # Display metrics
                        retrieved_count = len(search_results["documents"][0]) if search_results["documents"][0] else 0
                        st.caption(f"⏱️ {processing_time:.2f}s · 📄 {retrieved_count} documents used")
                        
                        # Add assistant response to chat history
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": answer,
                            "sources": sources
                        })
                        
                    except Exception as e:
                        error_msg = f"❌ Sorry, I encountered an error: {str(e)}"
                        st.error(error_msg)
                        st.session_state.messages.append({
                            "role": "assistant", 
                            "content": error_msg,
                            "sources": []
                        })
        else:
            st.error("RAG system not initialized. Please check if ChromaDB is set up correctly.")

if __name__ == "__main__":
    main()