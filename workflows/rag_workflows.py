import os
from typing import Dict, Any, List
from langchain.schema import Document
from langchain.vectorstores import Chroma
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.schema import BaseRetriever
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field
import pandas as pd

# Define the state
class GraphState(BaseModel):
    question: str = Field(description="The user question")
    context: List[Document] = Field(default_factory=list, description="Retrieved documents")
    answer: str = Field(default="", description="Generated answer")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

class ExcelRAGWorkflow:
    def __init__(self, persist_directory: str = "./chroma_storage"):
        self.persist_directory = persist_directory
        self.setup_components()
        self.build_graph()
    
    def setup_components(self):
        """Initialize all LangChain components"""
        # Embeddings
        self.embeddings = SentenceTransformerEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )
        
        # Vector Store
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        
        # Retriever
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 5}
        )
        
        # Chat Model (Ollama)
        self.llm = ChatOllama(
            model="llama2:7b",
            temperature=0.3,
            num_predict=1000
        )
        
        # Prompt Template
        self.prompt = ChatPromptTemplate.from_template("""
You are an expert assistant analyzing Excel data. Use the provided context to answer the user's question.

Context from Excel files:
{context}

User Question: {question}

Guidelines:
- Answer based ONLY on the provided context
- If the context doesn't contain relevant information, say so
- Be precise and factual
- Reference specific data points when possible
- Format your response clearly

Answer:
""")
    
    def retrieve_documents(self, state: GraphState) -> GraphState:
        """Retrieve relevant documents from ChromaDB"""
        print("🔍 Retrieving documents...")
        
        # Retrieve documents
        docs = self.retriever.get_relevant_documents(state.question)
        
        # Update state
        state.context = docs
        state.metadata["retrieved_count"] = len(docs)
        state.metadata["sources"] = [
            {
                "source": doc.metadata.get("source_file", "Unknown"),
                "row": doc.metadata.get("row_number", "N/A"),
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            }
            for doc in docs
        ]
        
        print(f"✅ Retrieved {len(docs)} documents")
        return state
    
    def generate_answer(self, state: GraphState) -> GraphState:
        """Generate answer using LLM with retrieved context"""
        print("🤖 Generating answer...")
        
        if not state.context:
            state.answer = "I couldn't find any relevant information in the Excel data to answer your question."
            return state
        
        # Prepare context string
        context_text = "\n\n".join([
            f"Document {i+1} (Source: {doc.metadata.get('source_file', 'Unknown')}, Row: {doc.metadata.get('row_number', 'N/A')}):\n{doc.page_content}"
            for i, doc in enumerate(state.context)
        ])
        
        # Create chain
        chain = self.prompt | self.llm | StrOutputParser()
        
        # Generate response
        response = chain.invoke({
            "context": context_text,
            "question": state.question
        })
        
        state.answer = response
        state.metadata["generation_complete"] = True
        
        print("✅ Answer generated")
        return state
    
    def build_graph(self):
        """Build the LangGraph workflow"""
        workflow = StateGraph(GraphState)
        
        # Add nodes
        workflow.add_node("retriever", self.retrieve_documents)
        workflow.add_node("generator", self.generate_answer)
        
        # Define flow
        workflow.set_entry_point("retriever")
        workflow.add_edge("retriever", "generator")
        workflow.add_edge("generator", END)
        
        self.graph = workflow.compile()
    
    def query(self, question: str) -> Dict[str, Any]:
        """Execute the RAG workflow"""
        print(f"🚀 Processing query: {question}")
        
        # Initialize state
        initial_state = GraphState(question=question)
        
        # Execute graph
        final_state = self.graph.invoke(initial_state)
        
        return {
            "question": question,
            "answer": final_state.answer,
            "sources": final_state.metadata.get("sources", []),
            "retrieved_count": final_state.metadata.get("retrieved_count", 0)
        }

# Factory function
def create_rag_workflow():
    return ExcelRAGWorkflow()