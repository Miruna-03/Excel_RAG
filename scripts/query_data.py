import os
import chromadb
from sentence_transformers import SentenceTransformer

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_storage")

class SentenceTransformerEmbeddingFunction:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def __call__(self, input):
        return self.model.encode(input).tolist()

def query_collection():
    """Query the ChromaDB collection"""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    embedding_function = SentenceTransformerEmbeddingFunction()
    
    try:
        collection = client.get_collection(
            name="excel_documents",
            embedding_function=embedding_function
        )
        
        print("🔍 ChromaDB Query Interface")
        print("Type 'exit' to quit\n")
        
        while True:
            query = input("Enter your query: ").strip()
            
            if query.lower() in ['exit', 'quit']:
                break
                
            if not query:
                continue
            
            # Perform query
            results = collection.query(
                query_texts=[query],
                n_results=3,
                include=["documents", "metadatas", "distances"]
            )
            
            if results["documents"][0]:
                print(f"\n📋 Results for: '{query}'")
                print("=" * 60)
                
                for i, (doc, metadata, distance) in enumerate(zip(
                    results["documents"][0], 
                    results["metadatas"][0], 
                    results["distances"][0]
                )):
                    print(f"\n--- Result {i+1} ---")
                    print(f"📄 Source: {metadata['source_file']}")
                    print(f"📝 Row: {metadata['row_number']}")
                    print(f"📊 Sheet: {metadata['sheet_name']}")
                    print(f"🎯 Similarity: {1-distance:.4f}")
                    print(f"📖 Content: {doc}")
                    print("-" * 40)
            else:
                print("❌ No results found")
                
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Make sure you've run the embedding script first!")

if __name__ == "__main__":
    query_collection()