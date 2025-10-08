import os
import pandas as pd
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# Define paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_storage")

# Create directories if they don't exist
os.makedirs(RAW_DATA_DIR, exist_ok=True)
os.makedirs(CHROMA_DIR, exist_ok=True)

class SentenceTransformerEmbeddingFunction:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def __call__(self, input):
        return self.model.encode(input).tolist()

def get_excel_files(directory):
    """Get all Excel files from directory"""
    excel_files = []
    for file in os.listdir(directory):
        if file.endswith(('.xlsx', '.xls')):
            excel_files.append(os.path.join(directory, file))
    return excel_files

def process_excel_file(file_path, sheet_name=0, text_columns=None):
    """
    Process Excel file and extract text content for embedding
    """
    try:
        # Read Excel file
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        
        documents = []
        ids = []
        metadata = []
        
        filename = os.path.basename(file_path)
        
        # Process each row
        for idx, row in df.iterrows():
            if text_columns:
                # Combine specified columns
                text_parts = [str(row[col]) for col in text_columns if col in df.columns and pd.notna(row[col])]
            else:
                # Combine all columns
                text_parts = [str(row[col]) for col in df.columns if pd.notna(row[col])]
            
            # Create document text
            document_text = " | ".join(text_parts)
            
            # Only add non-empty documents
            if document_text.strip():
                documents.append(document_text)
                ids.append(f"{filename}_row_{idx+1}")
                
                # Add metadata
                metadata.append({
                    "source_file": filename,
                    "row_number": idx + 1,
                    "sheet_name": str(sheet_name),
                    "total_columns": len(text_parts)
                })
        
        return documents, ids, metadata
        
    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return [], [], []

def setup_chroma_db():
    """Initialize ChromaDB client with persistent storage"""
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    
    embedding_function = SentenceTransformerEmbeddingFunction()
    
    # Get or create collection
    try:
        collection = client.get_collection("excel_documents")
        print("📁 Using existing collection")
    except:
        collection = client.create_collection(
            name="excel_documents",
            embedding_function=embedding_function,
            metadata={"description": "Embeddings from Excel files"}
        )
        print("📁 Created new collection")
    
    return collection

def main():
    """Main function to process Excel files and create embeddings"""
    print("🚀 Starting Excel File Embedding Process")
    print(f"📁 Data directory: {RAW_DATA_DIR}")
    print(f"💾 ChromaDB storage: {CHROMA_DIR}")
    
    # Get all Excel files
    excel_files = get_excel_files(RAW_DATA_DIR)
    
    if not excel_files:
        print(f"❌ No Excel files found in {RAW_DATA_DIR}")
        print("Please add Excel files (.xlsx, .xls) to the data/raw/ directory")
        return
    
    print(f"📊 Found {len(excel_files)} Excel files:")
    for file in excel_files:
        print(f"   - {os.path.basename(file)}")
    
    # Setup ChromaDB
    collection = setup_chroma_db()
    
    total_documents = 0
    
    # Process each Excel file
    for file_path in excel_files:
        filename = os.path.basename(file_path)
        print(f"\n📄 Processing: {filename}")
        
        # Process the file (you can customize sheet_name and text_columns)
        documents, ids, metadata = process_excel_file(
            file_path=file_path,
            sheet_name=0,  # First sheet
            text_columns=None  # Use all columns
        )
        
        if documents:
            # Add to collection
            collection.add(
                documents=documents,
                ids=ids,
                metadatas=metadata
            )
            
            print(f"✅ Added {len(documents)} documents from {filename}")
            total_documents += len(documents)
        else:
            print(f"⚠️  No documents extracted from {filename}")
    
    print(f"\n🎉 Embedding complete!")
    print(f"📚 Total documents in database: {total_documents}")
    print(f"💾 Data saved in: {CHROMA_DIR}")

if __name__ == "__main__":
    main()