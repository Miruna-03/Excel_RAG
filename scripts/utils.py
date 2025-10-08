import os
import pandas as pd
import logging
from typing import List, Dict, Any, Optional
import json
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs', 'app.log')),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def get_project_root():
    """Get the project root directory"""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def setup_directories():
    """Create necessary directories if they don't exist"""
    base_dir = get_project_root()
    directories = [
        os.path.join(base_dir, 'data', 'raw'),
        os.path.join(base_dir, 'data', 'processed'),
        os.path.join(base_dir, 'chroma_storage'),
        os.path.join(base_dir, 'logs'),
        os.path.join(base_dir, 'config')
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        logger.info(f"Created/verified directory: {directory}")

def get_excel_files(directory: str) -> List[str]:
    """Get all Excel files from a directory"""
    excel_files = []
    try:
        for file in os.listdir(directory):
            if file.endswith(('.xlsx', '.xls')):
                full_path = os.path.join(directory, file)
                excel_files.append(full_path)
        logger.info(f"Found {len(excel_files)} Excel files in {directory}")
    except Exception as e:
        logger.error(f"Error reading directory {directory}: {e}")
    
    return excel_files

def inspect_excel_file(file_path: str) -> Dict[str, Any]:
    """Inspect Excel file structure and return metadata"""
    try:
        excel_file = pd.ExcelFile(file_path)
        file_info = {
            'file_path': file_path,
            'file_name': os.path.basename(file_path),
            'file_size': f"{os.path.getsize(file_path) / 1024:.2f} KB",
            'sheet_names': excel_file.sheet_names,
            'sheets_data': []
        }
        
        for sheet_name in excel_file.sheet_names:
            df = pd.read_excel(file_path, sheet_name=sheet_name)
            sheet_info = {
                'sheet_name': sheet_name,
                'shape': df.shape,
                'columns': list(df.columns),
                'data_types': dict(df.dtypes),
                'null_counts': dict(df.isnull().sum()),
                'sample_data': df.head(3).to_dict('records')
            }
            file_info['sheets_data'].append(sheet_info)
        
        logger.info(f"Successfully inspected {file_path}")
        return file_info
        
    except Exception as e:
        logger.error(f"Error inspecting file {file_path}: {e}")
        return {}

def save_inspection_report(file_info: Dict[str, Any], output_path: str):
    """Save Excel file inspection report"""
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(file_info, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Inspection report saved to {output_path}")
    except Exception as e:
        logger.error(f"Error saving inspection report: {e}")

def validate_dataframe(df: pd.DataFrame, required_columns: List[str] = None) -> Dict[str, Any]:
    """Validate DataFrame for embedding processing"""
    validation_result = {
        'is_valid': True,
        'issues': [],
        'stats': {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'null_rows': df.isnull().all(axis=1).sum(),
            'empty_string_rows': (df.astype(str).apply(lambda x: x.str.strip() == '')).all(axis=1).sum()
        }
    }
    
    # Check for required columns
    if required_columns:
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            validation_result['is_valid'] = False
            validation_result['issues'].append(f"Missing required columns: {missing_columns}")
    
    # Check for empty DataFrame
    if len(df) == 0:
        validation_result['is_valid'] = False
        validation_result['issues'].append("DataFrame is empty")
    
    # Check for completely null rows
    if validation_result['stats']['null_rows'] > 0:
        validation_result['issues'].append(f"{validation_result['stats']['null_rows']} completely null rows found")
    
    # Check for completely empty string rows
    if validation_result['stats']['empty_string_rows'] > 0:
        validation_result['issues'].append(f"{validation_result['stats']['empty_string_rows']} completely empty rows found")
    
    return validation_result

def clean_text_data(text: str) -> str:
    """Clean and preprocess text data"""
    if pd.isna(text):
        return ""
    
    text = str(text).strip()
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    # Remove very short isolated strings (likely data errors)
    words = text.split()
    cleaned_words = [word for word in words if len(word) > 1 or word in [',', '.', '!', '?', ';', ':']]
    
    return ' '.join(cleaned_words)

def chunk_large_document(text: str, max_chunk_size: int = 1000, overlap: int = 100) -> List[str]:
    """Split large documents into chunks for better embedding"""
    if len(text) <= max_chunk_size:
        return [text]
    
    chunks = []
    words = text.split()
    
    for i in range(0, len(words), max_chunk_size - overlap):
        chunk = ' '.join(words[i:i + max_chunk_size])
        chunks.append(chunk)
        
        if i + max_chunk_size >= len(words):
            break
    
    logger.info(f"Split document into {len(chunks)} chunks")
    return chunks

def get_collection_stats(collection):
    """Get statistics about ChromaDB collection"""
    try:
        # Get total count
        total_count = collection.count()
        
        # Sample some documents to analyze
        sample_results = collection.get(limit=min(100, total_count))
        
        stats = {
            'total_documents': total_count,
            'sample_analyzed': len(sample_results['documents']),
            'unique_sources': len(set(metadata.get('source_file', '') for metadata in sample_results['metadatas'])),
            'average_document_length': sum(len(doc) for doc in sample_results['documents']) / len(sample_results['documents']) if sample_results['documents'] else 0
        }
        
        return stats
    except Exception as e:
        logger.error(f"Error getting collection stats: {e}")
        return {}

def backup_collection(collection, backup_path: str):
    """Backup collection data"""
    try:
        # Get all data from collection
        all_data = collection.get()
        
        backup_data = {
            'backup_timestamp': datetime.now().isoformat(),
            'total_documents': len(all_data['ids']),
            'data': all_data
        }
        
        with open(backup_path, 'w', encoding='utf-8') as f:
            json.dump(backup_data, f, indent=2, ensure_ascii=False, default=str)
        
        logger.info(f"Collection backup saved to {backup_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error backing up collection: {e}")
        return False

def load_config(config_file: str = "config/settings.json") -> Dict[str, Any]:
    """Load configuration from JSON file"""
    default_config = {
        "embedding_model": "all-MiniLM-L6-v2",
        "chunk_size": 1000,
        "chunk_overlap": 100,
        "default_sheet": 0,
        "batch_size": 100,
        "similarity_threshold": 0.7
    }
    
    try:
        with open(config_file, 'r') as f:
            user_config = json.load(f)
        # Merge with default config
        default_config.update(user_config)
        logger.info(f"Configuration loaded from {config_file}")
    except FileNotFoundError:
        logger.warning(f"Config file {config_file} not found, using defaults")
    except Exception as e:
        logger.error(f"Error loading config: {e}")
    
    return default_config

def export_results_to_excel(results: Dict[str, Any], output_path: str):
    """Export query results to Excel file"""
    try:
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            # Export documents
            if results.get('documents'):
                docs_data = []
                for i, (doc, metadata, distance, doc_id) in enumerate(zip(
                    results['documents'][0],
                    results['metadatas'][0],
                    results['distances'][0],
                    results['ids'][0]
                )):
                    docs_data.append({
                        'Rank': i + 1,
                        'Document_ID': doc_id,
                        'Similarity_Score': f"{1-distance:.4f}",
                        'Source_File': metadata.get('source_file', ''),
                        'Row_Number': metadata.get('row_number', ''),
                        'Sheet_Name': metadata.get('sheet_name', ''),
                        'Content': doc
                    })
                
                df_docs = pd.DataFrame(docs_data)
                df_docs.to_excel(writer, sheet_name='Search_Results', index=False)
            
            # Export summary
            summary_data = {
                'Metric': ['Query', 'Total_Results', 'Timestamp'],
                'Value': [
                    results.get('query', ''),
                    len(results['documents'][0]) if results.get('documents') else 0,
                    datetime.now().isoformat()
                ]
            }
            df_summary = pd.DataFrame(summary_data)
            df_summary.to_excel(writer, sheet_name='Summary', index=False)
        
        logger.info(f"Results exported to {output_path}")
        return True
        
    except Exception as e:
        logger.error(f"Error exporting results to Excel: {e}")
        return False

def print_colored(text: str, color: str = "white"):
    """Print colored text to console"""
    colors = {
        "red": "\033[91m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "blue": "\033[94m",
        "magenta": "\033[95m",
        "cyan": "\033[96m",
        "white": "\033[97m",
        "reset": "\033[0m"
    }
    
    color_code = colors.get(color, colors["white"])
    print(f"{color_code}{text}{colors['reset']}")

# Example usage and testing
if __name__ == "__main__":
    # Test the utility functions
    setup_directories()
    
    # Example of how to use these functions
    project_root = get_project_root()
    raw_data_dir = os.path.join(project_root, 'data', 'raw')
    
    print_colored("🔧 Utility Functions Test", "cyan")
    print(f"Project root: {project_root}")
    print(f"Raw data directory: {raw_data_dir}")
    
    # List Excel files (if any)
    excel_files = get_excel_files(raw_data_dir)
    if excel_files:
        print_colored(f"Found {len(excel_files)} Excel files:", "green")
        for file in excel_files:
            print(f"  - {os.path.basename(file)}")
    else:
        print_colored("No Excel files found in data/raw/ directory", "yellow")