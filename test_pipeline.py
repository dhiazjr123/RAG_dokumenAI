# test_pipeline.py
import os
from rag_pipeline import RAGPipeline, FileConfig
import yaml
import logging
from tqdm import tqdm
import chromadb
from chromadb.utils import embedding_functions  # Add this import

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/pipeline_test.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def count_files_by_type(directory):
    """Count files by their extensions"""
    file_counts = {}
    for root, _, files in os.walk(directory):
        for file in files:
            if not file.startswith('.'):  # Skip hidden files
                ext = os.path.splitext(file)[1].lower()
                if ext:
                    file_counts[ext] = file_counts.get(ext, 0) + 1
    return file_counts

def verify_chromadb_collection(persist_directory, collection_name):
    """Verify that documents were stored in ChromaDB"""
    try:
        client = chromadb.PersistentClient(path=persist_directory)
        embedding_func = embedding_functions.DefaultEmbeddingFunction()  # Create embedding function
        
        try:
            collection = client.get_collection(
                name=collection_name,
                embedding_function=embedding_func
            )
        except Exception:
            collection = client.create_collection(
                name=collection_name,
                embedding_function=embedding_func
            )
        count = collection.count()
        return count
    except Exception as e:
        logging.error(f"Error verifying ChromaDB collection: {str(e)}")
        return 0

def main():
    logger = setup_logging()
    
    # Load configuration
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Print initial statistics
    logger.info("Starting RAG Pipeline Test")
    logger.info("\nChecking input files:")
    
    # Count documents
    doc_counts = count_files_by_type("data/documents")
    logger.info("\nDocument files found:")
    for ext, count in doc_counts.items():
        logger.info(f"{ext}: {count} files")
    
    # Count media files
    media_counts = count_files_by_type("data/media")
    logger.info("\nMedia files found:")
    for ext, count in media_counts.items():
        logger.info(f"{ext}: {count} files")
    
    try:
        # Initialize pipeline with error handling for JSON files
        pipeline = RAGPipeline(
            persist_directory=config["pipeline"]["persist_directory"],
            collection_name=config["pipeline"]["collection_name"],
            config=FileConfig(**config["file_processing"])
        )
        
        # Process directories with better error handling
        logger.info("\nProcessing documents...")
        doc_results = pipeline.process_directory("./data/documents")
        
        logger.info("\nProcessing media files...")
        media_results = pipeline.process_directory("./data/media")
        
        # Verify results
        total_processed = doc_results['total_processed'] + media_results['total_processed']
        total_failed = doc_results['total_failed'] + media_results['total_failed']
        
        # Verify ChromaDB storage with proper embedding function
        total_embeddings = verify_chromadb_collection(
            config["pipeline"]["persist_directory"],
            config["pipeline"]["collection_name"]
        )
        
        # Print summary
        logger.info("\n=== Processing Summary ===")
        logger.info(f"Total files processed: {total_processed}")
        logger.info(f"Total files failed: {total_failed}")
        logger.info(f"Total chunks stored in ChromaDB: {total_embeddings}")
        
        if doc_results['failed_files'] or media_results['failed_files']:
            logger.info("\nFailed files:")
            for file_path, error in doc_results['failed_files'] + media_results['failed_files']:
                logger.error(f"{file_path}: {error}")
        
        # Test simple query with proper embedding function
        logger.info("\nTesting document retrieval...")
        client = chromadb.PersistentClient(path=config["pipeline"]["persist_directory"])
        embedding_func = embedding_functions.DefaultEmbeddingFunction()
        collection = client.get_collection(
            name=config["pipeline"]["collection_name"],
            embedding_function=embedding_func
        )
        
        test_query = "test query"
        results = collection.query(
            query_texts=[test_query],
            n_results=1
        )
        
        if results and results['documents']:
            logger.info("✅ ChromaDB query test successful")
        else:
            logger.warning("⚠️ ChromaDB query test returned no results")
            
    except Exception as e:
        logger.error(f"Pipeline test failed: {str(e)}", exc_info=True)
        raise

if __name__ == "__main__":
    main()