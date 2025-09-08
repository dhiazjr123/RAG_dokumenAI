import chromadb
from chromadb.utils import embedding_functions
import logging
from typing import List, Dict
import json

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

class RAGQueryTester:
    def __init__(self, persist_directory: str, collection_name: str):
        self.logger = setup_logging()
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.embedding_function = embedding_functions.DefaultEmbeddingFunction()
        self.collection = self.client.get_collection(
            name=collection_name,
            embedding_function=self.embedding_function
        )

    def query_database(self, query: str, n_results: int = 3) -> Dict:
        """Execute a query and return results"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results
            )
            return results
        except Exception as e:
            self.logger.error(f"Error querying database: {str(e)}")
            return None

    def run_test_queries(self, queries: List[Dict[str, str]]):
        """Run a set of test queries and log results"""
        for query_info in queries:
            self.logger.info(f"\n=== Testing Query: {query_info['description']} ===")
            self.logger.info(f"Query: {query_info['query']}")
            
            results = self.query_database(query_info['query'])
            
            if results and results['documents']:
                self.logger.info("\nTop matches:")
                for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0]), 1):
                    self.logger.info(f"\nMatch {i}:")
                    self.logger.info(f"Source: {metadata.get('source', 'Unknown')}")
                    self.logger.info(f"Content: {doc[:200]}...")  # Show first 200 chars
            else:
                self.logger.warning("No results found")

def main():
    # Initialize the tester
    tester = RAGQueryTester(
        persist_directory="./chroma_db",
        collection_name="enterprise_docs"
    )
    
    # Define test queries
    test_queries = [
        {
            "description": "Company Information Query",
            "query": "What is TechCorp Solutions and when was it founded?"
        },
        {
            "description": "Product Features Query",
            "query": "What are the features of the Enterprise Cloud Suite?"
        },
        {
            "description": "Sales Performance Query",
            "query": "What was the total revenue and growth rate in Q4 2023?"
        },
        {
            "description": "Canvas Features Query",
            "query": "What are the main features and capabilities of the new Canvas interface?"
        },
        {
            "description": "Customer Support Query",
            "query": "What support tickets have been raised by customers and what was their priority?"
        }
    ]
    
    # Run the tests
    tester.run_test_queries(test_queries)

if __name__ == "__main__":
    main()