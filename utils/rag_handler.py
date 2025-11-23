"""
RAG Handler using LangChain for document processing and retrieval
"""
import os
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader
)
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGHandler:
    """
    Handles document processing, embedding, and retrieval using LangChain
    """
    
    def __init__(self, openai_api_key: str, persist_directory: str = "./chromadb"):
        """
        Initialize RAG Handler
        
        Args:
            openai_api_key: OpenAI API key for embeddings
            persist_directory: Directory to persist vector store
        """
        self.openai_api_key = openai_api_key
        self.persist_directory = persist_directory
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            openai_api_key=openai_api_key,
            model="text-embedding-ada-002"
        )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Initialize or load vector store
        try:
            self.vectorstore = Chroma(
                persist_directory=persist_directory,
                embedding_function=self.embeddings,
                collection_name="pakistani_business_docs"
            )
            logger.info("Vector store loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load existing vector store: {e}")
            self.vectorstore = None
    
    def load_document(self, file_path: str, title: str = None) -> List[Document]:
        """
        Load document based on file extension
        
        Args:
            file_path: Path to the document
            title: Optional title for the document
            
        Returns:
            List of Document objects
        """
        try:
            file_extension = os.path.splitext(file_path)[1].lower()
            
            if file_extension == '.txt' or file_extension == '.md':
                loader = TextLoader(file_path, encoding='utf-8')
            elif file_extension == '.pdf':
                loader = PyPDFLoader(file_path)
            elif file_extension == '.docx':
                loader = Docx2txtLoader(file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_extension}")
            
            documents = loader.load()
            
            # Add metadata
            for doc in documents:
                doc.metadata['source'] = title or os.path.basename(file_path)
                doc.metadata['file_path'] = file_path
            
            logger.info(f"Loaded {len(documents)} documents from {file_path}")
            return documents
            
        except Exception as e:
            logger.error(f"Error loading document {file_path}: {e}")
            raise
    
    def process_document(self, file_path: str, title: str, category: str) -> Dict[str, Any]:
        """
        Process and add document to vector store
        
        Args:
            file_path: Path to document
            title: Document title
            category: Document category
            
        Returns:
            Dict with processing results
        """
        try:
            # Load document
            documents = self.load_document(file_path, title)
            
            # Split into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            # Add metadata to chunks
            for chunk in chunks:
                chunk.metadata['title'] = title
                chunk.metadata['category'] = category
            
            # Create or update vector store
            if self.vectorstore is None:
                self.vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=self.embeddings,
                    persist_directory=self.persist_directory,
                    collection_name="pakistani_business_docs"
                )
            else:
                self.vectorstore.add_documents(chunks)
            
            # Persist the vector store
            self.vectorstore.persist()
            
            logger.info(f"Processed {len(chunks)} chunks from {title}")
            
            return {
                'success': True,
                'title': title,
                'chunks': len(chunks),
                'category': category,
                'message': f'Successfully processed {len(chunks)} chunks'
            }
            
        except Exception as e:
            logger.error(f"Error processing document {title}: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def search_documents(self, query: str, top_k: int = 3, filter_dict: Dict = None) -> List[Dict[str, Any]]:
        """
        Search for relevant documents using similarity search
        
        Args:
            query: Search query
            top_k: Number of top results to return
            filter_dict: Optional metadata filter
            
        Returns:
            List of relevant documents with metadata
        """
        try:
            if self.vectorstore is None:
                logger.warning("Vector store not initialized")
                return []
            
            # Perform similarity search
            if filter_dict:
                results = self.vectorstore.similarity_search_with_score(
                    query,
                    k=top_k,
                    filter=filter_dict
                )
            else:
                results = self.vectorstore.similarity_search_with_score(
                    query,
                    k=top_k
                )
            
            # Format results
            formatted_results = []
            for doc, score in results:
                formatted_results.append({
                    'content': doc.page_content,
                    'title': doc.metadata.get('title', 'Unknown'),
                    'category': doc.metadata.get('category', 'General'),
                    'source': doc.metadata.get('source', 'Unknown'),
                    'similarity_score': float(1 - score)  # Convert distance to similarity
                })
            
            logger.info(f"Found {len(formatted_results)} relevant documents for query: {query[:50]}")
            return formatted_results
            
        except Exception as e:
            logger.error(f"Error searching documents: {e}")
            return []
    
    def get_retriever(self, top_k: int = 3):
        """
        Get LangChain retriever for use in chains
        
        Args:
            top_k: Number of documents to retrieve
            
        Returns:
            LangChain retriever
        """
        if self.vectorstore is None:
            logger.warning("Vector store not initialized")
            return None
        
        return self.vectorstore.as_retriever(
            search_kwargs={"k": top_k}
        )
    
    def delete_document(self, title: str) -> Dict[str, Any]:
        """
        Delete documents by title from vector store
        
        Args:
            title: Document title to delete
            
        Returns:
            Dict with deletion status
        """
        try:
            if self.vectorstore is None:
                return {'success': False, 'error': 'Vector store not initialized'}
            
            # Get all documents with matching title
            results = self.vectorstore.get(
                where={"title": title}
            )
            
            if results and results.get('ids'):
                # Delete documents
                self.vectorstore.delete(ids=results['ids'])
                self.vectorstore.persist()
                
                logger.info(f"Deleted {len(results['ids'])} chunks for document: {title}")
                return {
                    'success': True,
                    'deleted_chunks': len(results['ids']),
                    'message': f'Successfully deleted document: {title}'
                }
            else:
                return {
                    'success': False,
                    'error': f'No documents found with title: {title}'
                }
                
        except Exception as e:
            logger.error(f"Error deleting document {title}: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """
        Get list of all unique documents in vector store
        
        Returns:
            List of documents with metadata
        """
        try:
            if self.vectorstore is None:
                return []
            
            # Get all documents
            results = self.vectorstore.get()
            
            # Extract unique documents by title
            unique_docs = {}
            if results and results.get('metadatas'):
                for metadata in results['metadatas']:
                    title = metadata.get('title', 'Unknown')
                    if title not in unique_docs:
                        unique_docs[title] = {
                            'title': title,
                            'category': metadata.get('category', 'General'),
                            'source': metadata.get('source', 'Unknown')
                        }
            
            return list(unique_docs.values())
            
        except Exception as e:
            logger.error(f"Error getting all documents: {e}")
            return []