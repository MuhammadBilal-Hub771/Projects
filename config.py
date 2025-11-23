"""
Configuration file for Pakistani Business Content Generator
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Base configuration"""
    
    # Flask Configuration
    SECRET_KEY = os.getenv('FLASK_SECRET_KEY', 'pak-business-secret-key-change-in-production')
    FLASK_ENV = os.getenv('FLASK_ENV', 'development')
    
    # OpenAI Configuration
    OPENAI_API_KEY = os.getenv('OPENAI_API_KEY', '')
    OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo')
    TEMPERATURE = float(os.getenv('TEMPERATURE', '0.7'))
    MAX_TOKENS = int(os.getenv('MAX_TOKENS', '1500'))
    
    # Upload Configuration
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', 16 * 1024 * 1024))  # 16MB
    UPLOAD_FOLDER = os.getenv('UPLOAD_FOLDER', 'uploads')
    KNOWLEDGE_BASE_FOLDER = os.getenv('KNOWLEDGE_BASE_FOLDER', 'knowledge_base')
    ALLOWED_EXTENSIONS = {'txt', 'pdf', 'docx', 'md'}
    
    # Database Configuration
    DATABASE_URL = os.getenv('DATABASE_URL', 'sqlite:///pakistani_business.db')
    
    # Rate Limiting
    MAX_REQUESTS_PER_HOUR = int(os.getenv('MAX_REQUESTS_PER_HOUR', 100))
    
    # Pakistani Business Context
    PAKISTANI_CONTEXT = {
        'industries': [
            'Textile & Garments',
            'IT & Software',
            'Agriculture & Farming',
            'Manufacturing',
            'E-commerce',
            'Real Estate',
            'Food & Beverage',
            'Healthcare & Medical',
            'Education & Training',
            'Logistics & Transportation',
            'Retail & Wholesale',
            'Construction'
        ],
        'cities': [
            'Karachi',
            'Lahore',
            'Islamabad',
            'Rawalpindi',
            'Faisalabad',
            'Multan',
            'Peshawar',
            'Quetta',
            'Sialkot',
            'Gujranwala',
            'Hyderabad',
            'Bahawalpur'
        ],
        'content_types': [
            'Social Media Post',
            'Blog Article',
            'Product Description',
            'Email Marketing',
            'Press Release',
            'Website Content',
            'Advertisement Copy'
        ],
        'languages': ['English', 'Urdu', 'Roman Urdu'],
        'tones': ['Professional', 'Casual', 'Persuasive', 'Informative', 'Friendly']
    }
    
    # LangChain Configuration
    LANGCHAIN_TRACING_V2 = os.getenv('LANGCHAIN_TRACING_V2', 'false').lower() == 'true'
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    TOP_K_DOCUMENTS = 3
    
    @staticmethod
    def init_app(app):
        """Initialize application with config"""
        # Create necessary directories
        os.makedirs(Config.UPLOAD_FOLDER, exist_ok=True)
        os.makedirs(Config.KNOWLEDGE_BASE_FOLDER, exist_ok=True)
        os.makedirs('chromadb', exist_ok=True)