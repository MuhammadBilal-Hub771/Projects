"""
Pakistani Business Content Generator with LangChain RAG
Main Flask Application
"""
from flask import Flask, render_template, request, jsonify, session
from werkzeug.utils import secure_filename
import os
from datetime import datetime
import logging
from config import Config
from utils import RAGHandler, ContentGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config.from_object(Config)
Config.init_app(app)

# Initialize RAG Handler and Content Generator
rag_handler = None
content_generator = None

def init_services():
    """Initialize RAG and Content Generator services"""
    global rag_handler, content_generator
    
    api_key = app.config['OPENAI_API_KEY']
    
    if not api_key:
        logger.warning("OpenAI API key not found. Please set OPENAI_API_KEY in .env file")
        return False
    
    try:
        rag_handler = RAGHandler(
            openai_api_key=api_key,
            persist_directory="./chromadb"
        )
        
        content_generator = ContentGenerator(
            openai_api_key=api_key,
            model=app.config['OPENAI_MODEL'],
            temperature=app.config['TEMPERATURE']
        )
        
        logger.info("Services initialized successfully")
        return True
        
    except Exception as e:
        logger.error(f"Error initializing services: {e}")
        return False

# Initialize services on startup
init_services()

# In-memory storage for generated content history
generated_content_history = []


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


@app.route('/')
def index():
    """Main page"""
    try:
        return render_template(
            'index.html',
            context=app.config['PAKISTANI_CONTEXT'],
            api_configured=rag_handler is not None
        )
    except Exception as e:
        logger.error(f"Error rendering index: {e}")
        return f"Error loading application: {str(e)}", 500


@app.route('/generate', methods=['POST'])
def generate():
    """Generate content with RAG"""
    try:
        if not content_generator:
            return jsonify({
                'success': False,
                'error': 'OpenAI API not configured. Please add OPENAI_API_KEY to .env file'
            }), 500
        
        data = request.json
        
        # Extract parameters
        prompt = data.get('prompt', '')
        industry = data.get('industry', 'General')
        city = data.get('city', 'Karachi')
        content_type = data.get('content_type', 'Social Media Post')
        tone = data.get('tone', 'Professional')
        language = data.get('language', 'English')
        
        # Validate required fields
        if not prompt:
            return jsonify({
                'success': False,
                'error': 'Please provide a content topic/prompt'
            }), 400
        
        # Search for relevant documents using RAG
        rag_context = []
        if rag_handler and rag_handler.vectorstore:
            search_query = f"{prompt} {industry} {content_type}"
            rag_context = rag_handler.search_documents(
                query=search_query,
                top_k=app.config['TOP_K_DOCUMENTS']
            )
            logger.info(f"Found {len(rag_context)} relevant documents")
        
        # Generate content
        result = content_generator.generate_content(
            prompt=prompt,
            industry=industry,
            city=city,
            content_type=content_type,
            tone=tone,
            language=language,
            rag_context=rag_context
        )
        
        if not result['success']:
            return jsonify(result), 500
        
        # Add to history
        history_entry = {
            'id': len(generated_content_history) + 1,
            'prompt': prompt,
            'content': result['content'],
            'sources': result['sources'],
            'metadata': result['metadata'],
            'timestamp': datetime.now().isoformat()
        }
        generated_content_history.append(history_entry)
        
        # Return response
        response = {
            'success': True,
            'content': result['content'],
            'sources': result['sources'],
            'rag_used': len(result['sources']) > 0,
            'timestamp': result['metadata']['timestamp']
        }
        
        logger.info(f"Successfully generated {content_type}")
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Error generating content: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/upload-document', methods=['POST'])
def upload_document():
    """Upload document to knowledge base"""
    try:
        if not rag_handler:
            return jsonify({
                'success': False,
                'error': 'RAG system not initialized'
            }), 500
        
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file provided'
            }), 400
        
        file = request.files['file']
        title = request.form.get('title', '')
        category = request.form.get('category', 'General')
        
        # Validate file
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                'success': False,
                'error': f'File type not allowed. Allowed types: {", ".join(app.config["ALLOWED_EXTENSIONS"])}'
            }), 400
        
        # Save file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        logger.info(f"File saved: {filepath}")
        
        # Process document with RAG
        result = rag_handler.process_document(
            file_path=filepath,
            title=title or filename,
            category=category
        )
        
        if result['success']:
            logger.info(f"Document processed successfully: {title}")
            return jsonify({
                'success': True,
                'message': result['message'],
                'document': {
                    'title': result['title'],
                    'category': result['category'],
                    'chunks': result['chunks'],
                    'upload_date': datetime.now().isoformat()
                }
            })
        else:
            # Clean up file if processing failed
            if os.path.exists(filepath):
                os.remove(filepath)
            
            return jsonify({
                'success': False,
                'error': result.get('error', 'Unknown error processing document')
            }), 500
            
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/documents', methods=['GET'])
def get_documents():
    """Get list of all documents in knowledge base"""
    try:
        if not rag_handler:
            return jsonify([])
        
        documents = rag_handler.get_all_documents()
        logger.info(f"Retrieved {len(documents)} documents")
        
        return jsonify(documents)
        
    except Exception as e:
        logger.error(f"Error getting documents: {e}")
        return jsonify([])


@app.route('/delete-document/<doc_title>', methods=['DELETE'])
def delete_document(doc_title):
    """Delete document from knowledge base"""
    try:
        if not rag_handler:
            return jsonify({
                'success': False,
                'error': 'RAG system not initialized'
            }), 500
        
        result = rag_handler.delete_document(doc_title)
        
        if result['success']:
            logger.info(f"Document deleted: {doc_title}")
            
            # Also delete the physical file if it exists
            upload_folder = app.config['UPLOAD_FOLDER']
            for filename in os.listdir(upload_folder):
                if doc_title in filename:
                    filepath = os.path.join(upload_folder, filename)
                    try:
                        os.remove(filepath)
                        logger.info(f"Physical file deleted: {filepath}")
                    except Exception as e:
                        logger.warning(f"Could not delete physical file: {e}")
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/history', methods=['GET'])
def get_history():
    """Get generation history"""
    try:
        # Return last 50 generations
        return jsonify(generated_content_history[-50:])
    except Exception as e:
        logger.error(f"Error getting history: {e}")
        return jsonify([])


@app.route('/save-content', methods=['POST'])
def save_content():
    """Save generated content (placeholder for future database implementation)"""
    try:
        data = request.json
        content_id = data.get('id')
        
        # Find content in history
        content = next((c for c in generated_content_history if c['id'] == content_id), None)
        
        if content:
            content['saved'] = True
            logger.info(f"Content {content_id} marked as saved")
            
            return jsonify({
                'success': True,
                'message': 'Content saved successfully'
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Content not found'
            }), 404
            
    except Exception as e:
        logger.error(f"Error saving content: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'rag_initialized': rag_handler is not None,
        'content_generator_initialized': content_generator is not None,
        'api_configured': bool(app.config['OPENAI_API_KEY']),
        'timestamp': datetime.now().isoformat()
    })


@app.errorhandler(404)
def not_found(error):
    """404 error handler"""
    return jsonify({
        'error': 'Resource not found'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """500 error handler"""
    logger.error(f"Internal server error: {error}")
    return jsonify({
        'error': 'Internal server error'
    }), 500


if __name__ == '__main__':
    # For development
    app.run(debug=True, host='0.0.0.0', port=5000)
    
    # For production with gunicorn:
    # gunicorn -w 4 -b 0.0.0.0:5000 app:app