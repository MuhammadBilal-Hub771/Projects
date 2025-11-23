# 🇵🇰 Pakistani Business Content Generator with LangChain RAG

An AI-powered content generation platform specifically designed for Pakistani businesses, using **LangChain** for RAG (Retrieval-Augmented Generation) and **OpenAI GPT-3.5-turbo** for intelligent content creation.

## 🌟 Features

### Core Features
- **🤖 AI-Powered Generation**: Uses GPT-3.5-turbo for high-quality content
- **📚 RAG System**: LangChain-based retrieval from your knowledge base
- **🇵🇰 Pakistani Context**: Culturally relevant content for local businesses
- **7 Content Types**: Social media, blogs, emails, ads, and more
- **10+ Industries**: Textile, IT, E-commerce, Healthcare, etc.
- **Multi-Language**: English, Urdu, Roman Urdu support
- **Vector Embeddings**: ChromaDB for semantic document search

### Advanced Features
- Document upload (TXT, MD, PDF, DOCX)
- Semantic search with similarity scoring
- Content history tracking
- Source attribution for transparency
- Copy to clipboard / Download as TXT
- Responsive mobile-friendly design

## 🏗️ Technology Stack

- **Backend**: Flask 3.0.0
- **AI**: OpenAI GPT-3.5-turbo
- **RAG Framework**: LangChain 0.1.0
- **Vector Store**: ChromaDB 0.4.22
- **Embeddings**: OpenAI text-embedding-ada-002
- **Document Processing**: PyPDF2, python-docx
- **Text Splitting**: RecursiveCharacterTextSplitter

## 📁 Project Structure

```
pakistani-business-generator/
│
├── app.py                      # Main Flask application
├── config.py                   # Configuration settings
├── requirements.txt            # Python dependencies
├── .env.example               # Environment variables template
├── README.md                  # This file
├── sample_document.txt        # Sample document for testing
│
├── templates/
│   └── index.html            # Frontend interface
│
├── utils/
│   ├── __init__.py           # Package initializer
│   ├── rag_handler.py        # LangChain RAG implementation
│   └── content_generator.py  # Content generation logic
│
├── uploads/                   # Uploaded documents storage
├── chromadb/                  # Vector database persistence
└── knowledge_base/            # Processed documents
```

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- OpenAI API key ([Get here](https://platform.openai.com/api-keys))
- pip package manager

### Step 1: Clone or Download Project

```bash
# Create project directory
mkdir pakistani-business-generator
cd pakistani-business-generator

# Copy all files into this directory
```

### Step 2: Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

```bash
# Copy example environment file
cp .env.example .env

# Edit .env file and add your OpenAI API key
# Windows: notepad .env
# Mac/Linux: nano .env
```

Add your API key to `.env`:
```
OPENAI_API_KEY=sk-your-api-key-here
FLASK_SECRET_KEY=your-random-secret-key-here
```

### Step 5: Run the Application

```bash
# Development mode
python app.py

# The app will run on http://localhost:5000
```

## 🌐 Running on Google Colab

### Complete Colab Setup:

```python
# Cell 1: Mount Drive and Install
from google.colab import drive
drive.mount('/content/drive')

!pip install -q Flask Werkzeug openai python-dotenv langchain langchain-openai langchain-community chromadb sentence-transformers PyPDF2 python-docx tiktoken pyngrok faiss-cpu

# Cell 2: Setup Project
import os
os.chdir('/content/drive/MyDrive')
!mkdir -p pakistani-business-generator/templates/utils
os.chdir('pakistani-business-generator')

# Cell 3: Create .env file
%%writefile .env
OPENAI_API_KEY=your-api-key-here
FLASK_SECRET_KEY=secret-key-here

# Cell 4-10: Create all Python files
# (Copy code from respective files)

# Cell 11: Run with ngrok
from pyngrok import ngrok
import os

os.chdir('/content/drive/MyDrive/pakistani-business-generator')

# Get token from: https://dashboard.ngrok.com/get-started/your-authtoken
ngrok.set_auth_token("YOUR_NGROK_TOKEN")

public_url = ngrok.connect(5000)
print(f"🌐 App is live at: {public_url}")

!python app.py
```

## 📖 Usage Guide

### 1. Generate Content

1. **Fill the Form**:
   - Enter your content topic/prompt
   - Select industry (e.g., "Textile")
   - Choose content type (e.g., "Social Media Post")
   - Select city (e.g., "Lahore")
   - Choose tone and language

2. **Generate**:
   - Click "Generate Content with AI"
   - Wait for RAG search and AI generation
   - View generated content with sources

3. **Use Content**:
   - Copy to clipboard
   - Download as TXT file
   - Edit as needed

### 2. Build Knowledge Base

1. **Upload Documents**:
   - Go to "Knowledge Base" tab
   - Enter document title
   - Select category
   - Choose file (TXT, MD, PDF, DOCX)
   - Click "Upload"

2. **LangChain Processing**:
   - Document is loaded and split into chunks
   - Embeddings are created using OpenAI
   - Chunks are stored in ChromaDB vector database

3. **Usage**:
   - Documents are automatically searched during generation
   - Relevant context is retrieved and used
   - Sources are attributed in output

### 3. View History

- Click "History" tab
- See all past generations
- View which RAG sources were used
- Expand to see full content

## 🔧 Configuration

### Environment Variables

```bash
# Required
OPENAI_API_KEY=your_key_here

# Optional (defaults provided)
FLASK_SECRET_KEY=your_secret
FLASK_ENV=development
OPENAI_MODEL=gpt-3.5-turbo
TEMPERATURE=0.7
MAX_TOKENS=1500
MAX_REQUESTS_PER_HOUR=100
```

### LangChain Settings (config.py)

```python
CHUNK_SIZE = 1000              # Document chunk size
CHUNK_OVERLAP = 200            # Overlap between chunks
TOP_K_DOCUMENTS = 3            # Number of documents to retrieve
```

## 📚 How RAG Works

### Document Processing Flow:

1. **Upload**: User uploads document (PDF, DOCX, TXT, MD)
2. **Load**: LangChain document loaders read the file
3. **Split**: RecursiveCharacterTextSplitter breaks into chunks
4. **Embed**: OpenAI creates vector embeddings for each chunk
5. **Store**: ChromaDB stores vectors for semantic search

### Generation Flow:

1. **Query**: User enters content prompt
2. **Search**: RAG searches vector database for relevant chunks
3. **Retrieve**: Top-K most similar documents are retrieved
4. **Context**: Retrieved content is added to AI prompt
5. **Generate**: GPT-3.5-turbo creates contextual content
6. **Attribute**: Sources are shown to user

## 🎯 Supported Content Types

1. **Social Media Post** - Engaging posts with hashtags and emojis
2. **Blog Article** - Full-length articles (800-1500 words)
3. **Product Description** - E-commerce optimized descriptions
4. **Email Marketing** - Professional marketing emails
5. **Press Release** - Official announcements
6. **Website Content** - Landing pages and web copy
7. **Advertisement Copy** - Short, catchy ad content

## 🏢 Supported Industries

- Textile & Garments
- IT & Software
- Agriculture & Farming
- Manufacturing
- E-commerce
- Real Estate
- Food & Beverage
- Healthcare & Medical
- Education & Training
- Logistics & Transportation
- Retail & Wholesale
- Construction

## 📍 Supported Cities

Karachi, Lahore, Islamabad, Rawalpindi, Faisalabad, Multan, Peshawar, Quetta, Sialkot, Gujranwala, Hyderabad, Bahawalpur

## 🔒 Security Features

- Environment variable for API keys
- File upload validation (type and size)
- Input sanitization
- Rate limiting support
- Secure session management
- HTTPS ready for production

## 🐛 Troubleshooting

### Issue: "OpenAI API Not Configured"
**Solution**: Add your API key to `.env` file

### Issue: "No documents in knowledge base"
**Solution**: Upload documents via the Knowledge Base tab

### Issue: "Module not found"
**Solution**: 
```bash
pip install -r requirements.txt --upgrade
```

### Issue: "ChromaDB errors"
**Solution**: Delete `chromadb/` folder and restart app

### Issue: Port already in use
**Solution**: Change port in `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5001)
```

## 📊 API Costs

Approximate costs using OpenAI APIs:

| Operation | Cost per 1K tokens | Typical Cost |
|-----------|-------------------|--------------|
| Embeddings | $0.0001 | ~PKR 0.03 per document |
| Generation (GPT-3.5) | $0.002 | ~PKR 1-2 per generation |
| **Average per generation** | - | **PKR 1-3** |

## 🚀 Production Deployment

### Using Gunicorn:

```bash
# Install gunicorn
pip install gunicorn

# Run with 4 workers
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Using Docker:

```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:5000", "app:app"]
```

### Environment Requirements:
- Set `FLASK_ENV=production`
- Use PostgreSQL for production database
- Enable HTTPS
- Set up proper logging
- Use Redis for caching
- Implement rate limiting

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📝 License

This project is open source and available for personal and commercial use.

## 📧 Support

For issues, questions, or suggestions:
- Check the Troubleshooting section
- Review closed issues on GitHub
- Create a new issue with details

## 🎓 Learn More

### LangChain Resources:
- [LangChain Documentation](https://python.langchain.com/)
- [RAG Tutorial](https://python.langchain.com/docs/use_cases/question_answering/)
- [Vector Stores Guide](https://python.langchain.com/docs/modules/data_connection/vectorstores/)

### OpenAI Resources:
- [OpenAI API Documentation](https://platform.openai.com/docs/)
- [GPT-3.5 Turbo Guide](https://platform.openai.com/docs/models/gpt-3-5)
- [Embeddings Guide](https://platform.openai.com/docs/guides/embeddings)

## 🌟 Features Roadmap

- [ ] User authentication system
- [ ] Database persistence (PostgreSQL)
- [ ] Multiple AI model support (GPT-4, Claude, Gemini)
- [ ] Batch content generation
- [ ] Content templates library
- [ ] SEO optimization tools
- [ ] Analytics dashboard
- [ ] API access for integration
- [ ] Mobile app (React Native)
- [ ] Urdu NLP improvements

---

**Made with 💚 for Pakistani Businesses**

*Powered by LangChain, OpenAI, and Flask*
