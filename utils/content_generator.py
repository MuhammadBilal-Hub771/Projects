"""
Content Generator using LangChain with RAG for Pakistani businesses
"""
from typing import List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ContentGenerator:
    """
    Generates business content using LangChain and OpenAI with Pakistani context
    """
    
    def __init__(self, openai_api_key: str, model: str = "gpt-3.5-turbo", temperature: float = 0.7):
        """
        Initialize Content Generator
        
        Args:
            openai_api_key: OpenAI API key
            model: OpenAI model to use
            temperature: Temperature for generation (0-1)
        """
        self.llm = ChatOpenAI(
            openai_api_key=openai_api_key,
            model_name=model,
            temperature=temperature,
            max_tokens=1500
        )
        
    def create_system_prompt(self, content_type: str, industry: str, city: str, 
                            tone: str, language: str, context: str = "") -> str:
        """
        Create system prompt with Pakistani business context
        
        Args:
            content_type: Type of content to generate
            industry: Business industry
            city: Pakistani city
            tone: Content tone
            language: Target language
            context: RAG context from documents
            
        Returns:
            System prompt string
        """
        base_prompt = f"""You are an expert content creator specializing in Pakistani business marketing and communications.

CONTEXT FROM KNOWLEDGE BASE:
{context if context else "No relevant documents found in knowledge base."}

YOUR TASK:
Create {content_type} content for a {industry} business in {city}, Pakistan.

TARGET SPECIFICATIONS:
- Content Type: {content_type}
- Industry: {industry}
- Location: {city}, Pakistan
- Tone: {tone}
- Language: {language}

PAKISTANI BUSINESS REQUIREMENTS:
1. Use Pakistani business communication style (professional yet warm)
2. Include appropriate Urdu phrases naturally (e.g., "Assalam-o-Alaikum", "JazakAllah", "Mashallah")
3. Reference local context: festivals (Eid, Ramadan, Independence Day), business hours (9 AM - 6 PM PST)
4. Mention PKR pricing where relevant
5. Include local payment methods: JazzCash, Easypaisa, Bank Transfer, Cash on Delivery (COD)
6. Reference popular Pakistani platforms: WhatsApp Business, Facebook, Instagram, Daraz
7. Use {city}-specific references where appropriate
8. For {industry} industry, use relevant technical and local terminology

CULTURAL SENSITIVITY:
- Respect Islamic values and Pakistani culture
- Use appropriate greetings and closings
- Consider local festivals and events
- Be mindful of business etiquette in Pakistan

OUTPUT LANGUAGE: {language}
{"- Write primarily in English but incorporate Urdu phrases naturally" if language == "English" else ""}
{"- Write entirely in Urdu script with proper grammar" if language == "Urdu" else ""}
{"- Write in Roman Urdu (Urdu written in English letters)" if language == "Roman Urdu" else ""}
"""
        
        # Add content-type specific instructions
        content_instructions = {
            'Social Media Post': """
FORMAT REQUIREMENTS:
- Length: 150-300 characters (concise and engaging)
- Include 3-5 relevant hashtags with Pakistani context
- Use emojis appropriately for Pakistani audience (✨🇵🇰💼📱🎉)
- Add clear call-to-action
- Include contact placeholder [Phone/WhatsApp]
- Make it shareable and engaging
""",
            'Blog Article': """
FORMAT REQUIREMENTS:
- Title: Catchy H1 headline
- Introduction: 2 engaging paragraphs setting context
- Main Body: 3-4 sections with H2 headings
- Use bullet points and numbered lists
- Include Pakistani market insights and examples
- Length: 800-1500 words
- Conclusion: Summarize and add CTA
- SEO: Include Pakistani business keywords
""",
            'Product Description': """
FORMAT REQUIREMENTS:
- Product Name: Clear and attractive
- Overview: 2-3 sentences explaining product
- Key Features: 4-6 bullet points
- Benefits: How it helps Pakistani businesses
- Pricing: Include PKR range or "Starting from PKR X"
- Trust Indicators: Quality, warranty, delivery
- CTA: Clear action button text
- Shipping: Mention nationwide Pakistan delivery
""",
            'Email Marketing': """
FORMAT REQUIREMENTS:
- Subject Line: Attention-grabbing (50 characters max)
- Greeting: "Assalam-o-Alaikum" or appropriate Pakistani greeting
- Opening: Personalized and relevant
- Body: 3-4 short paragraphs with clear value proposition
- CTA: One clear call-to-action button/link
- Closing: Professional signature with "Best regards" or "JazakAllah"
- P.S.: Add urgency or special offer
""",
            'Press Release': """
FORMAT REQUIREMENTS:
- Header: "FOR IMMEDIATE RELEASE"
- Dateline: "{city}, Pakistan - {datetime.now().strftime('%B %d, %Y')}"
- Headline: Strong, newsworthy H1
- Lead Paragraph: Answer who, what, when, where, why
- Body: 2-3 paragraphs with details and quotes
- Boilerplate: About the company (2-3 sentences)
- Contact: Media contact information
- End with: "###"
""",
            'Website Content': """
FORMAT REQUIREMENTS:
- Hero Section: Powerful headline + subheading
- About/Overview: Who you are and what you do
- Services/Products: 3-5 key offerings
- Why Choose Us: 4-6 unique selling points
- Testimonials: Pakistani client quotes (if available in context)
- CTA Section: Clear action with multiple contact methods
- Footer Info: Business hours, location, contact
""",
            'Advertisement Copy': """
FORMAT REQUIREMENTS:
- Headline: Attention-grabbing (8-12 words)
- Body: 50-100 words maximum
- Focus: One clear benefit or offer
- Urgency: Limited time/quantity indicator
- CTA: Strong action verb (Order Now, Call Today, Visit Us)
- Contact: WhatsApp number, phone, or website
- Visual Cues: Use emojis strategically
"""
        }
        
        return base_prompt + content_instructions.get(content_type, "")
    
    def generate_content(self, prompt: str, industry: str, city: str, 
                        content_type: str, tone: str, language: str,
                        rag_context: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Generate content using LangChain with RAG context
        
        Args:
            prompt: User's content prompt
            industry: Business industry
            city: Pakistani city
            content_type: Type of content
            tone: Content tone
            language: Target language
            rag_context: Retrieved documents from RAG
            
        Returns:
            Dict with generated content and metadata
        """
        try:
            # Build context from RAG documents
            context_text = ""
            sources = []
            
            if rag_context:
                context_text = "Relevant information from your knowledge base:\n\n"
                for i, doc in enumerate(rag_context, 1):
                    context_text += f"{i}. {doc['title']} (Category: {doc['category']}):\n"
                    context_text += f"   {doc['content'][:300]}...\n\n"
                    sources.append(doc['title'])
            
            # Create system prompt
            system_prompt = self.create_system_prompt(
                content_type, industry, city, tone, language, context_text
            )
            
            # Create prompt template
            chat_prompt = ChatPromptTemplate.from_messages([
                SystemMessagePromptTemplate.from_template(system_prompt),
                HumanMessagePromptTemplate.from_template("{user_prompt}")
            ])
            
            # Create chain
            chain = chat_prompt | self.llm | StrOutputParser()
            
            # Generate content
            result = chain.invoke({"user_prompt": prompt})
            
            logger.info(f"Generated {content_type} for {industry} in {city}")
            
            return {
                'success': True,
                'content': result.strip(),
                'sources': sources,
                'metadata': {
                    'content_type': content_type,
                    'industry': industry,
                    'city': city,
                    'tone': tone,
                    'language': language,
                    'timestamp': datetime.now().isoformat(),
                    'rag_used': len(sources) > 0
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating content: {e}")
            return {
                'success': False,
                'error': str(e),
                'content': '',
                'sources': []
            }
    
    def generate_multiple_variations(self, prompt: str, industry: str, city: str,
                                    content_type: str, tone: str, language: str,
                                    rag_context: List[Dict[str, Any]] = None,
                                    num_variations: int = 3) -> List[Dict[str, Any]]:
        """
        Generate multiple variations of content
        
        Args:
            prompt: User's content prompt
            industry: Business industry
            city: Pakistani city
            content_type: Type of content
            tone: Content tone
            language: Target language
            rag_context: Retrieved documents from RAG
            num_variations: Number of variations to generate
            
        Returns:
            List of generated content variations
        """
        variations = []
        
        for i in range(num_variations):
            result = self.generate_content(
                prompt, industry, city, content_type, 
                tone, language, rag_context
            )
            
            if result['success']:
                result['variation_number'] = i + 1
                variations.append(result)
        
        return variations