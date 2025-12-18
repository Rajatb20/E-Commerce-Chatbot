"""
Product Recommendation Chatbot - Enhanced Streamlit Application

A professional conversational AI chatbot with:
- Azure OpenAI for conversation
- Google Gemini for image analysis
- CLIP + FAISS for semantic product search
- SQLite persistence for chat history
- Real-time analytics tracking
"""

import os
import uuid
import json
from datetime import datetime
from typing import List, Dict, Any, Tuple, Optional

import streamlit as st
import torch
import clip
from PIL import Image
import pandas as pd
import faiss
import numpy as np
try:
    from google import genai
    from google.genai import types
    USE_NEW_GENAI = True
except ImportError:
    import google.generativeai as genai
    USE_NEW_GENAI = False
from openai import AzureOpenAI

# Local modules
from config import get_config, Config, ConfigurationError
from logger import init_logger, log, set_correlation_id, LogTimer
from database import get_database, ChatMessage, Database
from utils import retry_with_backoff, RetryError

# Page configuration - must be first Streamlit command
st.set_page_config(
    page_title="Style Advisor Chatbot",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced UI
st.markdown("""
<style>
    /* Modern dark theme enhancements */
    .stApp {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    }
    
    /* Chat message styling */
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    
    .user-message {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
    }
    
    .assistant-message {
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%);
        color: white;
        border: 1px solid #4a5568;
    }
    
    /* Sidebar styling */
    .css-1d391kg {
        background: linear-gradient(180deg, #1e3a5f 0%, #0d1b2a 100%);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        transition: transform 0.2s;
    }
    
    .stButton > button:hover {
        transform: scale(1.02);
    }
    
    /* Product card styling */
    .product-card {
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%);
        border-radius: 1rem;
        padding: 1rem;
        margin: 0.5rem 0;
        border: 1px solid #4a5568;
    }
    
    /* Analytics card */
    .analytics-card {
        background: linear-gradient(135deg, #0f3460 0%, #16213e 100%);
        border-radius: 0.5rem;
        padding: 1rem;
        text-align: center;
    }
    
    .analytics-value {
        font-size: 2rem;
        font-weight: bold;
        color: #667eea;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_ml_models() -> Tuple[Any, Any, Dict]:
    """Load ML models with Streamlit caching."""
    logger = log()
    
    with LogTimer(logger, "Loading CLIP model"):
        model, preprocess = clip.load("ViT-B/32")
    
    with LogTimer(logger, "Loading FAISS index"):
        index = faiss.read_index("image_vector.index")
    
    with LogTimer(logger, "Loading image mappings"):
        df = pd.read_csv('image_name_maping.csv')[['0']]
        mapping = pd.DataFrame.to_dict(df)
    
    return model, index, mapping


class ChatbotApp:
    """Enhanced chatbot application with all professional features."""
    
    def __init__(self):
        """Initialize the chatbot application."""
        self.logger = log()
        self.config: Optional[Config] = None
        self.db: Optional[Database] = None
        self.azure_client: Optional[AzureOpenAI] = None
        self.clip_model = None
        self.faiss_index = None
        self.image_mapping = None
        
    def initialize(self) -> bool:
        """Initialize all components."""
        try:
            # Set correlation ID for this session
            if "correlation_id" not in st.session_state:
                st.session_state.correlation_id = set_correlation_id()
            else:
                set_correlation_id(st.session_state.correlation_id)
            
            # Load configuration
            self.config = get_config()
            warnings = self.config.validate_all()
            
            # Show warnings for optional configs (like Azure OpenAI)
            for warning in warnings:
                self.logger.warning(warning)
                st.sidebar.warning(f"⚠️ {warning}")
            
            # Store whether Azure OpenAI is available
            st.session_state.azure_available = self.config.azure_openai.is_configured
            
            # Initialize database
            self.db = get_database(self.config.app.db_path)
            
            # Initialize API clients
            self._init_clients()
            
            # Load ML models
            self._load_models()
            
            return True
            
        except ConfigurationError as e:
            self.logger.error(f"Configuration error: {e}")
            self._show_config_error(str(e))
            return False
        except Exception as e:
            self.logger.error(f"Initialization error: {e}")
            st.error(f"Failed to initialize: {str(e)}")
            return False
    
    def _show_config_error(self, message: str) -> None:
        """Display configuration error with helpful instructions."""
        st.error("⚠️ Configuration Error")
        st.warning(message)
        st.info("""
        **Setup Instructions:**
        1. Copy `.env.example` to `.env`
        2. Fill in your API keys:
           - `AZURE_OPENAI_API_KEY`
           - `AZURE_OPENAI_ENDPOINT`
           - `GOOGLE_API_KEY`
        3. Restart the application
        """)
    
    def _init_clients(self) -> None:
        """Initialize API clients."""
        # Initialize Azure OpenAI only if configured
        if self.config.azure_openai.is_configured:
            self.azure_client = AzureOpenAI(
                api_key=self.config.azure_openai.api_key,
                api_version=self.config.azure_openai.api_version,
                azure_endpoint=self.config.azure_openai.endpoint
            )
            self.logger.info("Azure OpenAI client initialized")
        else:
            self.azure_client = None
            self.logger.warning("Azure OpenAI not configured - running in Gemini-only mode")
        
        # Configure Gemini - handle both old and new package
        if USE_NEW_GENAI:
            self.genai_client = genai.Client(api_key=self.config.google.api_key)
        else:
            genai.configure(api_key=self.config.google.api_key)
            self.genai_client = None
        self.logger.info("Gemini client initialized")
    
    def _load_models(self) -> None:
        """Load models using cached function."""
        self.clip_model, self.faiss_index, self.image_mapping = load_ml_models()
    
    @retry_with_backoff(max_retries=3, base_delay=1.0, exceptions=(Exception,))
    def get_chat_response(self, messages: List[Dict[str, str]]) -> str:
        """Get response from Azure OpenAI with retry logic."""
        with LogTimer(self.logger, "Azure OpenAI API call"):
            response = self.azure_client.chat.completions.create(
                model=self.config.azure_openai.deployment_name,
                temperature=0.2,
                messages=messages,
                frequency_penalty=0.8,
                presence_penalty=0.6
            )
            return response.choices[0].message.content
    
    @retry_with_backoff(max_retries=3, base_delay=1.0, exceptions=(Exception,))
    def get_gemini_response(self, image: Image.Image, prompt: str) -> str:
        """Get response from Gemini with retry logic."""
        with LogTimer(self.logger, "Gemini API call"):
            if USE_NEW_GENAI and self.genai_client:
                # New google-genai package
                response = self.genai_client.models.generate_content(
                    model=self.config.google.model_name,
                    contents=[image, prompt]
                )
                return response.text
            else:
                # Old google-generativeai package
                model = genai.GenerativeModel(self.config.google.model_name)
                response = model.generate_content([image, prompt])
                return response.text
    
    def _get_gemini_chat_response(self, user_message: str) -> str:
        """Get chat response from Gemini (fallback when Azure OpenAI not available)."""
        try:
            # Build context from recent messages
            context = "You are a helpful personal style advisor for fashion.\n\n"
            for msg in st.session_state.messages[-5:]:  # Last 5 messages
                if msg["role"] != "system":
                    context += f"{msg['role'].title()}: {msg['content']}\n"
            context += f"User: {user_message}\nAssistant:"
            
            with LogTimer(self.logger, "Gemini chat API call"):
                if USE_NEW_GENAI and self.genai_client:
                    response = self.genai_client.models.generate_content(
                        model=self.config.google.model_name,
                        contents=context
                    )
                    return response.text
                else:
                    model = genai.GenerativeModel(self.config.google.model_name)
                    response = model.generate_content(context)
                    return response.text
        except Exception as e:
            self.logger.error(f"Gemini chat failed: {e}")
            return "I'm sorry, I encountered an error. Please try again."
    
    def extract_products(self, message: str) -> str:
        """Extract product names from conversation."""
        # Skip if Azure OpenAI not available
        if self.azure_client is None:
            # Simple keyword extraction fallback
            return message
        
        try:
            response = self.azure_client.chat.completions.create(
                model=self.config.azure_openai.deployment_name,
                temperature=0.0,
                messages=[
                    {
                        "role": "system",
                        "content": "Extract ONLY product names from the text. Return as comma-separated list."
                    },
                    {"role": "user", "content": message}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            self.logger.error(f"Product extraction failed: {e}")
            return ""
    
    def recommend_products(self, query: str) -> List[Tuple[str, str]]:
        """Get product recommendations using CLIP similarity search."""
        try:
            with LogTimer(self.logger, "Product recommendation"):
                # Encode text query
                text_token = clip.tokenize([query])
                text_features = self.clip_model.encode_text(text_token)
                
                # Prepare for FAISS
                text_np = text_features.detach().cpu().numpy().astype(np.float32)
                faiss.normalize_L2(text_np)
                
                # Search
                _, indices = self.faiss_index.search(text_np, 3)
                
                results = []
                for idx in indices[0]:
                    image_path = self.image_mapping['0'][idx]
                    try:
                        image = Image.open(image_path)
                        description = self.get_gemini_response(
                            image,
                            "Describe this product and why someone should buy it. Be concise."
                        )
                        results.append((image_path, description))
                    except FileNotFoundError:
                        continue
                
                return results
                
        except Exception as e:
            self.logger.error(f"Recommendation failed: {e}")
            return []
    
    def render_sidebar(self) -> None:
        """Render the sidebar with controls and analytics."""
        with st.sidebar:
            st.markdown("## 🛍️ Style Advisor")
            st.markdown("---")
            
            # Session info
            session_id = st.session_state.get("session_id", "Not started")
            st.markdown(f"**Session:** `{session_id[:8]}...`")
            
            # Analytics
            if self.config.app.enable_analytics and self.db:
                st.markdown("### 📊 Analytics")
                summary = self.db.get_analytics_summary(days=7)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Sessions (7d)", summary["total_sessions"])
                with col2:
                    st.metric("Messages (7d)", summary["total_messages"])
            
            st.markdown("---")
            
            # Chat controls
            st.markdown("### ⚙️ Controls")
            
            if st.button("🗑️ Clear Chat", use_container_width=True):
                self._clear_chat()
            
            if st.button("📥 Export Chat", use_container_width=True):
                self._export_chat()
            
            # Theme toggle (visual only)
            st.markdown("---")
            st.markdown("### 🎨 Appearance")
            theme = st.selectbox("Theme", ["Dark", "Light", "Auto"])
            
            # Model info
            st.markdown("---")
            st.markdown("### 🤖 Models")
            st.caption(f"LLM: {self.config.azure_openai.deployment_name}")
            st.caption(f"Vision: {self.config.google.model_name}")
            st.caption("Embeddings: CLIP ViT-B/32")
    
    def _clear_chat(self) -> None:
        """Clear chat history."""
        if "session_id" in st.session_state:
            self.db.delete_session_messages(st.session_state.session_id)
        st.session_state.messages = [self._get_system_prompt()]
        self.db.log_event(st.session_state.session_id, "chat_cleared")
        st.rerun()
    
    def _export_chat(self) -> None:
        """Export chat history to JSON."""
        if "session_id" in st.session_state:
            history = self.db.export_session_history(st.session_state.session_id)
            st.download_button(
                "Download JSON",
                json.dumps(history, indent=2),
                f"chat_history_{st.session_state.session_id[:8]}.json",
                "application/json"
            )
    
    def _get_system_prompt(self) -> Dict[str, str]:
        """Get the system prompt for the style advisor."""
        return {
            "role": "system",
            "content": """You are an expert personal style advisor. Find the perfect outfit for any occasion. Be TERSE:

1 - Greet and ASK the user's gender and occasion/product need
2 - Suggest complete outfits for occasions
3 - For specific products, ask about size/color preferences
4 - Summarize the user's requirements
5 - Provide final recommendations

Ask ONE question at a time. Don't overwhelm the customer."""
        }
    
    def _init_session(self) -> None:
        """Initialize or restore session state."""
        if "session_id" not in st.session_state:
            st.session_state.session_id = str(uuid.uuid4())
            self.db.create_session(st.session_state.session_id)
            self.db.log_event(st.session_state.session_id, "session_started")
        
        if "messages" not in st.session_state:
            # Try to restore from database
            saved_messages = self.db.get_session_messages(
                st.session_state.session_id,
                include_system=True
            )
            
            if saved_messages:
                st.session_state.messages = [
                    {"role": msg.role, "content": msg.content}
                    for msg in saved_messages
                ]
            else:
                st.session_state.messages = [self._get_system_prompt()]
    
    def render_chat(self) -> None:
        """Render the main chat interface."""
        st.markdown("# 🛍️ Personal Style Advisor")
        st.markdown("*Get personalized fashion recommendations powered by AI*")
        st.markdown("---")
        
        # Display chat history
        for message in st.session_state.messages:
            if message["role"] != "system":
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])
        
        # Chat input
        if prompt := st.chat_input("Tell me what you're looking for..."):
            # Add user message
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Save to database
            self.db.save_message(ChatMessage(
                id=None,
                session_id=st.session_state.session_id,
                role="user",
                content=prompt,
                timestamp=datetime.now()
            ))
            
            # Log analytics
            self.db.log_event(st.session_state.session_id, "user_message", {"length": len(prompt)})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Generate response
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    # Check if Azure OpenAI is available
                    if self.azure_client is None:
                        # Gemini-only mode - use Gemini for chat
                        response = self._get_gemini_chat_response(prompt)
                        st.markdown(response)
                    else:
                        try:
                            response = self.get_chat_response(st.session_state.messages)
                            st.markdown(response)
                        except RetryError as e:
                            st.error("Unable to get response. Please try again.")
                            self.logger.error(f"Chat response failed: {e}")
                            return
                    
                    # Add assistant message
                    st.session_state.messages.append({"role": "assistant", "content": response})
                    
                    # Save to database
                    self.db.save_message(ChatMessage(
                        id=None,
                        session_id=st.session_state.session_id,
                        role="assistant",
                        content=response,
                        timestamp=datetime.now()
                    ))
            
            # Check for product recommendations
            if len(st.session_state.messages) > 4:
                self._show_recommendations()
    
    def _show_recommendations(self) -> None:
        """Extract and show product recommendations."""
        last_response = st.session_state.messages[-1]["content"]
        products = self.extract_products(last_response)
        
        if products and len(products) > 5:
            st.markdown("---")
            st.markdown("### 🎁 Recommended Products")
            
            product_list = [p.strip() for p in products.split('\n') if p.strip()][:3]
            
            cols = st.columns(min(len(product_list), 3))
            
            for idx, product in enumerate(product_list):
                with cols[idx % 3]:
                    recommendations = self.recommend_products(product)
                    
                    for image_path, description in recommendations[:1]:
                        try:
                            image = Image.open(image_path)
                            st.image(image, use_container_width=True)
                            st.caption(description[:200] + "..." if len(description) > 200 else description)
                            
                            # Log recommendation shown
                            self.db.log_event(
                                st.session_state.session_id,
                                "recommendation_shown",
                                {"product": product}
                            )
                        except Exception as e:
                            self.logger.error(f"Error showing recommendation: {e}")
    
    def run(self) -> None:
        """Run the chatbot application."""
        # Initialize
        if not self.initialize():
            return
        
        # Initialize session
        self._init_session()
        
        # Render UI
        self.render_sidebar()
        self.render_chat()


def main():
    """Application entry point."""
    # Initialize logging
    init_logger(level=os.getenv("LOG_LEVEL", "INFO"))
    
    # Create and run app
    app = ChatbotApp()
    app.run()


if __name__ == "__main__":
    main()
