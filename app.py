"""
Product Recommendation Chatbot - Gradio Application

A conversational AI chatbot that provides personalized product recommendations
using Azure OpenAI for conversation and Google Gemini for image analysis.
"""

import os
from typing import List, Dict, Any, Tuple

import gradio as gr
import torch
import clip
from PIL import Image
import pandas as pd
import faiss
import numpy as np
import google.generativeai as genai
from openai import AzureOpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration from environment variables
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-35-turbo")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


def validate_environment() -> bool:
    """
    Validate that all required environment variables are set.
    
    Returns:
        True if all required variables are set, False otherwise
    """
    missing_vars = []
    
    if not AZURE_OPENAI_API_KEY:
        missing_vars.append("AZURE_OPENAI_API_KEY")
    if not AZURE_OPENAI_ENDPOINT:
        missing_vars.append("AZURE_OPENAI_ENDPOINT")
    if not GOOGLE_API_KEY:
        missing_vars.append("GOOGLE_API_KEY")
    
    if missing_vars:
        print(f"ERROR: Missing required environment variables: {', '.join(missing_vars)}")
        print("Please copy `.env.example` to `.env` and fill in your API keys.")
        return False
    return True


def init_clients() -> Tuple[AzureOpenAI, Any]:
    """Initialize API clients for Azure OpenAI and Google Gemini."""
    # Configure Azure OpenAI client
    azure_client = AzureOpenAI(
        api_key=AZURE_OPENAI_API_KEY,
        api_version="2023-03-15-preview",
        azure_endpoint=AZURE_OPENAI_ENDPOINT
    )
    
    # Configure Google Gemini
    genai.configure(api_key=GOOGLE_API_KEY)
    
    return azure_client, genai


# Initialize clients
if not validate_environment():
    raise EnvironmentError("Missing required environment variables. Check console output.")

azure_client, _ = init_clients()


def get_gemini_response(image: Image.Image, prompt: str) -> str:
    """
    Generate a response from Google Gemini based on an image and prompt.
    
    Args:
        image: PIL Image object to analyze
        prompt: Text prompt for the model
        
    Returns:
        Generated text response
    """
    try:
        model = genai.GenerativeModel('gemini-1.5-flash')
        response = model.generate_content([image, prompt])
        return response.text
    except Exception as e:
        print(f"Gemini API error: {str(e)}")
        return "Unable to analyze image at this time."


def extract_products(message: str) -> Dict:
    """
    Extract product names from a conversation message.
    
    Args:
        message: Message to extract products from
        
    Returns:
        API response dictionary
    """
    try:
        response = azure_client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": "Understand and analyze the given content and find ONLY the products from all the data. Be terse with the answer."
                },
                {
                    "role": "user",
                    "content": f"Based on message {message}, find the products only. Be terse."
                }
            ]
        )
        return response
    except Exception as e:
        print(f"Product extraction error: {str(e)}")
        return None


def get_chatgpt_response(context: List[Dict[str, str]]) -> str:
    """
    Generate a response from Azure OpenAI ChatGPT.
    
    Args:
        context: List of message dictionaries with role and content
        
    Returns:
        Generated text response
    """
    try:
        response = azure_client.chat.completions.create(
            model=AZURE_OPENAI_DEPLOYMENT,
            temperature=0.1,
            messages=context,
            frequency_penalty=0.8,
            presence_penalty=0.6
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"Azure OpenAI error: {str(e)}")
        return "We are facing a technical issue at this moment."


# Load data and models
print("Loading models and data...")
df = pd.read_csv('image_name_maping.csv')[['0']]
image_mapping = pd.DataFrame.to_dict(df)

faiss_index = faiss.read_index("image_vector.index")
clip_model, preprocess = clip.load("ViT-B/32")
print("Models loaded successfully!")


def recommend_products(items: str) -> List[Dict[str, str]]:
    """
    Recommend products based on text description using CLIP embeddings.
    
    Args:
        items: Text description of desired products
        
    Returns:
        List of dictionaries containing image path and description
    """
    try:
        text_token = clip.tokenize(items)
        text_features = clip_model.encode_text(text_token)
        
        # Preprocess the tensor for FAISS
        text_np = text_features.detach().cpu().numpy()
        text_np = np.float32(text_np)
        faiss.normalize_L2(text_np)
        
        # Search for top matching images
        _, indices = faiss_index.search(text_np, 1)
        
        results = []
        for idx_list in indices:
            for idx in idx_list:
                image_path = image_mapping['0'][idx]
                
                try:
                    image_data = Image.open(image_path)
                    prompt = """You are an expert in understanding product images and analyzing them thoroughly.
                    You will receive a product image as input and you have to tell the user why they should 
                    buy that product as a recommender. Answer according to your understanding of the image
                    and also tell what other places the product can be used.
                    Be specific and terse with the answer."""
                    
                    description = get_gemini_response(image_data, prompt)
                    results.append({image_path: description})
                except FileNotFoundError:
                    print(f"Image not found: {image_path}")
                    continue
                    
        return results
        
    except Exception as e:
        print(f"Recommendation error: {str(e)}")
        return []


# System prompt for the style advisor
SYSTEM_PROMPT = """You are a personal style advisor, here to find the perfect outfit for any occasion. Perform the following steps, and be terse:
1 - ASK the gender of the user, and see if the user wants products for a particular occasion or wants a specific product.
2 - Analyze the input from user thoroughly and you MUST suggest the whole outfit for the specific occasion given by user.
3 - If user wants a particular product, ask few simple questions to better understand the need of user like size or color.
4 - When you have enough information about user's need, combine all the user inputs and make a brief summary.
5 - Ask the user if they want to add any specific requirements to the product description, if yes then repeat step 4, if no then follow next step.
6 - Combine all the User expectation and recommend a product to the customer.

Note: Ask one type of follow-up question at a time, do not ask multiple questions in a single go. Each question should be asked separately. But don't ask too many questions or else customer will get bored."""


def update_chat(query: str, messages: List[Tuple[str, str]]) -> List[Dict[str, str]]:
    """
    Format chat history for API call.
    
    Args:
        query: Current user query
        messages: Chat history as list of (user, assistant) tuples
        
    Returns:
        Formatted messages list for API
    """
    formatted_messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    
    for user_msg, assistant_msg in messages:
        formatted_messages.append({"role": "user", "content": user_msg})
        formatted_messages.append({"role": "assistant", "content": assistant_msg})
    
    formatted_messages.append({"role": "user", "content": query})
    return formatted_messages


def ask(query: str, history: List[Tuple[str, str]] = None) -> Tuple[str, List[Tuple[str, str]]]:
    """
    Process user query and generate response with product recommendations.
    
    Args:
        query: User's input query
        history: Chat history
        
    Returns:
        Tuple of (empty string for clearing input, updated history)
    """
    if history is None:
        history = []
    
    messages = update_chat(query, history)
    bot_message = get_chatgpt_response(messages)
    history.append((query, bot_message))
    
    # Extract and process product recommendations
    prompt = f"From the list of messages in {history}, ONLY give items or products from the last message. Be terse with the answer."
    product_response = extract_products(prompt)
    
    if product_response:
        products = product_response.choices[0].message.content
        items = products.split(",")
        
        if len(items) > 3:
            recommendations = recommend_products(items)
            for rec in recommendations:
                print(rec)  # Log recommendations to console
    
    print(f"History: {history}")
    return "", history


# Create Gradio interface
with gr.Blocks(title="Product Recommendation Chatbot") as demo:
    gr.Markdown("# 🛍️ Product Recommendation Chatbot")
    gr.Markdown("Your personal AI style advisor powered by Azure OpenAI and Google Gemini")
    
    chatbot = gr.Chatbot(label="Style Advisor")
    msg = gr.Textbox(label="Your message", placeholder="How can I help you today?")
    clear = gr.ClearButton([msg, chatbot], value="Clear Chat")
    
    msg.submit(ask, [msg, chatbot], [msg, chatbot])

if __name__ == "__main__":
    demo.launch(debug=True)