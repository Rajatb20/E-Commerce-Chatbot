"""
Architecture Image Analyzer - Practice/Demo Script

This script demonstrates how to use Google Gemini's vision capabilities
to analyze and describe technical architecture diagrams from AWS or Azure.

Usage:
    python practice.py [image_url]
    
If no URL is provided, a sample AWS architecture diagram will be used.
"""

import os
import sys
import base64
from typing import Optional

import requests
from PIL import Image
from io import BytesIO
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# Load environment variables
load_dotenv()

# Configuration
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Sample image URL for demo
DEFAULT_IMAGE_URL = "https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2021/11/02/Fig1-app2cont.png"


def validate_environment() -> bool:
    """
    Validate that required environment variables are set.
    
    Returns:
        True if all required variables are set, False otherwise
    """
    if not GOOGLE_API_KEY:
        print("ERROR: GOOGLE_API_KEY environment variable is not set.")
        print("Please copy `.env.example` to `.env` and fill in your API key.")
        return False
    return True


def fetch_image_as_base64(url: str) -> Optional[str]:
    """
    Fetch an image from URL and convert to base64.
    
    Args:
        url: URL of the image to fetch
        
    Returns:
        Base64 encoded string of the image, or None if fetch fails
    """
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        return base64.b64encode(response.content).decode("utf-8")
    except requests.RequestException as e:
        print(f"ERROR: Failed to fetch image: {str(e)}")
        return None


def display_image(url: str) -> None:
    """
    Display image information (for non-Jupyter environments).
    
    Args:
        url: URL of the image
    """
    print(f"Analyzing image from: {url}")


def create_analysis_prompt(image_base64: str) -> str:
    """
    Create the analysis prompt for the architecture diagram.
    
    Args:
        image_base64: Base64 encoded image string
        
    Returns:
        Formatted prompt string
    """
    return f"""You are an advanced image description assistant specializing in technical and architectural diagrams. 
Your task is to analyze and provide a detailed explanation of the given Architecture Image of an AWS or Azure system. 
Your explanation should be clear, concise, and suitable for a novice audience, while also being comprehensive enough 
for technical users. Please include the following details in your response:

1. **Overview**: What is the diagram about? Provide a high-level summary of its purpose and context.
2. **Step-by-Step Flow**: Describe the flow or process depicted in the diagram in a logical sequence.
3. **Component Breakdown**: Explain each item, component, or service shown in the diagram, including its role and significance.
4. **Use Case**: Highlight the practical use case or scenario where this architecture is applicable.
5. **Additional Insights**: Provide any additional insights or observations that could help the reader better understand the architecture.

Here is the image URL: data:image/jpeg;base64,{image_base64}"""


def analyze_architecture_image(image_url: str) -> Optional[str]:
    """
    Analyze an architecture diagram image using Google Gemini.
    
    Args:
        image_url: URL of the architecture diagram to analyze
        
    Returns:
        Analysis text or None if analysis fails
    """
    # Validate environment
    if not validate_environment():
        return None
    
    # Fetch and encode image
    print("Fetching image...")
    image_base64 = fetch_image_as_base64(image_url)
    if not image_base64:
        return None
    
    display_image(image_url)
    
    # Initialize the model
    print("Initializing Gemini model...")
    model = ChatGoogleGenerativeAI(
        model="gemini-1.5-pro",
        api_key=GOOGLE_API_KEY
    )
    
    # Create and send the analysis request
    print("Analyzing architecture diagram...")
    prompt = create_analysis_prompt(image_base64)
    
    try:
        message = [HumanMessage(content=prompt)]
        response = model.invoke(message)
        return response.content
    except Exception as e:
        print(f"ERROR: Analysis failed: {str(e)}")
        return None


def main():
    """Main entry point for the script."""
    print("=" * 60)
    print("Architecture Image Analyzer")
    print("=" * 60)
    print()
    
    # Get image URL from command line or use default
    if len(sys.argv) > 1:
        image_url = sys.argv[1]
        print(f"Using provided image URL: {image_url}")
    else:
        image_url = DEFAULT_IMAGE_URL
        print(f"Using default sample image: {image_url}")
    
    print()
    
    # Analyze the image
    description = analyze_architecture_image(image_url)
    
    if description:
        print()
        print("=" * 60)
        print("ANALYSIS RESULT")
        print("=" * 60)
        print()
        print(description)
        print()
        print("=" * 60)
        print("Analysis complete!")
    else:
        print()
        print("Analysis failed. Please check the error messages above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
