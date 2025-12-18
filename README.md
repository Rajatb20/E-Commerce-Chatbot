# 🛍️ Product Recommendation Chatbot

An AI-powered conversational chatbot that provides personalized fashion and product recommendations. Built with **Azure OpenAI** for conversation and **Google Gemini** for image analysis.

## ✨ Features

| Feature | Description |
|---------|-------------|
| 💬 **Conversational AI** | Natural language with GPT-3.5/Gemini |
| 🎯 **Smart Recommendations** | CLIP-based semantic product search |
| 🖼️ **Image Analysis** | Gemini vision for product descriptions |
| 💾 **Chat Persistence** | SQLite-based history storage |
| 📊 **Analytics Dashboard** | Real-time usage metrics |
| 🔄 **Retry Logic** | Exponential backoff for reliability |
| 🎨 **Modern UI** | Dark theme with glassmorphism |
| 🐳 **Docker Support** | Production-ready containers |
| ✅ **CI/CD Pipeline** | GitHub Actions automation |

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/IR_Chatbot.git
cd IR_Chatbot
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Edit .env with your API keys
```

| Variable | Required | Description |
|----------|----------|-------------|
| `GOOGLE_API_KEY` | ✅ Yes | Google Gemini API key |
| `AZURE_OPENAI_API_KEY` | ⚪ Optional | Azure OpenAI key |
| `AZURE_OPENAI_ENDPOINT` | ⚪ Optional | Azure OpenAI endpoint |

> **Note**: The app works in **Gemini-only mode** if Azure keys aren't provided.

### 3. Download Data Files

Required files (not in repo due to size):
- `styles.csv` (~4MB)
- `image_name_maping.csv` (~65KB)
- `image_vector.index` (~6MB)
- `Images/` folder (~100MB)

### 4. Run

```bash
streamlit run app_st.py
```

## 🐳 Docker

```bash
# Build and run
docker-compose up -d

# Or with Gradio
docker-compose --profile gradio up -d chatbot-gradio
```

## 📁 Project Structure

```
IR_Chatbot/
├── app_st.py          # Streamlit app (main)
├── app.py             # Gradio app (alternative)
├── config.py          # Configuration management
├── logger.py          # Logging system
├── database.py        # SQLite persistence
├── utils.py           # Retry logic, utilities
├── tests/             # Test suite
├── .github/workflows/ # CI/CD pipeline
├── Dockerfile         # Container config
└── docker-compose.yml # Docker orchestration
```

## 🧪 Testing

```bash
pytest tests/ -v
```

## 📄 License

MIT License
