# My Custom RAG Pipeline

This is a simple Retrieval-Augmented Generation (RAG) pipeline built using Python, LangChain, and ChromaDB.

## Features
- Reads text documents from the `data/` directory.
- Splits documents into manageable chunks.
- Uses HuggingFace's sentence-transformers (local & free) to create embeddings.
- Stores embeddings in a local Chroma vector database.
- Uses OpenAI's LLM to answer questions based on the retrieved context.

## Setup

1. **Install Dependencies:**
   Make sure you have Python installed. Then, install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up API Keys:**
   Copy the example environment file and add your OpenAI API Key:
   ```bash
   cp .env.example .env
   ```
   Open the `.env` file and replace `your_openai_api_key_here` with your actual key.

3. **Add your Data:**
   Place any text files you want the bot to learn from into the `data/` directory. (A sample file is already provided).

4. **Run the Pipeline:**
   ```bash
   python main.py
   ```
