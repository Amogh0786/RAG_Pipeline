import os
from dotenv import load_dotenv

# 1. Load Environment Variables (API Keys)
load_dotenv()

# Check for API Keys. We are using Google Gemini.
if not os.environ.get("GOOGLE_API_KEY"):
    print("WARNING: GOOGLE_API_KEY not found in environment variables.")
    print("Please create a .env file and add your GOOGLE_API_KEY=your_key_here")
    print("You can get one from Google AI Studio: https://aistudio.google.com/app/apikey")
    exit(1)

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

def main():
    print("Starting RAG Pipeline with Google Gemini...")

    # 2. Load Documents
    print("Loading documents from ./data folder...")
    loader = DirectoryLoader('./data', glob="**/*.txt", loader_cls=TextLoader)
    documents = loader.load()
    if not documents:
        print("No documents found in ./data/")
        return
    print(f"Loaded {len(documents)} document(s).")

    # 3. Split Documents into Chunks
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks.")

    # 4. Create Embeddings and Vector Store
    print("Creating embeddings and setting up Vector Database (Chroma)...")
    # We use HuggingFace embeddings because they are free and run locally
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Create the vector store
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory="./chroma_db")
    
    # 5. Set up the Retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3}) # Get top 3 chunks

    # 6. Set up the LLM and Chain
    print("Setting up the Gemini LLM and Retrieval Chain...")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0) 
    
    # Define how the LLM should answer
    system_prompt = (
        "You are an assistant for question-answering tasks. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know. "
        "Use three sentences maximum and keep the answer concise."
        "\n\n"
        "{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "input": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    # 7. Ask a Question!
    question = "Who invented the Antigravity engine and when?"
    print(f"\n[Question]: {question}")
    
    response = rag_chain.invoke(question)
    
    print(f"\n[Answer]: {response}\n")

if __name__ == "__main__":
    main()
