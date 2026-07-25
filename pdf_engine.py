import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

# 1. Load environment variables (We will grab the API key here later)
load_dotenv()

# 2. Initialize ChromaDB locally in your project folder
chroma_client = chromadb.PersistentClient(path="./chroma_storage")

# 3. Set up the Google Gemini Cloud Embedding Function using the environment variable pointer
gemini_ef = embedding_functions.GoogleGeminiEmbeddingFunction(
    api_key_env_var="GEMINI_API_KEY"
)

# 4. Create a fresh collection explicitly wired to Google's cloud model
collection = chroma_client.get_or_create_collection(
    name="gemini_pdf_collection",
    embedding_function=gemini_ef
)

print("Gemini Cloud Engine initialized successfully!")


def extract_text_from_pdf(pdf_file):
    """Reads the PDF pages and glues them into one string."""
    reader = PdfReader(pdf_file)
    extracted_text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            extracted_text += page_text + "\n"
    return extracted_text


def split_text_into_chunks(text, chunk_size=500, chunk_overlap=100):
    """Slices the text into readable chunks with safety overlap."""
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        # Capture the slice of text between the start and end markers
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start += (chunk_size - chunk_overlap)
        
    return chunks


def add_chunks_to_database(chunks):
    """Saves text chunks securely into our Gemini cloud-mapped collection."""
    if not chunks:
        return
    chunk_ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(
        documents=chunks,
        ids=chunk_ids
    )
    print(f"Successfully indexed {len(chunks)} chunks into cloud storage!")


def search_database(question):
    """Searches the cloud collection for the top 3 best matching blocks."""
    results = collection.query(
        query_texts=[question],
        n_results=3
    )
    return results['documents'][0]

   # Temporary Test Execution Block
if __name__ == "__main__":
    try:
        print("Testing PDF Extraction...")
        text_output = extract_text_from_pdf("test.pdf")
        print(f"Extracted {len(text_output)} characters total.")
        
        print("\nTesting Text Chopping...")
        chunks = split_text_into_chunks(text_output)
        print(f"Successfully split text into {len(chunks)} chunks!")
        
        print("\nTesting Database Indexing...")
        add_chunks_to_database(chunks)
        
        print("\nTesting Semantic Search...")
        # Ask a question related to the content of your PDF
        test_query = "What is a computer?"
        matching_results = search_database(test_query)
        
        print(f"Query: '{test_query}'")
        print("Top Matching Result Found:")
        print("-" * 40)
        print(matching_results[0])
        print("-" * 40)
        
    except Exception as e:
        print(f"Engine test failed: {e}")