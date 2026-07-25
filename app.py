import streamlit as st
import pdf_engine

st.title("📄 Semantic PDF Searcher")
st.write("Upload a document and ask questions based on its actual meaning!")

# File uploader widget
uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file is not None:
    st.success("File uploaded successfully!")
    
    # Process button
    if st.button("Process & Index PDF"):
        with st.spinner("Extracting text and building semantic index..."):
            # 1. Extract text from the uploaded file object
            raw_text = pdf_engine.extract_text_from_pdf(uploaded_file)
            
            # 2. Slice the text into small 500-character chunks
            text_chunks = pdf_engine.split_text_into_chunks(raw_text)
            
            # 3. Store chunks inside our Gemini cloud-mapped collection
            pdf_engine.add_chunks_to_database(text_chunks)
            
            # Store a flag in Streamlit memory showing we are ready to search
            st.session_state["pdf_indexed"] = True
            st.success(f"Successfully processed! Loaded {len(text_chunks)} chunks into memory.")
# ----------------------------------------------------

# 4. Search Section (Only shows up once a file is processed successfully)
if st.session_state.get("pdf_indexed", False):
    st.subheader("🔍 Ask a Question About Your Document")
    user_query = st.text_input("Enter your question here:")
    
    if user_query:
        with st.spinner("Searching database for matches..."):
            # Call the search engine to pull matching text blocks
            matching_results = pdf_engine.search_database(user_query)
            
            st.write("### 📍 Top Matching Context Found:")
            for idx, chunk in enumerate(matching_results):
                st.info(f"**Match #{idx + 1}:**\n\n{chunk}")