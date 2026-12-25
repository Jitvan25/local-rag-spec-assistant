import streamlit as st
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="Engineering Spec RAG Assistant", page_icon="🤖")
st.title("🤖 Engineering Spec & QA RAG Assistant")
st.write("Ask any question about the company engineering rules—or upload your own `.txt` file!")

uploaded_file = st.file_uploader("Optional: Upload a custom .txt specification", type=["txt"])

if uploaded_file is not None:
    raw_text = uploaded_file.read().decode("utf-8")
else:
    with open("specs.txt", "r", encoding="utf-8") as f:
        raw_text = f.read()

@st.cache_resource
def build_search_index(text_data):
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.create_documents([text_data])
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    return FAISS.from_documents(chunks, embeddings)

vector_db = build_search_index(raw_text)
llm = ChatOllama(model="llama3.2:1b", temperature=0)

question = st.text_input("Ask a question (e.g., What is the maximum allowed API response time?):")

if question:
    with st.spinner("Searching engineering specs..."):
        docs = vector_db.similarity_search(question, k=2)
        context = "\n\n".join([d.page_content for d in docs])
        prompt = (
            "You are a helpful engineering assistant. Read the Context carefully and extract the exact answer to the Question.\n"
            "Only if the Context has zero relevant information at all, reply: 'Not found in document.'\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
        answer = llm.invoke(prompt)

    st.subheader("Answer")
    st.write(answer.content)

    with st.expander("View Exact Source Excerpts Used"):
        for i, doc in enumerate(docs, 1):
            st.markdown(f"**Excerpt {i}:** {doc.page_content}")
