from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.llms import Ollama
from langchain.chains import RetrievalQA

# 1. Load documents
loader = TextLoader("my_documents.txt")  # any .txt file
documents = loader.load()

# 2. Split into chunks
text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# 3. Create embeddings
embedding_model = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')

# 4. Create FAISS vector store
vectorstore = FAISS.from_documents(docs, embedding_model)

# 5. Load Ollama model
llm = Ollama(model="llama3")

# 6. Build RAG pipeline
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    return_source_documents=True
)

# 7. Ask a question
query = "What is retrieval-augmented generation?"
result = rag_chain({"query": query})

print("\n📘 Answer:")
print(result["result"])
