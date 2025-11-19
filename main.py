# Imports

from langchain_ollama import ChatOllama
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

# To load environment variables for huggingface embedding model
load_dotenv()

# Load the speech.txt document as a LangChain Document
loader = TextLoader(file_path='speech.txt')
docs = loader.load()

# Split the document into smaller chunks so embeddings capture meaning
splitter = RecursiveCharacterTextSplitter(separators=['.'], chunk_size=150, chunk_overlap=20)
chunks = splitter.split_documents(docs)

# Use HuggingFace MiniLM model to embed each chunk into a vector representation
embedding = HuggingFaceEmbeddings(model='sentence-transformers/all-MiniLM-L6-v2')

# Create a Chroma vector store and insert all document chunks into it
vectorstore = Chroma(embedding_function=embedding)
vectorstore.add_documents(chunks)

# Convert vector store into a retriever (k=3 similar chunks)
retriever = vectorstore.as_retriever(search_type='similarity', search_kwargs={'k':3})

# Connect to a locally running Mistral model served by Ollama
llm = ChatOllama(model='mistral', base_url='http://localhost:11434')

# Template instructing the LLM on how to answer using retrieved context
prompt = ChatPromptTemplate.from_template("""
You are an helpful assitant for question-answering tasks.
Use the following pieces of retrieved context to answer the question.
If you are not able get the answer, just say that you don't know.
Context: {context}
Question: {question}
Answer: """)

# Converts list of LangChain Document objects -> string to feed into prompt
def format_docs(docs):
    return '\n\n'.join(doc.page_content for doc in docs)

# Building RAG Chain using LCEL
# 1. Take user question
# 2. Use it to retrieve relevant chunks
# 3. Format context
# 4. Insert into prompt
# 5. Generate answer using LLM
# 6. Parse the text output
rag_chain = (
    {'context': retriever | format_docs , 
     'question': RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)


# Test Query
query = 'Why does the author think that social reform efforts are insufficient?'
response = rag_chain.invoke(query)
print(response)