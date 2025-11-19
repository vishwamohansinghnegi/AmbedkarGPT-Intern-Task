
# **AmbedkarGPT – Retrieval Augmented Generation (RAG) System**

This project implements a **Retrieval Augmented Generation (RAG)** pipeline using a local LLM (Mistral via Ollama), Chroma vector database, and HuggingFace embeddings.
The system takes the provided **speech.txt** file, splits it into chunks, embeds them, stores them, retrieves relevant context for a question, and generates grounded answers using an LLM.

This repository contains **all required deliverables** for the KalpIT assignment.

---

# **Project Structure**

```
KALPIT_ASSIGNMENT/
│
├── .gitignore              # Excludes venv and environment files
├── main.py                 # RAG system implemented in Python
├── requirements.txt        # All dependencies for running the project
├── speech.txt              # Provided reference text for the RAG
└── test.ipynb              # Optional notebook for experimentation
```

> **Note:**
> `myenv/` and `.env` are intentionally excluded from Git tracking (as required).

---

# **Project Overview**

This RAG system performs the following steps:

### **1 Load the Document**

Loads *speech.txt* using LangChain’s `TextLoader`.

### **2 Split into Chunks**

Uses `RecursiveCharacterTextSplitter` with:

* Separator → `.`
* Chunk size → 150 characters
* Overlap → 20 characters

### **3 Embeddings**

The text chunks are converted into embeddings using:

```
sentence-transformers/all-MiniLM-L6-v2
```

### **4 Vector Store (ChromaDB)**

Embeddings are stored in a lightweight local vector database (**Chroma**).

### **5 Retriever**

Retrieves the most relevant chunks for a query using:

```
search_type="similarity", k=3
```

### **6 Local LLM (Ollama)**

Uses the Mistral model via a running Ollama server:

```python
ChatOllama(model="mistral", base_url="http://localhost:11434")
```

### **7 RAG Chain**

The LCEL pipeline creates a mapping:

* `"question"` → the user query
* `"context"` → retrieved text chunks

LLM generates context-grounded output through a custom prompt.

---

# **How the RAG Chain Works**

### **Prompt Template**

```
You are an helpful assistant...
Context: {context}
Question: {question}
Answer:
```

### **RAG Chain**

```python
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)
```

### **Query Example**

```python
query = "Why does the author think that social reform efforts are insufficient?"
response = rag_chain.invoke(query)
print(response)
```

---

# **Installation & Setup**

## **1. Clone the Repository**

```bash
git clone https://github.com/vishwamohansinghnegi/AmbedkarGPT-Intern-Task.git
cd AmbedkarGPT-Intern-Task
```

---

## **2. Create a Virtual Environment**

Recommended for dependency isolation.

### Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

### Mac/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

---

## **3. Install Dependencies**

```bash
pip install -r requirements.txt
```

---

# **4. Install & Run Ollama**

Download Ollama:
[https://ollama.com/download](https://ollama.com/download)

Pull the required model:

```bash
ollama pull mistral
```

Verify it works:

```bash
ollama run mistral
```

---

# **Running the Project**

Once setup is complete, run:

```bash
python main.py
```

You will see the generated answer to the test query defined in `main.py`.

---

# **requirements.txt**

The following dependencies are required:

```
ipykernel
langchain
langchain-core
langchain-community
langchain-ollama
langchain-huggingface
langchain-chroma
langchain-text-splitters
sentence-transformers
python-dotenv
chromadb
```

---

# **Optional: Run test.ipynb**

If you want to experiment with:

* Custom queries
* Chunk comparisons
* Manual retrieval
  …you can open:

```bash
jupyter notebook test.ipynb
```

---