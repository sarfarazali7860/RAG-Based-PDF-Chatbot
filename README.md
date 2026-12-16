# RAG-Based-PDF-Chatbot 🤖

An AI-powered PDF chatbot that allows users to upload PDF documents and ask questions about their content. It uses **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from documents and generate context-based answers using an LLM.

## 📌 Project Overview

The RAG-Based-PDF-Chatbot makes it easier to understand and interact with PDF documents. Instead of manually searching through long documents, users can upload a PDF and ask questions in natural language.

The application retrieves relevant text from the uploaded document and uses the Groq LLM to generate answers based on the retrieved context.

## ✨ Features

- 📄 Upload and process PDF documents.
- 💬 Ask questions about uploaded PDF content.
- 🔍 Retrieve relevant information using semantic search.
- 🧠 Generate context-based answers using Groq LLM.
- 📚 Display relevant sources and page references.
- 💬 Maintain chat history during a session.
- ⚡ Fast similarity search using FAISS.
- 🔐 Secure API key configuration.
- 🛡️ Handle errors and invalid PDF files.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Groq API | Large Language Model |
| Llama 3.1 | Answer generation |
| PyPDF | PDF text extraction |
| Sentence Transformers | Text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector similarity search |
| SHA-256 | Document content hashing |

## 🔄 How It Works

The application follows a Retrieval-Augmented Generation (RAG) pipeline:

1. **PDF Upload:** User uploads a PDF document.
2. **Text Extraction:** Text is extracted from the PDF using PyPDF.
3. **Text Chunking:** Extracted text is divided into smaller chunks.
4. **Embedding Generation:** Sentence Transformers converts chunks into numerical vectors.
5. **Vector Storage:** FAISS stores the vectors for efficient similarity search.
6. **Question Processing:** The user's question is converted into an embedding.
7. **Information Retrieval:** FAISS retrieves the most relevant text chunks.
8. **Answer Generation:** Groq LLM generates an answer using the retrieved context.

## 📂 Project Structure

```text
RAG-Based-PDF-Chatbot/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sarfarazali7860/RAG-Based-PDF-Chatbot.git
```

### 2. Open the Project Folder

```bash
cd RAG-Based-PDF-Chatbot
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows:**
```bash
venv\Scripts\activate
```

**Mac/Linux:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Groq API Key

Get an API key from [Groq Console](https://console.groq.com/).

Create this file:

```text
.streamlit/secrets.toml
```

Add your key:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
```

**Important:** Never upload your API key or `secrets.toml` file to GitHub.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🧪 Example Use Case

Upload a university PDF document and ask questions such as:

- What is the history of this university?
- Which academic departments are available?
- What are the admission requirements?
- What facilities does the university provide?

The chatbot retrieves relevant information from the uploaded document to answer questions.

## 🚀 Future Improvements

- Support multiple PDF documents.
- Add document download functionality.
- Improve answer accuracy and source citations.
- Add user authentication.
- Deploy the application online.
- Support additional document formats.

## 👨‍💻 Author

**Sarfaraz Ali**

Aspiring Data Scientist | Data Analytics | Machine Learning | Generative AI

- GitHub: [@sarfarazali7860](https://github.com/sarfarazali7860)
- LinkedIn: [Sarfaraz Ali](https://www.linkedin.com/in/sarfarazali82/)

## ⭐ Support

If you find this project useful, consider giving it a ⭐ on GitHub!

---

*Built with Python, RAG, and Generative AI.*
