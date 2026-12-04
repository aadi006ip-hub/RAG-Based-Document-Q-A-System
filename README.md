<div align="center">
  <img src="assets/streamlit.webp" width="90" alt="Streamlit logo" />
  <h1>RAG-Based Document Q&amp;A System</h1>
  <h3>Intelligent Document Assistant powered by Generative AI</h3>
  <p>Upload. Ask. Discover.</p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/LangChain-16A34A?style=flat&logo=langchain&logoColor=white" alt="LangChain" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Groq-GPT--OSS--120B-F97316?style=flat" alt="Groq" />
  <img src="https://img.shields.io/badge/FAISS-Vector_Search-7061EC?style=flat" alt="FAISS" />
  <img src="https://img.shields.io/badge/Hugging_Face-Embeddings-FFD21E?style=flat&logo=huggingface&logoColor=black" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/RAG-GenAI-0D9488?style=flat" alt="RAG" />
</div>

---

<!-- Replace YOUR_STREAMLIT_URL with the deployed URL, then uncomment:
<div align="center">
  <a href="YOUR_STREAMLIT_URL"><img src="https://img.shields.io/badge/Live_Demo-Launch_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Launch app" /></a>
</div>
-->

## Overview

A Retrieval-Augmented Generation (RAG) application that enables users to ask natural-language questions about uploaded PDF and TXT documents. It combines local sentence-transformer embeddings, FAISS similarity search and a Groq-hosted large language model to generate answers grounded in retrieved document content.

The project demonstrates the complete document ingestion, retrieval and generation pipeline using LangChain. A Streamlit interface provides multi-file uploads, a chat-style interface and expandable retrieved-source previews. A terminal mode is also available.

## Features

- **Multi-document ingestion:** Upload one or more PDF or TXT files in the same session.
- **Document chunking:** Split text into overlapping chunks using `RecursiveCharacterTextSplitter`.
- **Local embeddings:** Generate normalized semantic vectors on the CPU using Hugging Face sentence-transformers, without a separate embedding API key.
- **Semantic retrieval:** Retrieve up to four relevant chunks using FAISS similarity search.
- **Context-grounded generation:** Use Groq-hosted GPT-OSS-120B with a prompt that instructs the model to answer only from retrieved context and acknowledge missing information.
- **Source transparency:** Inspect retrieved filenames, page metadata and the first 500 characters of each retrieved chunk for the current response.
- **Chat interface:** Display previous questions and answers using Streamlit session state.
- **Local index storage:** Save the FAISS index to disk, with a programmatic method to reload an existing index.
- **Two execution modes:** Use the Streamlit web interface or a command-line question-answering loop.

## Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python |
| Web interface | Streamlit |
| LLM orchestration | LangChain, LangChain Expression Language (LCEL) |
| LLM inference | Groq API, `ChatGroq`, `openai/gpt-oss-120b` |
| Embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding integration | `HuggingFaceEmbeddings`, sentence-transformers |
| Vector store | FAISS (`faiss-cpu`) |
| Document loaders | `PyPDFLoader`, `TextLoader`, PyPDF |
| Text processing | `RecursiveCharacterTextSplitter` |
| Configuration | `python-dotenv`, environment variables |
| AI concepts | RAG, semantic search, embeddings, prompt engineering |

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion[Document Ingestion]
        A[PDF / TXT files] --> B[LangChain document loaders]
        B --> C[Recursive text splitting]
        C --> D[Hugging Face embeddings on CPU]
        D --> E[(FAISS vector index)]
        E --> F[Local index files]
    end
    subgraph QA[Retrieval and Generation]
        Q[User question] --> R[FAISS similarity retriever]
        E --> R
        R --> S[Top 4 relevant chunks]
        S --> T[Format document context]
        Q --> P[Question and context prompt]
        T --> P
        P --> L[Groq GPT-OSS-120B]
        L --> O[String output parser]
        O --> U[Answer in Streamlit or CLI]
    end
    Q -. Separate source retrieval in web UI .-> V[Retrieved chunk previews]
    E -.-> V
```

## How It Works

1. **Load:** `load_document()` extracts PDF pages or TXT content into LangChain `Document` objects with source metadata. `load_multiple_documents()` combines the successfully loaded files.
2. **Split:** `split_documents()` creates chunks of up to 1,000 characters, with a target overlap of 150 characters, and assigns chunk IDs.
3. **Embed and index:** `build_vector_store()` generates embeddings and creates a FAISS index, then saves it to `vector_store_db/`.
4. **Retrieve:** `RAGPipeline` configures a similarity retriever with `k=4`. A question is used to retrieve semantically relevant chunks.
5. **Augment:** `format_docs()` combines chunks with filename and page metadata. The chain inserts this context and the question into the prompt.
6. **Generate:** The prompt is sent to Groq GPT-OSS-120B; `StrOutputParser` extracts the text response.
7. **Display:** Streamlit shows the answer and separately retrieves source chunks for inspection. Previous chat messages are displayed but are not included in the RAG prompt.

## Pipeline Configuration

These settings are defined in `rag_app.py`.

| Setting | Default |
|---|---|
| `GROQ_MODEL_NAME` | `openai/gpt-oss-120b` |
| `LLM_TEMPERATURE` | `0.2` |
| `LLM_MAX_TOKENS` | `1024` |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` |
| Embedding device | CPU |
| Normalize embeddings | `True` |
| `CHUNK_SIZE` | 1,000 characters |
| `CHUNK_OVERLAP` | 150 characters |
| `RETRIEVER_TOP_K` | 4 |
| `VECTOR_DB_DIR` | `vector_store_db` |
| `UPLOAD_DIR` | `uploaded_docs` |

## Project Structure

```text
rag-document-qa/
├── assets/
│   └── streamlit.webp       # README header image
├── rag_app.py               # Configuration, RAG pipeline, Streamlit UI and CLI
├── requirements.txt         # Python dependencies
├── .gitignore               # Git exclusions
├── README.md                # Project documentation
├── .env                     # Local secret (create manually; never commit)
├── uploaded_docs/           # Generated when the web app processes files
└── vector_store_db/         # Generated FAISS index files
```

The implementation is consolidated into `rag_app.py`; no separate backend server or additional pipeline modules are required.

## Local Installation

### 1. Clone the repository

Copy the clone URL from your GitHub repository and run:

```bash
git clone YOUR_REPOSITORY_URL
cd YOUR_REPOSITORY_FOLDER
```

### 2. Create a virtual environment

Python 3.11 is a suggested starting point.

```bash
python -m venv .venv
```

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

The first embedding-model load may download model files from Hugging Face. An internet connection is needed for this download and for Groq inference. Dependencies are not version-pinned in the supplied project; if imports fail, check package compatibility and explicitly install the matching `langchain-core` and `langchain-text-splitters` packages used by the script.

### 4. Configure the Groq API key

Create a key at [Groq Console](https://console.groq.com/keys). Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_actual_groq_api_key
```

Never commit this file or paste credentials into documentation.

### 5. Run the application

```bash
python -m streamlit run rag_app.py
```

Open [http://localhost:8501](http://localhost:8501).

### Alternative: Terminal mode

```bash
python rag_app.py sample.pdf notes.txt
```

Enter questions in the terminal and type `exit` or `quit` to end the session.

## Using the Application

1. Upload PDF or TXT files from the sidebar.
2. Click **Process documents** to load, chunk and index the content.
3. Enter a question in the chat input.
4. Read the generated response.
5. Expand **View retrieved source chunks** to inspect supporting text.
6. Process a new document set to replace the active index and reset the displayed chat history.

## Example Queries

| Question | Expected behavior |
|---|---|
| Summarize the main points of this document. | Summarizes retrieved relevant content, not necessarily every page |
| What methodology is described in the paper? | Retrieves relevant methodology passages |
| What results are reported? | Answers using available retrieved figures and text |
| What are the conclusions of the report? | Finds relevant conclusion chunks |
| What information is missing from this document? | Attempts to identify gaps based on the retrieved context |
| Ask a question unrelated to the document. | Prompt instructs the model to acknowledge missing information |

These are example test cases, not measured evaluation results.

## Deploy on Streamlit Community Cloud

1. Push `rag_app.py`, `requirements.txt`, `.gitignore`, `README.md` and the README image to GitHub. Do not push credentials, uploaded documents or generated indexes.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and connect GitHub.
3. Select your repository and branch (typically `main`).
4. Set the main file path to `rag_app.py`.
5. In Advanced settings, choose Python 3.11 if available and add the secret in TOML format:

```toml
GROQ_API_KEY = "your_actual_groq_api_key"
```

6. Deploy and test with a small, non-sensitive PDF or TXT file.
7. Add the actual deployed URL to the live demo badge near the top of this README.

Deployment is subject to hosting resource limits, model download time and Groq API availability and quotas. Continuous uptime is not guaranteed on free hosting.

<!-- Add actual application screenshots and uncomment these lines when available:
## Screenshots
### Document upload
![Document upload](assets/document-upload.png)

### Document question answering
![Question answering](assets/document-chat.png)

### Retrieved source chunks
![Retrieved sources](assets/retrieved-sources.png)
-->

## Security and Limitations

- Uploaded documents and FAISS indexes are saved to shared local directories in the current implementation. The app does not enforce per-user storage isolation or authentication. Use non-sensitive demo documents only.
- Retrieved document excerpts and questions are transmitted to Groq for inference; embeddings themselves are generated locally.
- Only text-based PDFs and UTF-8 TXT files are supported; scanned PDFs are not OCR-processed.
- Retrieval is limited to the configured top-k chunks and may miss relevant passages. The prompt encourages grounded answers but does not guarantee factual accuracy.
- PDF page metadata may be zero-based. The source previews are retrieved candidates, not independently verified citations or proof of which exact text influenced the answer.
- Displayed chat history is session-based; the question-answering chain does not use earlier messages as conversational context.
- `load_existing()` is implemented but not exposed as a button in the UI. Only load trusted locally generated FAISS indexes, because deserialization is explicitly enabled.
- Local files on cloud hosting may be lost after a restart. No durable external storage or automated cleanup is implemented.
- Before pushing, add `uploaded_docs/` and `vector_store_db/` to `.gitignore` if not already present. Keep `.env` and `.streamlit/secrets.toml` ignored.

## Future Enhancements

- Conversational retrieval with follow-up question rewriting.
- OCR support for scanned PDFs and additional document formats.
- Improved retrieval through reranking or hybrid search.
- Per-user document isolation, authentication and upload cleanup.
- FastAPI backend and persistent external storage.
- RAG evaluation using retrieval relevance, faithfulness and answer quality metrics.

## Learning Outcomes

- Building a complete RAG pipeline from document ingestion to answer generation.
- Understanding semantic embeddings and vector similarity search.
- Composing retrieval and generation components using LangChain LCEL.
- Designing context-grounded prompts and exposing retrieved sources.
- Building an interactive GenAI interface with Streamlit.

## Author

**Aaditya Kumar**  
M.Tech — Data Science, NIT Patna  
[GitHub](https://github.com/aadi006ip-hub)

---

<div align="center">
  <sub>If you find this project useful, consider giving the repository a star.</sub>
</div>

