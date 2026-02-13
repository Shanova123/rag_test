## RAG with Pinecone + Gemini

This is a minimal Retrieval-Augmented Generation (RAG) example that uses:

- **Pinecone** as the vector database
- **Gemini** (via the `google-genai` Python client) for **embeddings** and **answer generation**

### 1. Install dependencies

From the `/app/backend/server` directory (or your project root where `requirements.txt` is located):

```bash
pip install -r requirements.txt
```

### 2. Configure environment variables

Create a `.env` file next to `rag_pinecone_gemini.py`, based on `.env.example`:

```bash
cp .env.example .env
```

Then edit `.env` and set your real keys:

- **PINECONE_API_KEY** – get this from the Pinecone console.
- **PINECONE_INDEX_NAME** – any index name, e.g. `rag-demo-index`.
- **PINECONE_CLOUD / PINECONE_REGION** – for this example, leave as `aws` and `us-east-1`.
- **GEMINI_API_KEY** – your Gemini API key from Google AI Studio.
- Optionally override `GEMINI_EMBED_MODEL` or `GEMINI_GEN_MODEL`.

### 3. Ingest some data
Ingest data from the pdf using:
```bash
python rag_pinecone_gemini.py ingest --pdf-path "resume.pdf"
```

### 4. Ask questions with RAG

Once ingestion has completed, you can ask a question:

```bash
python rag_pinecone_gemini.py query "Provide a summary about Shanova's qualifications?"
```

The script will:

- Embed your query with Gemini
- Retrieve the most relevant chunks from Pinecone
- Build a prompt using those chunks as context
- Call Gemini to generate an answer grounded in the retrieved context



