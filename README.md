# Drive-Safe Motor Insurance RAG Chatbot

## 1. Project Overview
**Drive-Safe Motor Insurance RAG Chatbot** is a conversational Retrieval-Augmented Generation (RAG) assistant that answers customer questions about two motor insurance policies—**Drive-Safe Essential (`DS-ESS-2026`)** and **Drive-Safe Comprehensive (`DS-CMP-2026`)**—strictly using the supplied policy PDFs, with conversational follow-up handling, Pydantic structured outputs, and programmatic source-quote verification.

## 2. Problem Statement
Insurance policy wordings contain dense rules, tables, and exclusions where guessing or hallucinating coverage can mislead customers. The chatbot must:
- Retrieve accurate clauses from both policies and distinguish **Essential** vs. **Comprehensive**.
- Understand multi-turn follow-up questions (e.g., `1600cc` → `2200cc` → total deductible).
- Refuse unsupported questions instead of inventing facts.
- Display exact supporting policy extracts in an expandable **"View Policy Reference"** section.

## 3. Key Features
- **Structure-Aware PDF Ingestion**: Extracts prose and Section 2 tables into Markdown without duplicating table cells.
- **Exact Semantic Retrieval**: L2-normalized `all-MiniLM-L6-v2` embeddings indexed with **FAISS `IndexFlatIP`**.
- **Conversational Memory & Query Rewriting**: Sliding-window history (last 6 messages) + contextual query rewriting for follow-ups.
- **Strict Grounding & Quote Verification**: Pydantic `PolicyResponse` schema + programmatic `verify_source_quote` check.
- **Multi-Question & Rate-Limit Resilience**: Adaptive `top_k` for multi-part queries and user-friendly handling of Groq HTTP 429 rate limits.

## 4. Technology Stack
- **Language**: Python 3.11+
- **PDF Extraction**: `pdfplumber`
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (pretrained, not fine-tuned)
- **Vector Index**: `faiss-cpu` (`IndexFlatIP`)
- **LLM API**: Groq (`openai/gpt-oss-120b` via `groq` SDK, not fine-tuned)
- **Validation**: `pydantic`
- **UI**: `streamlit`
- **Testing**: `pytest`

## 5. System Architecture

```mermaid
flowchart TD
    A["Policy PDFs (data/)"] --> B["PDF Ingestion (src/ingest.py - pdfplumber)"]
    B --> C["Structure-Aware Chunker (src/chunker.py)"]
    C --> D["Embedder (all-MiniLM-L6-v2, L2-normalized)"]
    D --> E["FAISS IndexFlatIP (src/retriever.py)"]

    U["User Query (app.py)"] --> M["Sliding-Window Memory (src/memory.py)"]
    M --> R["Contextual Query Rewriter (src/generator.py)"]
    R --> E
    E -->|"Top-K Chunks"| G["Grounded LLM Generator (Groq openai/gpt-oss-120b)"]
    M --> G
    G --> P["Pydantic PolicyResponse Validation"]
    P --> V["verify_source_quote() Check"]
    V -->|"Supported + Verified"| UI["Streamlit Reply + View Policy Reference"]
    V -->|"Unsupported / Unverified"| REF["Safe Unsupported Response"]
```

## 6. Detailed Working Pipeline
1. On startup (`@st.cache_resource` in `app.py`), `load_all_policies("data")` extracts all PDF pages with metadata.
2. `chunk_structure_aware` splits pages into section-aware chunks and builds a FAISS `IndexFlatIP` index via `Embedder`.
3. When a user sends a message, `rewrite_query` resolves implicit follow-up references using `ConversationMemory`.
4. `FaissRetriever.retrieve` fetches the top-K chunks (expanding `k` to `8` for multi-question messages).
5. `GroqPolicyGenerator.generate_answer` produces structured JSON, validated by Pydantic and `verify_source_quote`.
6. The Streamlit UI renders the reply and, when `is_supported` is `True`, displays the verified extract inside **"View Policy Reference"**.

## 7. Document Ingestion and Chunking
- **`src/ingest.py`**: Uses `pdfplumber` to detect table bounding boxes (`SECTION 2: DEDUCTIBLES & DISCOUNTS`), convert tables to Markdown, filter table bounding boxes out of body text to prevent duplication, strip detached bullet-only lines, and infer `policy_name` / `policy_code` from the header and filename.
- **`src/chunker.py`**: Splits on `SECTION \d+:` boundaries, keeps tables and short sections atomic, splits long sections at bullet/paragraph boundaries (with 1-bullet overlap while preventing duplicate or `<30`-character chunks), and prepends `[Policy: ... | Page ... | Section ...]` to every chunk.

## 8. Embedding Generation (`all-MiniLM-L6-v2`)
`src/embedder.py` wraps the pretrained `sentence-transformers/all-MiniLM-L6-v2` model (384 dimensions) with `normalize_embeddings=True` so every chunk and query vector has unit L2 norm. No custom embedding fine-tuning is performed.

## 9. FAISS Retrieval (`IndexFlatIP` Cosine Similarity)
`src/retriever.py` stores normalized `float32` chunk vectors in `faiss.IndexFlatIP(384)`. Because all vectors are L2-normalized, inner product equals exact cosine similarity.

## 10. Conversational Memory and Contextual Query Rewriting
`src/memory.py` maintains a bounded **sliding window** (`max_messages=6`, i.e., the last 3 user–assistant turns). Before retrieval, `rewrite_query` delegates to `GroqPolicyGenerator.rewrite_query` to resolve implicit references (such as *"in total"* or *"what about..."*) into standalone search queries while keeping FAISS dedicated strictly to document retrieval.

## 11. LLM Integration (`Groq` + `openai/gpt-oss-120b`)
`src/generator.py` uses the existing `openai/gpt-oss-120b` model via the Groq API (`temperature=0.0`, JSON object mode). No model weights were trained or fine-tuned. Transient HTTP 429 rate limits perform a single brief retry before raising `ServiceRateLimitError`, which `app.py` catches to display a friendly warning without a traceback.

## 12. Structured Responses and Source Quote Verification
Every response is validated against `PolicyResponse(reply: str, source_quote: str, is_supported: bool)`. `verify_source_quote` normalizes whitespace, Unicode punctuation, and Markdown table pipes, and verifies that every verbatim quote segment in `source_quote` exists inside the retrieved chunks.

## 13. Hallucination Prevention and Unsupported-Question Handling
- System prompt forbids inventing prices, deductibles, or coverage conditions.
- If `is_supported` is `False` or `verify_source_quote` fails, the chatbot returns `"The supplied policy documents do not provide information about this."` with `source_quote=""` and `is_supported=False`.

## 14. Project Directory Structure
```text
Drivesafe_RAG/
├── data/
│   ├── Drive-Safe-Comprehensive-Policy.pdf
│   └── Drive-Safe-Essential-Policy.pdf
├── eval/
│   ├── eval_dataset.json
│   ├── mandatory_conversation_log.json
│   └── mandatory_conversation_log.md
├── scripts/
│   └── run_mandatory_conversation.py
├── src/
│   ├── __init__.py
│   ├── chunker.py
│   ├── embedder.py
│   ├── evaluate.py
│   ├── generator.py
│   ├── ingest.py
│   ├── memory.py
│   ├── pipeline.py
│   └── retriever.py
├── tests/
│   ├── test_eval_memory.py
│   ├── test_generator.py
│   ├── test_ingest_chunker.py
│   └── test_retriever.py
├── app.py
├── render.yaml
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 15. Local Installation Instructions
```bash
git clone <your-repo-url>
cd Drivesafe_RAG
python -m venv .venv
# Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 16. Environment Variable Configuration
Copy `.env.example` to `.env` and set your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```
Never commit `.env` or `.streamlit/secrets.toml` to version control.

## 17. How to Run the Application
```bash
streamlit run app.py
```

## 18. Render Deployment Instructions
This repository includes `render.yaml` for deploying as a **Render Web Service**:
1. Push the repository to GitHub (ensure `data/*.pdf` is included and `.env` is excluded).
2. In Render, click **New + → Web Service** and connect your GitHub repository.
3. Configure:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`
4. Under **Environment**, add secret `GROQ_API_KEY`.
5. Deploy. On first boot, Render downloads `all-MiniLM-L6-v2` (~80 MB) and builds the in-memory FAISS index from `data/`.

## 19. Testing and Evaluation

### Automated Unit Tests
Run without live Groq API calls:
```bash
pytest tests/ -v
```
*(Note: On Windows terminals where `pytest` stdout capture conflicts with `tqdm`/`colorama`, run `pytest tests/ -v -s`.)*

### Retrieval Evaluation (`python -m src.evaluate`)
Evaluated on `eval/eval_dataset.json` (8 labelled queries):

| Chunking Strategy | K | MRR | Recall@K | Precision@K |
| :--- | :---: | :---: | :---: | :---: |
| **Structure-Aware** | 3 | **1.000** | **0.938** | **0.542** |
| **Structure-Aware** | 4 | **1.000** | **0.938** | **0.406** |
| Fixed-Size (`500 / 100`) | 3 | 0.688 | 0.688 | 0.417 |
| Fixed-Size (`500 / 100`) | 4 | 0.688 | 0.688 | 0.312 |

### Genuine Development Failure & Resolution
- **Failure**: Initial PDF extraction produced detached bullet-only lines (`•\n•\n•...`) at the bottom of Page 2, causing `_split_long_section` to emit `•`-only noise chunks and near-duplicate `SECTION 5` chunks that crowded out Top-4 retrieval. In addition, follow-up query rewriting skipped implicit references, single-substring quote verification rejected valid cross-policy quotes, and multi-question inputs overflowed `top_k=4`.
- **Resolution**:
  - Stripped detached bullet-only lines in `src/ingest.py` and prevented duplicate/tiny sub-chunks in `src/chunker.py`.
  - Increased `rewrite_query` `max_tokens` to `300` with a few-shot example in `src/generator.py`.
  - Updated `verify_source_quote` to verify multi-line/`...`-separated verbatim segments across policies.
  - Added adaptive `top_k >= 8` and multi-part answering instructions for multi-question prompts.

## 20. Known Limitations
- **Free-Tier API Quotas**: Groq's free tier enforces tokens-per-minute and daily request limits; when exhausted, the UI displays a friendly rate-limit notice until quota resets.
- **Cold-Start Memory/Time on Free Hosting**: Render's free tier sleeps after inactivity and re-downloads/loads `all-MiniLM-L6-v2` + PyTorch on cold start (~512 MB RAM tight; Starter tier recommended for production).
- **Small Static Corpus**: Currently loads PDFs from `data/` at startup rather than supporting runtime file uploads.

## 21. Future Improvements
- Add hybrid BM25 + FAISS retrieval for exact alphanumeric code lookups (e.g., policy codes or helpline numbers).
- Persist the FAISS index to disk to reduce cold-start latency.
- Add automated RAGAS/faithfulness evaluation alongside retrieval metrics.
