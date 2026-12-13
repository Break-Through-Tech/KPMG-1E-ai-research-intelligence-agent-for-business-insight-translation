# AI Research Intelligence Agent

A retrieval-augmented, multi-agent system that reads new AI research from arXiv and turns it into cited, business-ready insights for KPMG's Trusted AI and advisory teams. Ask a question in plain English and get an answer where every claim links to a paper, section and page, checked by a reviewer agent before anyone sees it.

---

### 👥 **Team Members**

| Name | School | GitHub Handle | Contribution |
|------|--------|---------------|--------------|
| Bhagyesh Jethwani | University of Central Florida | @Babagesh | Embedding and retrieval layer (BGE, HyDE query expansion), Azure Functions API and GitHub Actions deploy, Azure OpenAI, Pinecone and Blob Storage setup, Streamlit cloud backend mode |
| Curtis Lu | University of Maryland | @CurtisLuu | arXiv fetcher, section-aware PDF chunker, automated data pipeline (`pipeline.py`), Pinecone ingestion and daily scheduled ingestion |
| Alessandra Uribe | Florida International University | @Alessandra005 | Top-k retrieval, chunk quality audit, retrieval evaluation, reviewer agent, validated multi-agent business insight workflow (`agents.py`) |
| Yvonne Liang | Boston University | @yvonnelxxxx | Retrieval and generation evaluation framework (`eval/`), front-office executive insight agent |
| Saad Amin | Virginia Tech | @saadcoder28 | Streamlit demo app (Ask, Fetch papers and Evaluation tabs), arXiv metadata backfill for source cards, final presentation and README |
| Amanda Gantugs | California State University, Long Beach | @AmandaG421 | Prototype notebook and prompt engineering experiments |
| Sadia Mohd Doha | Columbia University | @sadiamohddoha | Final presentation and project documentation |
| Jenna Hunte | Break Through Tech | @jehunte | AI Studio Coach, Break Through Tech |
| AJ Jeter | KPMG | @ajeter-challengeadvisor | Challenge Advisor, KPMG |

---

## 🎯 **Project Highlights**

- Built an end-to-end RAG system that answers plain-English questions about AI research with citations to the exact paper, section and page.
- Designed a four-agent workflow (retriever, analyst, reviewer, insight agent) that **fails closed**: if an answer can't be verified, nothing is released.
- Added a relevance cutoff so the agent says "no relevant research found" instead of guessing on off-topic questions.
- Automated a daily pipeline that fetches new arXiv papers, cleans and chunks them, and adds them to a shared Pinecone index.
- Deployed to the cloud with Azure Functions, Azure OpenAI embeddings, Blob Storage and Pinecone, with CI/CD through GitHub Actions.
- Built a 24-question benchmark. In our evaluation runs, answers were 100% faithful to their sources with 100% valid citations, and retrieval ranked the correct paper first.
- Delivered both stretch goals: a web front end for stakeholders and a benchmark dataset for retrieval accuracy.

---

## 👩🏽‍💻 **Setup and Installation**

### Clone the repository

```bash
git clone https://github.com/Break-Through-Tech/KPMG-1E-ai-research-intelligence-agent-for-business-insight-translation.git
cd KPMG-1E-ai-research-intelligence-agent-for-business-insight-translation
```

### Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements-local.txt   # full local setup: cloud deps + Chroma, BGE model, Streamlit
# or
pip install -r requirements.txt         # cloud-only deps (what the Azure Function App uses)
```

### Configure environment variables

```bash
cp .env.example .env
```

Key settings in `.env`:

| Variable | Purpose |
|----------|---------|
| `GEMINI_API_KEY` | Answer generation, reviewer and insight agents (`gemini-3.5-flash-lite`) |
| `VECTOR_BACKEND` | `pinecone` (default, cloud) or `chroma` (local) |
| `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_KEY` | Cloud embeddings (`text-embedding-3-small`) |
| `PINECONE_API_KEY`, `PINECONE_INDEX` | Shared cloud vector index |
| `BACKEND_API_URL` | Points the Streamlit app at the deployed Azure Function API |

Never commit `.env`. It is already in `.gitignore`.

### Data

Papers come from arXiv's cs.AI category. The 5 starter PDFs are in `data/`, with their metadata in `data/arxiv_metadata.jsonl` and the processed chunks in `chunks/`.

```bash
python pipeline.py --category cs.AI --days 7 --keyword "agents"   # fetch, chunk and ingest new papers
python ingest.py                                                   # rebuild the local Chroma index from chunks/
```

### Run the app

```bash
streamlit run streamlit_app.py
```

The app has three tabs:
- **Ask:** question → cited answer → reviewer check → source cards (paper, authors, date, section, pages, PDF link), with an optional executive insight view.
- **Fetch papers:** pulls new arXiv papers through `pipeline.py` with live logs.
- **Evaluation:** benchmark metrics and sample results from `eval/results/`.

### Run the tests and evaluation

```bash
pytest
python eval/run_eval.py      # retrieval + generation metrics on the benchmark
```

---

## 🏗️ **Project Overview**

### Break Through Tech AI Program

This project was built in Break Through Tech AI Studio, where fellows work with an industry partner on a real-world machine learning challenge over a semester.

### Host Company and Business Objective

The project was sponsored by **KPMG's Trusted AI team**. AI research is published faster than any team can read, and general-purpose chatbots often make up answers or sources on technical questions. KPMG asked us to build an agent that finds relevant research, summarizes what it found, and translates it into business insight that consultants can trust and defend in front of a client.

**Primary users:** KPMG advisory and Trusted AI team members who need to understand what new AI research means for their clients but don't have time to read papers.

**Success criteria (from KPMG):** retrieval relevance, summary quality, business usefulness, and human review before any output is used.

### Business Impact

- **Faster:** a cited answer in under a minute instead of reading papers end to end. Response time was about 30 to 60 seconds in testing; time saved versus manual research has not yet been measured.
- **Trustworthy:** every claim traces to a paper and page, and unsupported answers are blocked.
- **Always current:** new arXiv papers are ingested every morning automatically.
- **Consistent:** every insight follows the same structure: business relevance, opportunities, risks, industries, recommended actions, research maturity and confidence.

---

## 📊 **Data Exploration**

### Dataset

- **Source:** arXiv cs.AI research papers (PDFs plus metadata: title, authors, publication date, category, PDF link).
- **Starter corpus:** 5 papers from August 2026, 104 pages, covering model routing costs, AI benchmarks for algorithm design (AI4AI-Bench), learning workflows from computer use, travel demand forecasting, and medical report explanation.
- **After processing:** 136 searchable chunks across 79 detected sections.
- **Cloud index:** about 20 papers ingested into Pinecone through the automated pipeline by the end of the project.
- **Ongoing:** the daily pipeline can pull many more papers by category, date range and keyword.

### Data Preparation

1. **Fetch** PDFs and metadata from the arXiv API (`fetch_arxiv.py`).
2. **Strip noise** with `pdfplumber`: drop running headers and footers that repeat across pages, filter figure, table and footnote text by font size, and exclude References and Acknowledgements sections.
3. **Split by section** so every chunk keeps its section label and page range for precise citations. Long sections are split into windows.
4. **Tag** each chunk with authors, date and PDF link (`backfill_arxiv_metadata.py` fills in metadata that was missing from the first ingest).
5. **Embed and index** into Chroma locally or Pinecone in the cloud.

### Exploratory Data Analysis

From our chunk audit (`reports/chunk_audit.json`):

| Finding | Detail |
|---------|--------|
| Chunk size | Most chunks are 300 to 500 words (median 323): enough context to answer, small enough to cite one section |
| Noise removed | 1,502 lines of figure, table, footnote and header text that would have matched queries on keywords alone |
| Long sections | 75 of 136 chunks came from sections too long to keep whole |
| Duplicates | 0 duplicate chunks; 9 overly long chunks flagged for review |
| Metadata gap | Authors, dates and PDF links were missing until we backfilled them from arXiv |

Chunks per paper: model routing (39), learning from computer use (29), travel demand agents (27), AI4AI-Bench (26), medical report explainer (15).

---

## 🧠 **Model Development**

### Solution Architecture

Two pipelines share one Pinecone index:

**Answering a question (on demand)**
```
User → Streamlit app → Azure Functions /api/query → Agents (Gemini) ↔ Pinecone
```

**Keeping the library fresh (daily, 6:00 UTC)**
```
Azure timer trigger → arXiv API → dedupe (skip papers already in Blob Storage) → chunk → embed (Azure OpenAI) → upsert to Pinecone + archive PDFs in Blob Storage
```

GitHub Actions redeploys the Function App on every merge to `main`.

### Multi-Agent Workflow (`agents.py`)

1. **Retriever:** finds the top 5 chunks. If even the closest one is too far away (above the relevance cutoff), it stops and returns "No relevant research found."
2. **Analyst:** drafts an answer where every claim cites a numbered source.
3. **Reviewer:** checks every claim and citation against the sources. If the draft fails, the analyst gets one retry with the reviewer's feedback. If it still fails, nothing is released.
4. **Insight agent:** turns only a validated answer into a structured business insight (summary, relevance, opportunities, risks, industries, recommended actions, maturity, confidence). Every claim must cite a real source, which is checked in code.

A person approves the insight before it is used.

### Models and Technologies

| Component | What we tried | Final choice | Why |
|-----------|---------------|--------------|-----|
| Embeddings | BGE-base-en-v1.5 (local), Azure OpenAI text-embedding-3-small | text-embedding-3-small | Same retrieval accuracy, much clearer separation of off-topic questions |
| Vector store | ChromaDB (local), Pinecone | Pinecone | One shared cloud index for the team and the daily job |
| Retrieval | Plain top-k cosine search, HyDE query expansion | Top-k, k = 5 | Slightly more accurate than HyDE and much faster |
| Language model | Gemini 3.5 Flash-Lite | Gemini 3.5 Flash-Lite | Fast and low cost for drafting, reviewing and insights |
| Guardrails | Reviewer agent, relevance cutoff | Both | Block unsupported claims and off-topic guesses |
| Serving | Streamlit, Azure Functions | Both | Browser UI plus a cloud API |

### Evaluation Strategy

There's no ground-truth dataset for "the best research answer," so we built one. `eval/benchmark_questions.json` has 24 questions: 20 business questions written the way a consultant would ask them (method, benchmarking, cost, workflow, privacy), each mapped to the paper and section that should answer it, plus 4 off-topic probes.

- **Retrieval:** paper and section Hit@k, Precision@k, Recall@k, MRR, and cosine distance for relevant vs. off-topic questions.
- **Faithfulness:** is every claim supported, and is every citation real? Judged by the reviewer agent.
- **Usefulness:** answer relevance and business quality on a 1 to 5 scale against fixed rubrics.

---

## 📈 **Results & Key Findings**

### Results

| Metric | Result |
|--------|--------|
| Answers faithful to sources | 100% |
| Citations valid | 100% |
| Citation coverage | 95% |
| Answer relevance (1 to 5) | 5 |
| Business quality (1 to 5) | 3 |
| Right paper ranked first (paper Hit@1) | 1.00 |
| Right paper in top 5 (paper Precision@5) | 0.93 |
| Right section in top 5 (section Hit@5) | 1.00 |
| Section MRR | 0.53 |
| Search time per query | 0.07 s |

> Note: the committed generation metrics are from a 3-question run. On the full benchmark with the cloud embedding model, paper Hit@1 and section Hit@5 were both 0.90.

### Refusing off-topic questions

| Embedding model | Worst relevant question | Closest off-topic question | Gap |
|-----------------|------------------------|----------------------------|-----|
| BGE-base (local) | 0.464 | 0.485 | 0.02 |
| text-embedding-3-small (cloud) | 0.61 | 0.73 | 0.12 |

Distances are cosine distance (lower means more similar). The cloud model's clear gap let us set a cutoff of about 0.67: anything farther stops before generation. Example: "What's the best pizza place in New York?" returns "No relevant research found in the corpus for this question."

### Key Findings

1. **Simple retrieval beat the fancy trick.** Plain top-k search was slightly more accurate than HyDE and much faster.
2. **Finding the paper is easy; finding the exact section is harder.** The right paper ranked first every time, but the right section ranked first only a third of the time.
3. **Accuracy wasn't the gap, business framing was.** Answers were fully faithful but scored 3 out of 5 for business quality, which is why we built the insight agent.
4. **The embedding model decides whether the system can say "I don't know."** Switching models widened the relevant vs. off-topic gap from 0.02 to 0.12.
5. **Clean data matters as much as the model.** Removing noise and backfilling metadata is what made precise citations possible.

### Example Output

**Question:** "What is AI4AI-Bench and what does it tell us about LLM agents designing algorithms?"

- **What the study found:** AI agents scored 0.166 on average where the existing method scores 0.1. Of 263 submissions that changed anything, 141 never changed how the model learns. [Chi et al., AI4AI-Bench, arXiv 2608.20318]
- **Why it matters:** more code and compute don't automatically mean real improvement.
- **What KPMG could consider:** ask teams to name the improvement they claim, then verify it on a held-out test before scaling.

### Responsible AI

- **Accuracy:** reviewer agent, relevance cutoff and confidence labels. The workflow fails closed.
- **Privacy and security:** only public arXiv papers, no client or personal data. API keys live in Azure settings, never in code.
- **Human in the loop:** a person approves insights before use, and actions are phrased as suggestions, not findings.

---

## 🚀 **Next Steps**

### Current Limitations

- Small starter corpus; limited cloud resources kept us from running the full pipeline across all recent research.
- The full 24-question benchmark still needs to be rerun on the cloud version.
- Free-tier API rate limits, and responses take about 30 to 60 seconds.
- Time saved versus manual research has not been measured yet.

### Future Enhancements

1. **Grow the library:** let the daily ingestion run and scale from about 20 papers to hundreds on topics KPMG cares about.
2. **Prove it at scale:** rerun the full benchmark on the cloud version and gate every change with automated tests.
3. **Pilot with real users:** give a small group of KPMG associates the web app, collect feedback and measure time saved.
4. **Later:** date and topic filters, a weekly "what's new" digest, topic alerts, export to slides, and better section-level ranking.

### What We Learned

- KPMG gave us a direction, not a spec, so we had to define what "good" meant and build a way to measure it.
- The model was the easy part. Most of the work was cleaning PDFs, fixing data and setting up the cloud.
- With seven people on one codebase, branches and pull requests kept us from breaking each other's work, especially since every merge to `main` auto-deploys.

---

## 🗂️ **Repository Structure**

| Path | What it does |
|------|--------------|
| `fetch_arxiv.py`, `pipeline.py`, `ingestion.py` | Fetch papers from arXiv, run the automated pipeline, ingest to Pinecone |
| `chunk.py`, `backfill_arxiv_metadata.py` | Section-aware PDF chunking and metadata backfill |
| `embed.py`, `azure_embed.py`, `store.py`, `ingest.py` | Embeddings and vector store (Chroma or Pinecone) |
| `retrieve.py` | Query embedding, optional HyDE, top-k search |
| `generate.py`, `reviewer_agent.py`, `agents.py`, `front_office_agent.py` | Cited generation, reviewer, multi-agent workflow, executive insights |
| `function_app.py` | Azure Functions: `/api/query`, `/api/health`, daily ingestion timer |
| `streamlit_app.py` | Web app |
| `eval/` | Benchmark questions, evaluation scripts and results |
| `reports/chunk_audit.json` | Chunk quality audit |
| `notebooks/arxivprototype.ipynb` | Original prototype |
| `test_*.py` | Unit tests |

---

## 📝 **License**

This project was created for educational purposes as part of Break Through Tech AI Studio in collaboration with KPMG.

---

## 📄 **References**

- arXiv cs.AI: https://arxiv.org/list/cs.AI/recent
- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020)
- Gao et al., *Precise Zero-Shot Dense Retrieval without Relevance Labels* (HyDE, 2022)
- BAAI bge-base-en-v1.5: https://huggingface.co/BAAI/bge-base-en-v1.5
- Azure Functions, Azure OpenAI and Pinecone documentation

---

## 🙏 **Acknowledgements**

Thank you to:

- **AJ Jeter (Agnieszka Jeter)** and the **KPMG Trusted AI team** for sponsoring the project and providing business context.
- **Abhinav Raghunathan**, KPMG AI + Data Labs, for project guidance, evaluation support and domain expertise.
- **Jenna Hunte**, our AI Studio Coach, for guiding us all semester.
- **Break Through Tech AI Studio** leadership, teaching assistants and program staff for mentorship and support.
