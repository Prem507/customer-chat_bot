# AI Projects Portfolio — Setup Guide

Four production-ready Streamlit apps powered by OpenAI API.

---

## Prerequisites

- Python 3.9+
- An OpenAI API key → https://platform.openai.com/api-keys

---

## Project 1 — PDF Question Answering (RAG)

**Stack:** LangChain · FAISS · OpenAI Embeddings · Streamlit

```bash
cd project1_pdf_rag
pip install -r requirements.txt
streamlit run app.py
```

**How it works:**
1. Upload a PDF → split into overlapping chunks
2. Embed each chunk with `text-embedding-ada-002`
3. Store embeddings in a FAISS vector index
4. On each question: embed query → cosine search → retrieve top-k chunks
5. Feed chunks + question to GPT as context (RAG)

---

## Project 2 — Resume Chatbot

**Stack:** OpenAI Chat API · spaCy NLP · Streamlit

```bash
cd project2_resume_chatbot
pip install -r requirements.txt
python -m spacy download en_core_web_sm
streamlit run app.py
```

**How it works:**
1. Paste resume text → regex section extractor + spaCy NLP skill extraction
2. Structured resume summary is injected into system prompt
3. Choose a persona (recruiter, HR, coach) to shape the bot's perspective
4. Ask questions or use quick-ask buttons

---

## Project 3 — Text Summarization App

**Stack:** OpenAI Chat API · Prompt Engineering · Streamlit

```bash
cd project3_summarizer
pip install -r requirements.txt
streamlit run app.py
```

**How it works:**
- Prompt is dynamically constructed from sidebar controls:
  - **Length**: 5 levels from 1-2 sentences to comprehensive
  - **Tone**: Neutral / Formal / Casual / Technical / Executive / Journalistic
  - **Format**: Paragraphs / Bullets / Numbered / TL;DR / Headline+Bullets / Q&A
  - **Focus area**: Optional custom instruction
  - **Language**: 6 output languages
- Shows word count reduction and token usage stats
- Keeps a history of last 5 summaries

---

## Project 4 — AI Customer Support Chatbot

**Stack:** OpenAI Chat API · Regex Intent Detection · Streamlit

```bash
cd project4_support_bot
pip install -r requirements.txt
streamlit run app.py
```

**How it works:**
1. Choose industry (E-commerce / SaaS / Banking / Healthcare / Telecom / Travel)
2. System prompt is built with industry-specific knowledge and tone
3. Each user message is classified using regex patterns:
   - **Intent**: order_tracking, billing, escalation, technical_issue, etc.
   - **Sentiment**: Positive / Negative / Urgent / Neutral
4. After N turns or on escalation request → auto-handoff with ticket ID

---

## Quick start (all projects)

```bash
# Clone or unzip all projects
export OPENAI_API_KEY="sk-..."

# Run any project
cd project1_pdf_rag && streamlit run app.py
```

Each app reads `OPENAI_API_KEY` from the environment **or** lets you paste it in the sidebar.

---

## File structure

```
├── project1_pdf_rag/
│   ├── app.py
│   └── requirements.txt
├── project2_resume_chatbot/
│   ├── app.py
│   └── requirements.txt
├── project3_summarizer/
│   ├── app.py
│   └── requirements.txt
├── project4_support_bot/
│   ├── app.py
│   └── requirements.txt
└── README.md
```
