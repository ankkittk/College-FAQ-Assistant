# College FAQ Assistant

This is a simple Agentic AI project built as part of the Agentic AI course.

The goal is to answer common college-related questions like attendance rules,
exam schedules, fees, library usage, etc., using a structured knowledge base.

Unlike a normal chatbot, this project uses a step-by-step agent pipeline
(memory → routing → retrieval/tool → answer → evaluation).

---

## What the project does

- Answers questions from a local knowledge base
- Uses embeddings + ChromaDB for retrieval
- Maintains conversation memory within a session
- Uses a datetime tool for time-related queries
- Checks if its answer is correct (basic self-evaluation)

---

## Architecture (simple view)

User → memory → router → retrieve / tool / skip → generate → eval → save

Note: The node is called "generate" instead of "answer" because
"answer" is a reserved key in newer versions of LangGraph.

---

## Tech stack

- Python
- LangGraph
- ChromaDB
- sentence-transformers
- Groq API (LLM)
- Streamlit
- python-dotenv

---

## Project structure

college-faq-agentic/
├── agent.py
├── capstone_streamlit.py
├── kb.json
├── requirements.txt
├── .env.template
└── README.md

---

## Setup

1. Install Python 3.12

2. Create virtual environment

Windows:
py -3.12 -m venv venv
venv\Scripts\activate

Mac/Linux:
python3.12 -m venv venv
source venv/bin/activate

3. Install dependencies

pip install -r requirements.txt

4. Add Groq API key

Create .env file:

GROQ_API_KEY=your_key_here

---

## Run the project

streamlit run capstone_streamlit.py

Open in browser:
http://localhost:8501

---

## How it works (basic idea)

1. User asks a question
2. Router decides what to do
3. If needed, retrieve info from KB
4. LLM generates answer
5. System checks if answer is valid
6. Final answer is returned

---

## Limitations

- Uses simple evaluation (not RAGAS)
- Data is stored in-memory
- Limited to FAQ-type queries

---

## Possible improvements

- Add web search tool
- Use persistent database
- Improve evaluation with RAGAS

---

## Stop the app

Press Ctrl + C in terminal
