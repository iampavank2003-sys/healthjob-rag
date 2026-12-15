# 🩺 Healthcare Job Matcher (RAG + AI agent)

An app that matches a candidate profile to healthcare job postings. It has two modes:

- **Agent:** the LLM decides its own next step. It searches, searches again if needed, asks the candidate a question when the profile is too vague, and checks every requirement of a job before recommending it.
- **Standard RAG:** one search in a vector database, then one explanation that uses only the retrieved postings.

**Live demo:** https://healthjob-rag-bypavank.streamlit.app/

## How the agent works
The agent (`agent.py`) runs in a loop. On each turn the model chooses one or more tools with Gemini function calling:

| Tool | What it does |
|---|---|
| `search_jobs` | Semantic search in ChromaDB, with optional city and category filters |
| `ask_candidate` | Pauses the run and asks the candidate a question (at most 2) |
| `get_requirements` | Reads the list of requirements in one posting |
| `submit_matches` | Finishes, marking every requirement as shown or not shown |

The final answer is checked in code before it is accepted. The agent can only recommend jobs it has read, must cover every requirement, and must quote the candidate's own words as evidence. If a check fails, the errors go back to the model so it can correct itself. A run is limited to 10 model calls.

The checks confirm that a quote is real, not that it proves the requirement. That judgement is still made by the LLM.

## How standard RAG works
1. **Ingest** (`ingest.py`): job postings from `data/jobs.json` are converted into embeddings (all-MiniLM-L6-v2) and stored in a Chroma vector database.
2. **Retrieve** (`search.py`): the candidate profile is embedded and the closest postings are returned by cosine similarity.
3. **Generate** (`generate.py`): the retrieved postings are passed to a Gemini model with a prompt that restricts it to the provided context. Two prompt versions are included:
   - `v1`: explains why each job fits or does not fit
   - `v2`: ranks the jobs and lists one missing requirement per job
   The script retries on server errors and falls back across several models.
4. **App** (`app.py`): a Streamlit interface for both modes.

## Tech stack
Python, ChromaDB, sentence embeddings (all-MiniLM-L6-v2), Google Gemini API with function calling, Streamlit

## Run locally
```
pip install -r requirements.txt
python ingest.py
python search.py "ICU nurse with ventilator experience"
set GEMINI_API_KEY=your-key        # Windows (use export on Mac/Linux)
python generate.py "ICU nurse with ventilator experience"
python agent.py "ICU nurse with ventilator experience"
python -m unittest test_agent        # offline tests, no API calls
streamlit run app.py
```
Get a free API key at https://aistudio.google.com/apikey. Never commit your key.

## Results
- **Agent:** 18 candidate profiles with the real model (mostly `gemini-3.5-flash-lite`), one run each. The right job came first in 18/18 (including one profile where no job fits), the agent asked a question only when the profile was vague in 15/15, and it flagged a known missing requirement in 11/11. It used 3.6 model calls per run on average. 12 of the profiles were used while improving the instructions; the 6 added afterwards all passed too. Small sample, and I wrote the profiles and postings for this demo, so real-world results would be lower.
- **Retrieval:** 35 test queries over a 40-posting sample dataset, 100% Top-1 and Top-3 accuracy. Queries and postings were written for this demo, so wording overlaps and real-world accuracy would be lower.
- **Prompt comparison:** on 10 test queries, both prompts named the correct job every time. In my manual quality scoring (1-5), v1 (fit explanation) averaged 5.0 and v2 (ranking plus missing requirements) averaged 4.0. v2 sometimes reported no missing requirements when the posting listed requirements the candidate profile did not show. Small sample, single rater.
- Raw results are in the `evaluation/` folder.

## Data
`data/jobs.json` is a small **sample dataset** of 40 healthcare job postings (including many similar roles) written for this demo. It is not real job data.

## Project structure
```
app.py            Streamlit web app
ingest.py         builds the vector database
search.py         retrieval
generate.py       LLM answer generation, two prompt versions
agent.py          the agent: tools, loop and answer checks
test_agent.py     offline tests for the agent
eval_retrieval.py, compare_prompts.py, eval_agent.py   evaluation scripts
evaluation/       raw evaluation results
list_models.py    lists Gemini models available to your key
data/jobs.json    sample job postings
```

## Author
Pavan K, [GitHub](https://github.com/iampavank2003-sys), [LinkedIn](https://www.linkedin.com/in/pavan-k2003)
