# Deep Research Agent

A LangGraph multi-agent research system: scoping and clarification, a supervisor that delegates parallel researchers, Tavily-backed web search, and a final markdown report. This repository uses a single Python package under `src/deep_research_agent/`, CLI and Streamlit entry points, and `.env` support for configuration.

**Repository:** [github.com/SumedhaUmesh/DeepResearch](https://github.com/SumedhaUmesh/DeepResearch)

## Setup

```bash
git clone https://github.com/SumedhaUmesh/DeepResearch.git
cd DeepResearch
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
# optional editable install:
pip install -e .
```

Copy `keys.env.example` to `.env` and set your keys, **or** add a local `keys.py` that sets `os.environ[...]` (keep it out of git), **or** export variables in your shell.

## Run

**CLI** (`run_research.py` adds `src/` on `sys.path` if you have not installed the package):

```bash
python run_research.py "Your research question here"
```

**Streamlit:**

```bash
streamlit run streamlit_app.py
```

## Layout

| Path | Purpose |
|------|---------|
| `src/deep_research_agent/` | Graphs, prompts, tools, state |
| `run_research.py` / `streamlit_app.py` | Entry points |
| `keys.env.example` | Environment variable template |

## Contributing and releases

Do not commit real secrets (`keys.py`, `.env`). Prefer linking demo media from external hosting instead of committing very large binary files to git.

Add a `LICENSE` file when you publish this project under a specific license.
