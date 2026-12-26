# Verdict AI

**Research. Verify. Discover.**

Verdict AI is an AI-powered research and fact-verification
assistant built with Python, LangGraph and Google Gemini.

It investigates factual claims, retrieves information from
multiple external sources, evaluates supporting evidence and
provides structured conclusions with traceable citations.

Users can continue investigations across multiple conversations
and revisit previous research through persistent local storage.

## Key Features

- Automated research using Tavily and Wikipedia.
- Conditional workflow routing based on user intent.
- Evidence-based fact verification.
- Source-linked quotation validation.
- Structured AI outputs using Pydantic.
- Automatic research retry when evidence is insufficient.
- Conservative handling of uncertain future predictions.
- Persistent conversation history using SQLite.
- Interactive Streamlit interface with investigation progress.
- Offline automated testing with mocked external services.

## Supported Assessment Types

| Assessment | Description |
|---|---|
| TRUE | Available evidence supports the claim |
| FALSE | Available evidence contradicts the claim |
| MISLEADING | The claim is partially accurate or lacks important context |
| INSUFFICIENT EVIDENCE | Available evidence cannot establish a reliable conclusion |
| RESEARCH SUMMARY | Evidence-based summary of an open-ended research topic |

## Full LangGraph workflow

The [graph builder](agent/graph.py) connects five nodes. START and END mark the
boundaries of one turn. Dotted arrows show decisions and solid arrows show
steps that always follow one another.

```mermaid
flowchart TD
    entry([START])
    finish([END])
    analyzer["Analyzer"]
    investigator["Investigator"]
    evaluator["Evaluator"]
    responder["Responder"]
    retry["Retry"]
    entry --> analyzer
    analyzer -. Research needed .-> investigator
    analyzer -. Direct reply .-> responder
    investigator --> evaluator
    evaluator -. Eligible for one retry .-> retry
    evaluator -. No retry .-> responder
    retry --> investigator
    responder --> finish
    classDef stage fill:#112B45,stroke:#63809A,color:#FFFFFF
    classDef boundary fill:#E1F5EF,stroke:#006A5B,color:#006A5B
    classDef repeatNode fill:#006A5B,stroke:#299987,color:#FFFFFF
    class analyzer,investigator,evaluator,responder stage
    class entry,finish boundary
    class retry repeatNode
```

### What each node does

| Node | Responsibility |
|---|---|
| [Analyzer](agent/nodes.py) | Reads the question and recent messages, sets `needs_research` and `is_prediction`, and prepares a search query. |
| [Investigator](agent/nodes.py) | Calls [Tavily](tools/web_search.py) and then [Wikipedia](tools/wikipedia_search.py). It filters invalid results and removes duplicate URLs. |
| [Evaluator](agent/nodes.py) | Asks Gemini for a verdict or research summary. [Python checks](evidence.py) that each cited ID exists and its quotation appears in the retrieved text. |
| [Retry](agent/graph.py) | Increments `retry_count`, adds search terms to the query and returns to the investigator. |
| [Responder](agent/nodes.py) | Adds an answer to the conversation. Research answers include the assessment, explanation and available source links. |

### How the graph chooses a path

- **After analysis**, a greeting can go straight to the responder. A factual question goes to the investigator and then the evaluator.
- **After evaluation**, insufficient evidence can trigger one more search. The graph skips the retry for a flagged prediction, an evaluation failure or a turn that already retried. All other outcomes go to the responder.

### How state moves through the graph

Each node reads [AgentState](agent/state.py) and returns updates. For example,
the investigator writes `evidence` and the evaluator reads it to produce
`verdict`, `explanation` and `sources`. At the start of each turn, the analyzer
clears the previous research results and resets the retry counter. LangGraph's
`add_messages` retains the conversation.

## Evidence Validation

Verdict AI applies several safeguards to reduce unsupported
AI-generated conclusions.

1. Reject malformed URLs and empty evidence records.
2. Remove duplicate evidence URLs.
3. Assign identifiers to retrieved evidence.
4. Request supporting quotations from the evaluator.
5. Verify that each quotation occurs in its corresponding
   retrieved evidence excerpt.
6. Reject assessments with invalid or incomplete citations.
7. Return an insufficient-evidence result when appropriate.

Quotation matching improves citation traceability. Source
credibility, relevance and factual correctness still require
critical evaluation.

## Conversation Memory

Each investigation receives a unique thread ID.

LangGraph uses SQLite checkpoints to preserve conversation
state across interactions and application restarts.

Users can create new investigations and revisit previous
conversations through the sidebar.

The analyzer and conversational responder use the six most
recent messages to limit model context size.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| LangGraph | Stateful agent workflow and conditional routing |
| Google Gemini | Language understanding and evidence evaluation |
| LangChain Core | Message structures |
| Tavily | Web research |
| Wikipedia API | Encyclopedia research |
| Pydantic | Structured output validation |
| SQLite | Persistent investigation storage |
| Streamlit | Interactive web interface |
| unittest | Automated testing |

## Project Structure

```text
verdict-ai/
├── agent/
│   ├── __init__.py
│   ├── graph.py
│   ├── nodes.py
│   └── state.py
├── tools/
│   ├── __init__.py
│   ├── web_search.py
│   └── wikipedia_search.py
├── tests/
│   ├── __init__.py
│   ├── test_backend.py
│   ├── test_frontend.py
│   ├── frontend_fixtures.py
│   └── isolated_app.py
├── .streamlit/
│   └── config.toml
├── .env.example
├── .gitignore
├── app.py
├── chat.py
├── config.py
├── evidence.py
├── frontend.py
├── styles.css
├── test_gemini.py
├── requirements.txt
└── README.md
```

## Installation

### Prerequisites

- Python 3.13 recommended
- Git
- Google Gemini API key
- Tavily API key
- Internet connection for live research

Development environment: Windows with Python 3.13.14.

The following setup instructions use Windows PowerShell.

### 1. Clone the repository

```powershell
git clone https://github.com/Lai-1234/verdict-ai.git
Set-Location verdict-ai
```

### 2. Create a virtual environment

```powershell
python -m venv .venv
```

### 3. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 4. Configure environment variables

Obtain API credentials from the following providers.

- [Google AI Studio](https://aistudio.google.com/apikey)
- [Tavily](https://app.tavily.com/)

For a fresh installation, create a local environment file.

```powershell
Copy-Item .env.example .env
```

Replace the placeholders inside `.env` with your own keys.

```dotenv
GOOGLE_API_KEY=your_google_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

Keep API credentials private. Live API requests may consume
provider quotas or incur charges.

### 5. Launch the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address displayed in the terminal, typically
http://localhost:8501.

### Optional terminal interface

Run the terminal application from the project root.

```powershell
.\.venv\Scripts\python.exe chat.py
```

## Example Investigations

### Fact verification

> Do octopuses have three hearts?

### Common misconception

> Do humans only use 10 percent of their brains?

### Uncertain future prediction

> Will artificial intelligence replace all software engineers
> by 2030?

### Manufacturing research

> How is artificial intelligence transforming quality control
> in manufacturing?

### Contextual follow-up

> Which of these applications would be most suitable for
> small manufacturers with limited budgets?

Submit the follow-up within the same investigation to
demonstrate conversation memory.

## Automated Testing

The project includes 52 offline automated tests covering
evidence validation, backend behavior, graph routing and
frontend interactions.

| Test suite | Tests | Latest recorded result |
|---|---:|---|
| Evidence validation helpers | 9 | Passed |
| Backend nodes and graph | 28 | Passed |
| Frontend regression tests | 15 | Passed |
| Total | 52 | Passed |

Run each suite in a separate Python process.

### Backend tests

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_backend -v
```

### Frontend tests

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_frontend -v
```

Backend tests execute production node and routing logic
with mocked external model and search dependencies.

Frontend tests use controlled node replacements and temporary
SQLite storage.

The offline tests verify application behavior under controlled
conditions. Live model accuracy and external provider availability
require separate evaluation.

The optional `test_gemini.py` script performs a live API
connection check when executed directly.

## Design Decisions and Trade-offs

### LangGraph

Explicit workflow nodes and conditional edges make research
decisions, retries and state transitions easier to inspect.

### SQLite

SQLite provides persistent local storage with minimal setup.
A multi-user deployment would require additional access
controls and storage planning.

### Bounded Research Retry

A single additional research attempt balances evidence
collection against response latency and API usage.

### Strict Quotation Validation

Exact quotation matching with normalized whitespace helps
detect invented quotations. It can also reject reasonable
paraphrases.

## Current Limitations

- Research quality depends on available external evidence.
- Valid quotations do not guarantee factual correctness.
- External APIs are subject to availability and usage quotas.
- Recent-message context is limited to six messages.
- The application is designed for local, single-user use.
- Research results may vary between executions.

## Future Improvements

- Introduce source credibility assessment and factual
  evaluation benchmarks.
- Improve conversation summarization for longer investigations.
- Add configurable API timeouts and usage budgets.
- Improve startup and service failure reporting.
- Explore parallel research tool execution.
- Implement authentication and conversation ownership
  controls for multi-user deployment.

## Privacy and Security

API credentials are loaded through environment variables.

Local conversation databases, environment files and
development tooling are excluded through `.gitignore`.

Live investigations send relevant information to external
AI and research providers. Avoid submitting sensitive or
confidential information.

Review cited sources independently before relying on
research conclusions.