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

## System Architecture

Verdict AI uses a stateful LangGraph workflow consisting
of five nodes.

```mermaid
flowchart TD
    A([User Input]) --> B[Analyzer]
    B --> C{Research Required?}

    C -->|No| D[Responder]
    C -->|Yes| E[Investigator]

    E --> F[Evaluator]
    F --> G{Retry Eligible?}

    G -->|Yes| H[Retry]
    H --> E
    G -->|No| D

    D --> I([Final Response])

    E -.-> T[Tavily Search]
    E -.-> W[Wikipedia Search]

    classDef agent fill:#123047,stroke:#10b981,color:#ffffff
    classDef decision fill:#263754,stroke:#60a5fa,color:#ffffff
    classDef tool fill:#174139,stroke:#34d399,color:#ffffff

    class B,D,E,F,H agent
    class C,G decision
    class T,W tool
```

The investigator calls both research tools sequentially.
LangGraph checkpoints preserve investigation state in SQLite.

### Node Responsibilities

| Node | Responsibility |
|---|---|
| Analyzer | Classifies user intent, identifies uncertain predictions and generates search queries |
| Investigator | Retrieves, validates and deduplicates evidence from external sources |
| Evaluator | Evaluates evidence and generates structured assessments with supporting citations |
| Retry | Refines the search query and permits one additional research attempt |
| Responder | Formats research results or generates conversational responses |

### Conditional Routing

The analyzer determines whether a question requires external
research.

Simple conversational requests proceed directly to the
responder. Research questions proceed through evidence
collection and evaluation.

When evidence is insufficient, the graph permits one
additional research attempt when eligible. Recognized
uncertain predictions and technical evaluation failures
bypass this research retry.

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