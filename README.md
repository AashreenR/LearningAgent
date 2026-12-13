# Branch — AI Learning Coach

Branch turns a learning goal into an interactive, expandable map. Enter a subject such as “AI engineering” and the app generates an ordered set of topics, each with a short explanation, an estimated time, and learning resources. Expand a topic to reveal the next layer, or start a separate map to explore one topic more deeply.

The map coach can also update an existing map through chat. Ask it to add a relevant topic, include any missing prerequisites, or remove a path; it places valid additions in context and shows the complete path it created. Check off topics as you learn and watch the plant progress visual grow. You can keep multiple maps, with a persistent chat rail on desktop and a compact expandable chat panel on small screens.

## Features

- Generate multiple learning maps from a subject or goal.
- Expand any topic into a new layer of the map, or start a deeper map from that topic.
- Read a description, time estimate, and curated resource links for each topic.
- Track completed topics and see progress in the learning garden.
- Customize a map in chat by adding topics in context or removing a topic path.
- Use a responsive interface designed for desktop and mobile.

## Architecture

The app is a small browser-to-API application: a single-page HTML/CSS/JavaScript client talks to a FastAPI backend. The backend coordinates learning-map generation and edits with an OpenAI-compatible chat-completions provider, and stores maps, progress, and chat history in SQLite.

See the [architecture diagram](docs/architecture.md) for the components and their interactions.

## Technology

- **Frontend:** `index.html` with vanilla JavaScript, CSS, and browser `localStorage` for the browser session ID.
- **Backend:** FastAPI and Uvicorn (`main.py`).
- **AI:** OpenAI Python SDK configured for an OpenAI-compatible chat-completions endpoint (`agent.py`).
- **Storage:** SQLite (`db.py`); the database file is `learning_coach.db`.
- **Container:** Dockerfile and Docker Compose configuration.

## Run locally

Use Python 3.11 or newer. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Configure an OpenAI-compatible LLM provider:

```bash
cp .env.example .env
```

Set `LLM_API_KEY` and `LLM_MODEL` in `.env`. `LLM_BASE_URL` defaults to Groq's OpenAI-compatible API URL; change it if you use another compatible provider.

### LangSmith tracing

The agent and its OpenAI-compatible model calls are instrumented with LangSmith. The defaults are `LANGSMITH_ENDPOINT=https://api.smith.langchain.com`, `LANGSMITH_AGENT_ID=learning-agent`, and `LANGSMITH_AGENT_ENVIRONMENT=local`. Add a valid `LANGSMITH_API_KEY` to `.env` and set `LANGSMITH_TRACING=true` to send traces. Tracing defaults to off when no API key is present. Ensure the `learning-agent` agent exists in the workspace for that key.

Inputs and outputs are hidden by default (`LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true`) to avoid sending learning goals, map contents, or chat messages to LangSmith. Run names, timing, and thread metadata remain available. Change those settings only if you intend to store request and response contents in LangSmith.

Traces include `trigger` metadata (`create`, `expand`, or `deeper`) for topic generation and `action_type` metadata (`add`, `remove`, or `none`) for tree customization, so you can filter runs by the operation performed.

Start the app:

```bash
uvicorn main:app --reload
```

Open <http://localhost:8000>. The app initializes the SQLite database on startup. Run the tests with:

```bash
pytest
```

### Run with Docker Compose

Create and configure `.env` as above, then run:

```bash
docker compose up --build
```

Open <http://localhost:8000>. The Compose service reads configuration from `.env`. It does not currently mount a volume for SQLite, so data stored inside the container may not survive container replacement.

## Main API routes

- `GET /health` — basic health response.
- `POST /trees` — generate a learning map.
- `GET /trees?session_id=...` — list maps for a browser session.
- `POST /nodes/{id}/expand` — generate the next topic layer.
- `POST /nodes/{id}/deeper` — create a separate map starting from a topic.
- `POST /nodes/{id}/progress` — update a topic's completion state.
- `GET /trees/{id}/chat?session_id=...` and `POST /trees/{id}/chat` — read chat history and customize a map.

The backend also retains the original plan-chat routes: `POST /chat`, `GET /plans`, and `POST /steps/{id}/toggle`.

## Current limitations

- There is no authentication or authorization. A browser session ID is an identifier, not a credential.
- SQLite is suitable for local and single-instance use. Multiple app replicas or heavier write traffic need a server database and migrations.
- The Docker Compose setup does not persist the database in a mounted volume by default.
- LLM calls are synchronous, have no streaming or retry behavior, and the legacy plan-chat tool loop is capped at six iterations.
- Chat history is sent in full on each customization turn; long conversations can increase latency and token cost.
- Generated resource URLs are not checked for availability.
