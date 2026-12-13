# Architecture

```mermaid
flowchart LR
    subgraph browser["Browser"]
        ui["Branch UI<br>index.html<br>HTML, CSS, JavaScript"]
        session["localStorage<br>browser session ID"]
        ui <--> session
    end

    subgraph app["Branch application"]
        api["FastAPI routes<br>main.py"]
        agent["AI workflows<br>agent.py"]
        config["LLM settings<br>config.py and .env"]
        tools["Legacy plan tools<br>tools.py"]
        db["SQLite access<br>db.py"]
        sqlite[("learning_coach.db")]

        api -->|"generation, expansion, and chat requests"| agent
        api -->|"list maps and update progress"| db
        agent -->|"load and save maps and chat"| db
        agent -->|"legacy plan actions"| tools
        tools -->|"read and update plans"| db
        db -->|"read and write"| sqlite
        config -.->|"model, API key, base URL"| agent
    end

    provider["OpenAI-compatible<br>chat-completions provider"]
    langsmith["LangSmith<br>agent traces"]
    compose["Dockerfile + Docker Compose<br>build and run the app"]

    ui -->|"JSON API requests / responses"| api
    agent <-->|"generate topics and propose map edits"| provider
    agent -->|"redacted traces and thread metadata"| langsmith
    compose -.->|"packages and launches"| api
```

## Request flow

1. The browser creates a session ID and keeps it in `localStorage`. It sends that ID with map and chat requests to the FastAPI service.
2. FastAPI routes read and update map data through `db.py`. Completion checkboxes update SQLite directly; those updates do not need an LLM call.
3. Generating a map, expanding a topic, starting a deeper map, or customizing a map invokes the workflow in `agent.py`. It calls the configured OpenAI-compatible provider when it needs generated content, validates the response, and saves accepted changes through `db.py`.
4. The API returns JSON, and the browser redraws the map, resources, progress plant, or chat messages.
5. The retained plan-chat endpoint uses `tools.py` for its plan actions; those tools also access SQLite through `db.py`.
6. When enabled with a valid API key, LangSmith records nested agent and model runs. Trace inputs and outputs are hidden by default; thread metadata and timings remain available.

## Deployment and storage

For local development, Uvicorn runs the FastAPI app directly. Docker Compose builds the image using `Dockerfile` and exposes the service on port `8000`. SQLite is stored in `learning_coach.db` next to the backend code. The current Compose configuration does not mount a volume for that file, so container replacement may discard its data.
