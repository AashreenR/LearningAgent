import hashlib
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from langsmith import tracing_context
from pydantic import BaseModel, Field

import agent
import db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger(__name__)

INDEX_FILE = Path(__file__).with_name("index.html")


def _trace_thread_id(session_id: str, tree_id: int | None = None) -> str:
    scope = f"{session_id}:tree:{tree_id}" if tree_id is not None else session_id
    return hashlib.sha256(scope.encode("utf-8")).hexdigest()


@asynccontextmanager
async def lifespan(_: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="AI Learning Coach", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next) -> Response:
    started = time.perf_counter()
    logger.info("HTTP request started method=%s path=%s", request.method, request.url.path)
    response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    logger.info(
        "HTTP request method=%s path=%s status=%d latency_ms=%d",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=8000)


class TreeRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)
    topic: str = Field(min_length=1, max_length=500)


class NodeRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)


class NodeProgressRequest(NodeRequest):
    done: bool


class TreeChatRequest(NodeRequest):
    message: str = Field(min_length=1, max_length=8000)


@app.get("/")
def home() -> FileResponse:
    return FileResponse(INDEX_FILE)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
def post_chat(request: ChatRequest) -> dict[str, str]:
    try:
        with tracing_context(
            metadata={"thread_id": _trace_thread_id(request.session_id)}
        ):
            return {"reply": agent.chat(request.session_id, request.message)}
    except Exception as error:
        logger.exception("Chat request failed")
        raise HTTPException(status_code=502, detail=str(error)) from error


@app.get("/plans")
def plans() -> list[dict]:
    return db.get_plans()


@app.post("/steps/{step_id}/toggle")
def toggle_step(step_id: int) -> dict:
    step = db.toggle_step(step_id)
    if step is None:
        raise HTTPException(status_code=404, detail="Step not found")
    return step


@app.get("/trees")
def learning_trees(session_id: str) -> list[dict]:
    if not session_id or len(session_id) > 128:
        raise HTTPException(status_code=422, detail="Invalid session ID")
    return db.get_learning_trees(session_id)


@app.post("/trees")
def create_learning_tree(request: TreeRequest) -> dict:
    topic = request.topic.strip()
    if not topic:
        raise HTTPException(status_code=422, detail="Topic must not be empty")
    try:
        with tracing_context(
            metadata={"thread_id": _trace_thread_id(request.session_id)}
        ):
            topics = agent.generate_topics(topic, trigger="create")
        tree_id = db.create_learning_tree(request.session_id, topic, topics)
        tree = db.get_learning_tree(tree_id, request.session_id)
        if tree is None:
            raise RuntimeError("The new learning tree could not be loaded.")
        return tree
    except Exception as error:
        logger.exception("Learning tree generation failed")
        raise HTTPException(status_code=502, detail=str(error)) from error


@app.post("/nodes/{node_id}/expand")
def expand_learning_node(node_id: int, request: NodeRequest) -> dict:
    node = db.get_learning_node(node_id, request.session_id)
    if node is None:
        raise HTTPException(status_code=404, detail="Learning topic not found")
    if not node["children_generated"]:
        try:
            with tracing_context(
                metadata={"thread_id": _trace_thread_id(request.session_id)}
            ):
                topics = agent.generate_topics(
                    node["title"],
                    f"{node['topic']} → {node['title']}",
                    trigger="expand",
                )
            if not db.add_learning_children(node_id, topics):
                raise RuntimeError("The learning topic could not be updated.")
        except Exception as error:
            logger.exception("Learning topic expansion failed node_id=%d", node_id)
            raise HTTPException(status_code=502, detail=str(error)) from error
    tree = db.get_learning_tree(node["tree_id"], request.session_id)
    if tree is None:
        raise HTTPException(status_code=404, detail="Learning tree not found")
    return tree


@app.post("/nodes/{node_id}/deeper")
def create_deeper_tree(node_id: int, request: NodeRequest) -> dict:
    node = db.get_learning_node(node_id, request.session_id)
    if node is None:
        raise HTTPException(status_code=404, detail="Learning topic not found")
    try:
        with tracing_context(
            metadata={"thread_id": _trace_thread_id(request.session_id)}
        ):
            topics = agent.generate_topics(
                node["title"],
                f"{node['topic']} → {node['title']}",
                trigger="deeper",
            )
        tree_id = db.create_learning_tree(
            request.session_id, node["title"], topics
        )
        tree = db.get_learning_tree(tree_id, request.session_id)
        if tree is None:
            raise RuntimeError("The new learning tree could not be loaded.")
        return tree
    except Exception as error:
        logger.exception("Deeper learning tree generation failed node_id=%d", node_id)
        raise HTTPException(status_code=502, detail=str(error)) from error


@app.post("/nodes/{node_id}/progress")
def set_node_progress(node_id: int, request: NodeProgressRequest) -> dict:
    node = db.set_learning_node_done(node_id, request.session_id, request.done)
    if node is None:
        raise HTTPException(status_code=404, detail="Learning topic not found")
    return node


@app.get("/trees/{tree_id}/chat")
def tree_chat_history(tree_id: int, session_id: str) -> list[dict[str, str]]:
    if db.get_learning_tree(tree_id, session_id) is None:
        raise HTTPException(status_code=404, detail="Learning tree not found")
    return db.get_tree_chat_history(tree_id, session_id)


@app.post("/trees/{tree_id}/chat")
def customize_learning_tree(tree_id: int, request: TreeChatRequest) -> dict:
    if db.get_learning_tree(tree_id, request.session_id) is None:
        raise HTTPException(status_code=404, detail="Learning tree not found")
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="Message must not be empty")
    try:
        thread_id = _trace_thread_id(request.session_id, tree_id)
        with tracing_context(metadata={"thread_id": thread_id}):
            return agent.customize_tree(request.session_id, tree_id, message)
    except Exception as error:
        logger.exception("Learning tree customization failed tree_id=%d", tree_id)
        raise HTTPException(status_code=502, detail=str(error)) from error
