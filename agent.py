import json
import logging
import time
from typing import Any
from urllib.parse import urlparse

from openai import OpenAI

import db
import tools as app_tools
from config import settings

logger = logging.getLogger(__name__)
MAX_ITERATIONS = 6

SYSTEM_PROMPT = """You are a friendly, practical AI learning coach.
Ask at most 1-2 short questions to learn the user's goal, current level, and
hours per week. When you have enough context, make a custom ordered plan with
5-10 achievable steps using free resources (official docs, freeCodeCamp,
YouTube, and similar). Use create_plan to save it. Only include URLs you are
confident exist; if unsure, use an empty URL. Keep replies concise.
If the user says they finished a step, use get_plans to identify it and
mark_step_done to mark it complete. Never claim a plan or step was saved unless
the corresponding tool succeeded. Tool errors are provided as tool results;
adapt and explain them clearly.
"""

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "create_plan",
            "description": "Save a custom learning plan with 5-10 ordered steps.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string"},
                    "steps": {
                        "type": "array",
                        "minItems": 5,
                        "maxItems": 10,
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "url": {"type": "string"},
                            },
                            "required": ["title", "url"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["topic", "steps"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_plans",
            "description": "Get all saved learning plans and their steps.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mark_step_done",
            "description": "Mark a saved learning-plan step complete by its step ID.",
            "parameters": {
                "type": "object",
                "properties": {"step_id": {"type": "integer"}},
                "required": ["step_id"],
                "additionalProperties": False,
            },
        },
    },
]


def _client() -> OpenAI:
    if not settings.llm_api_key or not settings.llm_model:
        raise RuntimeError("Set LLM_API_KEY and LLM_MODEL in your .env file.")
    return OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)


def _run_tool(name: str, arguments: dict[str, Any]) -> Any:
    functions = {
        "create_plan": app_tools.create_plan,
        "get_plans": app_tools.get_plans,
        "mark_step_done": app_tools.mark_step_done,
    }
    function = functions.get(name)
    if function is None:
        raise ValueError(f"unknown tool: {name}")
    return function(**arguments)


def chat(session_id: str, message: str) -> str:
    client = _client()
    db.init_db()
    db.save_message(session_id, {"role": "user", "content": message})
    history = db.get_history(session_id)

    for _ in range(MAX_ITERATIONS):
        started = time.perf_counter()
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, *history],
            tools=TOOL_DEFINITIONS,
            tool_choice="auto",
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000)
        assistant_message = response.choices[0].message
        serialized = assistant_message.model_dump(exclude_none=True)
        tool_calls = assistant_message.tool_calls or []
        tool_names = [call.function.name for call in tool_calls]
        logger.info(
            "LLM call model=%s latency_ms=%d tool_calls=%s",
            settings.llm_model,
            elapsed_ms,
            tool_names,
        )

        if not tool_calls:
            reply = assistant_message.content or "I couldn't generate a reply. Please try again."
            db.save_message(session_id, serialized)
            return reply

        db.save_message(session_id, serialized)
        history.append(serialized)
        for call in tool_calls:
            try:
                arguments = json.loads(call.function.arguments)
                result = _run_tool(call.function.name, arguments)
                tool_result = {"ok": True, "result": result}
            except (TypeError, ValueError, json.JSONDecodeError) as error:
                tool_result = {"ok": False, "error": str(error)}
            except Exception:
                logger.exception("Unexpected tool failure: %s", call.function.name)
                tool_result = {"ok": False, "error": "The tool failed unexpectedly."}
            tool_message = {
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(tool_result),
            }
            db.save_message(session_id, tool_message)
            history.append(tool_message)

    reply = "I reached the limit for this turn before I could finish. Please ask me to continue."
    db.save_message(session_id, {"role": "assistant", "content": reply})
    return reply


def generate_topics(topic: str, context: str = "") -> list[dict[str, Any]]:
    client = _client()
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "Design practical, well-sequenced learning roadmaps. Return only "
                    'valid JSON with a "topics" array of 3 to 5 objects. Each object '
                    'must have "title", "description", "estimated_time", and '
                    '"resources" (2 or 3 objects, each with "title" and "url"). '
                    "Use concise titles, explain the learning outcome, give realistic "
                    "time estimates, and provide useful free resources with URLs you "
                    "are confident exist. Prefer official documentation and reputable "
                    "learning resources."
                ),
            },
            {
                "role": "user",
                "content": f"Learning goal: {topic}\nParent context: {context or 'Starting roadmap'}",
            },
        ],
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The learning coach returned an empty topic list.")
    payload = json.loads(content)
    topics = payload.get("topics") if isinstance(payload, dict) else None
    if not isinstance(topics, list) or not 3 <= len(topics) <= 5:
        raise ValueError("The learning coach returned an invalid topic list.")

    normalized: list[dict[str, Any]] = []
    for item in topics:
        if not isinstance(item, dict):
            raise ValueError("The learning coach returned an invalid topic.")
        title = item.get("title")
        description = item.get("description")
        estimated_time = item.get("estimated_time")
        resources = item.get("resources")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (title, description, estimated_time)
        ):
            raise ValueError("A generated topic is missing its title or details.")
        if not isinstance(resources, list) or not 1 <= len(resources) <= 4:
            raise ValueError(f"Topic '{title}' has an invalid resource list.")
        clean_resources = []
        for resource in resources:
            if not isinstance(resource, dict):
                raise ValueError(f"Topic '{title}' has an invalid resource.")
            resource_title = resource.get("title")
            url = resource.get("url")
            parsed_url = urlparse(url) if isinstance(url, str) else None
            if (
                not isinstance(resource_title, str)
                or not resource_title.strip()
                or parsed_url is None
                or parsed_url.scheme not in {"http", "https"}
                or not parsed_url.netloc
            ):
                raise ValueError(f"Topic '{title}' has an invalid resource URL.")
            clean_resources.append(
                {"title": resource_title.strip(), "url": url.strip()}
            )
        normalized.append(
            {
                "title": title.strip(),
                "description": description.strip(),
                "estimated_time": estimated_time.strip(),
                "resources": clean_resources,
            }
        )
    return normalized
