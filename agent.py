import json
import logging
import time
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from langsmith import get_current_run_tree, traceable
from langsmith.wrappers import wrap_openai
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

import db
import tools as app_tools
from config import settings

logger = logging.getLogger(__name__)
MAX_ITERATIONS = 6


class _StructuredOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class _ResourceOutput(_StructuredOutput):
    title: str = Field(min_length=1)
    url: str = Field(min_length=1)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        parsed_url = urlparse(value)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("resource URL must use http or https")
        return value


class _TopicOutput(_StructuredOutput):
    title: str = Field(min_length=1)
    description: str = Field(min_length=1)
    estimated_time: str = Field(min_length=1)
    resources: list[_ResourceOutput] = Field(min_length=1, max_length=4)


class _GeneratedTopicsOutput(_StructuredOutput):
    topics: list[_TopicOutput] = Field(min_length=3, max_length=5)


_NonEmptyPathPart = Annotated[str, Field(min_length=1)]


class _AddTopicAction(_StructuredOutput):
    type: Literal["add_topic"]
    parent_path: list[_NonEmptyPathPart] = Field(max_length=20)
    intermediate_topics: list[_TopicOutput] = Field(max_length=5)
    topic: _TopicOutput


class _RemovePathAction(_StructuredOutput):
    type: Literal["remove_path"]
    path: list[_NonEmptyPathPart] = Field(min_length=1, max_length=20)


_TreeAction = Annotated[
    _AddTopicAction | _RemovePathAction, Field(discriminator="type")
]


class _TreeEditOutput(_StructuredOutput):
    reply: str = Field(min_length=1)
    action: _TreeAction | None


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
    return wrap_openai(
        OpenAI(api_key=settings.llm_api_key, base_url=settings.llm_base_url)
    )


@traceable(name="execute_plan_tool", run_type="tool")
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


def _validation_summary(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(part) for part in issue['loc']) or 'response'}: "
        f"{issue['type']}"
        for issue in error.errors(include_input=False)
    )


def _add_trace_metadata(metadata: dict[str, str]) -> None:
    run_tree = get_current_run_tree()
    if run_tree is not None:
        run_tree.add_metadata(metadata)


@traceable(name="legacy_plan_chat")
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


@traceable(name="generate_learning_topics")
def generate_topics(
    topic: str,
    context: str = "",
    *,
    trigger: Literal["create", "expand", "deeper"] = "create",
) -> list[dict[str, Any]]:
    _add_trace_metadata({"trigger": trigger})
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
    try:
        parsed_output = _GeneratedTopicsOutput.model_validate_json(content)
    except ValidationError as error:
        summary = _validation_summary(error)
        raise ValueError(
            f"The learning coach returned an invalid topic list ({summary})."
        ) from None
    return [topic.model_dump() for topic in parsed_output.topics]


@traceable(name="customize_learning_tree")
def customize_tree(
    session_id: str, tree_id: int, message: str
) -> dict[str, Any]:
    tree = db.get_learning_tree(tree_id, session_id)
    if tree is None:
        raise ValueError("Learning tree not found")

    history = db.get_tree_chat_history(tree_id, session_id)
    db.save_tree_chat_message(tree_id, session_id, "user", message)
    client = _client()
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful learning-map editor. Help the learner add a "
                    "relevant topic or remove a requested topic path. Return one JSON "
                    'object with "reply" and "action". "action" must be null when the '
                    "request is unclear, unrelated, or does not request a tree change. "
                    'For additions, use {"type":"add_topic","parent_path":[existing '
                    "ancestor titles from the root, excluding the new topics], "
                    '"intermediate_topics":[topic objects],"topic":topic object}. '
                    "Use intermediate_topics only when a missing prerequisite/topic "
                    "must be inserted to make the new topic fit logically. The final "
                    "topic is the requested topic; its complete root-to-leaf trail is "
                    "parent_path + intermediate_topics + topic. For removal, use "
                    '{"type":"remove_path","path":[exact existing titles from root '
                    "child to the exact subtree to remove]}. Only choose paths that "
                    "exist exactly in the provided tree; never remove a broader path "
                    "than requested. Topic objects must contain title, description, "
                    'estimated_time, and resources (1-4 {title,url} entries with '
                    "http/https URLs). Keep the reply brief. Do not claim a change "
                    "happened; the app applies your action after validation."
                ),
            },
            {
                "role": "user",
                "content": "Current learning map:\n"
                + json.dumps(tree, ensure_ascii=False),
            },
            *history,
            {"role": "user", "content": message},
        ],
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("The learning coach returned an empty edit.")
    try:
        parsed_output = _TreeEditOutput.model_validate_json(content)
    except ValidationError as error:
        summary = _validation_summary(error)
        raise ValueError(
            f"The learning coach returned an invalid edit response ({summary})."
        ) from None
    reply = parsed_output.reply
    action = parsed_output.action
    if isinstance(action, _AddTopicAction):
        action_type = "add"
    elif isinstance(action, _RemovePathAction):
        action_type = "remove"
    else:
        action_type = "none"
    _add_trace_metadata({"action_type": action_type})

    action_result: dict[str, Any] | None = None

    if isinstance(action, _AddTopicAction):
        path = db.add_learning_topic_path(
            tree_id,
            session_id,
            action.parent_path,
            [topic.model_dump() for topic in action.intermediate_topics],
            action.topic.model_dump(),
        )
        action_result = {"type": "add_topic", "path": path}
        reply += "\n\nAdded learning path: " + " → ".join(
            part["title"] for part in path
        )
    elif isinstance(action, _RemovePathAction):
        path = db.remove_learning_topic_path(
            tree_id, session_id, action.path
        )
        action_result = {
            "type": "remove_path",
            "path": path,
        }
        reply += "\n\nRemoved path: " + " → ".join(
            part["title"] for part in path
        )

    updated_tree = db.get_learning_tree(tree_id, session_id)
    if updated_tree is None:
        raise RuntimeError("The updated learning map could not be loaded.")
    db.save_tree_chat_message(tree_id, session_id, "assistant", reply)
    return {"reply": reply, "action": action_result, "tree": updated_tree}
