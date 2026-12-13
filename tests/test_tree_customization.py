import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import agent
import db
import main


def setup_database(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()


def topic(title):
    return {
        "title": title,
        "description": f"Learn the essentials of {title}.",
        "estimated_time": "1 week",
        "resources": [
            {"title": "Official guide", "url": "https://example.com/guide"}
        ],
    }


def response_client(content):
    return SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kwargs: SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=content)
                        )
                    ]
                )
            )
        )
    )


def create_tree(session_id="learner-a"):
    return db.create_learning_tree(
        session_id,
        "Machine learning",
        [topic("Python fundamentals"), topic("ML fundamentals")],
    )


def test_trace_thread_id_is_stable_and_does_not_expose_session_id():
    session_id = "private-session-id"

    session_thread = main._trace_thread_id(session_id)

    assert session_thread == main._trace_thread_id(session_id)
    assert session_id not in session_thread
    assert session_thread != main._trace_thread_id(session_id, tree_id=1)


def test_agent_openai_client_is_wrapped_for_langsmith(monkeypatch):
    openai_client = object()
    wrapped_client = object()
    wrapped_inputs = []
    monkeypatch.setattr(
        agent,
        "settings",
        SimpleNamespace(
            llm_api_key="test-key",
            llm_model="test-model",
            llm_base_url="https://example.com/v1",
        ),
    )
    monkeypatch.setattr(agent, "OpenAI", lambda **kwargs: openai_client)

    def wrap_openai_client(client):
        wrapped_inputs.append(client)
        return wrapped_client

    monkeypatch.setattr(agent, "wrap_openai", wrap_openai_client)

    assert agent._client() is wrapped_client
    assert wrapped_inputs == [openai_client]


def test_generate_topics_validates_and_normalizes_output(monkeypatch):
    generated_topics = [
        topic("Python fundamentals"),
        topic("Data structures"),
        topic("Functions"),
    ]
    generated_topics[0]["title"] = "  Python fundamentals  "
    content = json.dumps({"topics": generated_topics})
    monkeypatch.setattr(agent, "_client", lambda: response_client(content))

    result = agent.generate_topics("AI engineering")

    assert result == [
        topic("Python fundamentals"),
        topic("Data structures"),
        topic("Functions"),
    ]


@pytest.mark.parametrize("trigger", ["create", "expand", "deeper"])
def test_generate_topics_adds_trigger_metadata(monkeypatch, trigger):
    generated_topics = [topic("Python"), topic("Data structures"), topic("Functions")]
    monkeypatch.setattr(
        agent,
        "_client",
        lambda: response_client(json.dumps({"topics": generated_topics})),
    )
    metadata = {}
    run_tree = SimpleNamespace(add_metadata=metadata.update)
    monkeypatch.setattr(agent, "get_current_run_tree", lambda: run_tree)

    agent.generate_topics("AI engineering", trigger=trigger)

    assert metadata == {"trigger": trigger}


def test_generate_topics_rejects_missing_required_fields(monkeypatch):
    generated_topic = topic("Python fundamentals")
    del generated_topic["description"]
    content = json.dumps(
        {
            "topics": [
                generated_topic,
                topic("Data structures"),
                topic("Functions"),
            ]
        }
    )
    monkeypatch.setattr(agent, "_client", lambda: response_client(content))

    with pytest.raises(ValueError, match="topics.0.description: missing"):
        agent.generate_topics("AI engineering")


def test_generate_topics_rejects_too_few_topics(monkeypatch):
    content = json.dumps(
        {"topics": [topic("Python fundamentals"), topic("Data structures")]}
    )
    monkeypatch.setattr(agent, "_client", lambda: response_client(content))

    with pytest.raises(ValueError, match="topics: too_short"):
        agent.generate_topics("AI engineering")


@pytest.mark.parametrize(
    "invalid_resource_url",
    ["", "ftp://example.com/resource", "https:///missing-host"],
)
def test_generate_topics_rejects_invalid_resource_urls(
    monkeypatch, invalid_resource_url
):
    generated_topic = topic("Python fundamentals")
    generated_topic["resources"][0]["url"] = invalid_resource_url
    content = json.dumps(
        {
            "topics": [
                generated_topic,
                topic("Data structures"),
                topic("Functions"),
            ]
        }
    )
    monkeypatch.setattr(agent, "_client", lambda: response_client(content))

    with pytest.raises(ValueError, match="invalid topic list"):
        agent.generate_topics("AI engineering")


def test_add_topic_stores_complete_intermediate_path_and_rejects_other_session(
    monkeypatch, tmp_path
):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    initial = db.get_learning_tree(tree_id, "learner-a")
    assert initial is not None
    parent = initial["nodes"][1]

    path = db.add_learning_topic_path(
        tree_id,
        "learner-a",
        [parent["title"]],
        [topic("Data pipelines")],
        topic("Feature stores"),
    )

    assert [part["title"] for part in path] == [
        "ML fundamentals",
        "Data pipelines",
        "Feature stores",
    ]
    updated = db.get_learning_tree(tree_id, "learner-a")
    assert updated is not None
    inserted_parent = updated["nodes"][1]["children"][0]
    assert inserted_parent["title"] == "Data pipelines"
    assert inserted_parent["children"][0]["title"] == "Feature stores"
    assert db.get_learning_tree(tree_id, "learner-b") is None
    with pytest.raises(ValueError, match="Learning tree not found"):
        db.add_learning_topic_path(
            tree_id, "learner-b", [], [], topic("Unauthorized")
        )


def test_remove_topic_deletes_only_requested_subtree(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    roots = db.get_learning_tree(tree_id, "learner-a")["nodes"]
    db.add_learning_topic_path(
        tree_id, "learner-a", ["ML fundamentals"], [], topic("Feature stores")
    )

    removed = db.remove_learning_topic_path(
        tree_id,
        "learner-a",
        ["ML fundamentals", "Feature stores"],
    )

    assert [part["title"] for part in removed] == [
        "ML fundamentals",
        "Feature stores",
    ]
    updated = db.get_learning_tree(tree_id, "learner-a")
    assert updated is not None
    assert [node["id"] for node in updated["nodes"]] == [roots[0]["id"], roots[1]["id"]]
    assert updated["nodes"][1]["children"] == []
    assert updated["nodes"][1]["children_generated"] is False

    with pytest.raises(ValueError, match="not found uniquely"):
        db.remove_learning_topic_path(
            tree_id, "learner-a", ["ML fundamentals", "Missing topic"]
        )
    with pytest.raises(ValueError, match="Learning tree not found"):
        db.remove_learning_topic_path(tree_id, "learner-b", ["ML fundamentals"])


def test_tree_chat_applies_agent_path_and_persists_conversation(
    monkeypatch, tmp_path
):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    generated_action = {
        "type": "add_topic",
        "parent_path": ["ML fundamentals"],
        "intermediate_topics": [topic("Data pipelines")],
        "topic": topic("Feature stores"),
    }

    class FakeCompletions:
        def create(self, **kwargs):
            assert "Current learning map:" in kwargs["messages"][1]["content"]
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "reply": "That fits into your ML data layer.",
                                    "action": generated_action,
                                }
                            )
                        )
                    )
                ]
            )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    monkeypatch.setattr(agent, "_client", lambda: fake_client)

    result = agent.customize_tree(
        "learner-a", tree_id, "Add feature stores and include the missing data pipeline path."
    )

    assert result["action"]["type"] == "add_topic"
    assert [part["title"] for part in result["action"]["path"]] == [
        "ML fundamentals",
        "Data pipelines",
        "Feature stores",
    ]
    assert [
        message["content"]
        for message in db.get_tree_chat_history(tree_id, "learner-a")
    ] == [
        "Add feature stores and include the missing data pipeline path.",
        result["reply"],
    ]
    assert len(result["tree"]["nodes"][1]["children"]) == 1


def test_tree_chat_rejects_missing_action_field(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    content = json.dumps({"reply": "I can help with that."})
    monkeypatch.setattr(agent, "_client", lambda: response_client(content))

    with pytest.raises(ValueError, match="action: missing"):
        agent.customize_tree("learner-a", tree_id, "Add a topic.")


def test_tree_chat_rejects_unknown_action_type(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    content = json.dumps(
        {
            "reply": "I will update the map.",
            "action": {"type": "rename_topic"},
        }
    )
    monkeypatch.setattr(agent, "_client", lambda: response_client(content))

    with pytest.raises(ValueError, match="invalid edit response"):
        agent.customize_tree("learner-a", tree_id, "Rename a topic.")


def test_tree_chat_rejects_overlong_add_path(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    content = json.dumps(
        {
            "reply": "I will add that topic.",
            "action": {
                "type": "add_topic",
                "parent_path": ["Topic"] * 21,
                "intermediate_topics": [],
                "topic": topic("New topic"),
            },
        }
    )
    monkeypatch.setattr(agent, "_client", lambda: response_client(content))

    with pytest.raises(
        ValueError, match="action.add_topic.parent_path: too_long"
    ):
        agent.customize_tree("learner-a", tree_id, "Add a topic.")


def test_tree_chat_accepts_explicit_null_action(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    content = json.dumps(
        {"reply": "I can help with that.", "action": None}
    )
    monkeypatch.setattr(agent, "_client", lambda: response_client(content))

    result = agent.customize_tree("learner-a", tree_id, "Explain this topic.")

    assert result["action"] is None


@pytest.mark.parametrize(
    ("action", "expected_action_type"),
    [
        (None, "none"),
        (
            {
                "type": "add_topic",
                "parent_path": [],
                "intermediate_topics": [],
                "topic": topic("New topic"),
            },
            "add",
        ),
        (
            {"type": "remove_path", "path": ["Python fundamentals"]},
            "remove",
        ),
    ],
)
def test_tree_chat_adds_action_type_metadata(
    monkeypatch, tmp_path, action, expected_action_type
):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    monkeypatch.setattr(
        agent,
        "_client",
        lambda: response_client(
            json.dumps({"reply": "I updated the learning map.", "action": action})
        ),
    )
    metadata = {}
    run_tree = SimpleNamespace(add_metadata=metadata.update)
    monkeypatch.setattr(agent, "get_current_run_tree", lambda: run_tree)

    agent.customize_tree("learner-a", tree_id, "Update the learning map.")

    assert metadata == {"action_type": expected_action_type}


def test_tree_chat_rejects_untrusted_or_invalid_model_paths(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    generated_action = {
        "type": "remove_path",
        "path": ["Python fundamentals", "Invented topic"],
    }

    class FakeCompletions:
        def create(self, **kwargs):
            assert kwargs["response_format"] == {"type": "json_object"}
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=json.dumps(
                                {
                                    "reply": "I will remove that.",
                                    "action": generated_action,
                                }
                            )
                        )
                    )
                ]
            )

    monkeypatch.setattr(
        agent,
        "_client",
        lambda: SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        ),
    )

    with pytest.raises(ValueError, match="not found uniquely"):
        agent.customize_tree("learner-a", tree_id, "Remove the invented topic.")

    unchanged = db.get_learning_tree(tree_id, "learner-a")
    assert unchanged is not None
    assert [node["title"] for node in unchanged["nodes"]] == [
        "Python fundamentals",
        "ML fundamentals",
    ]


def test_tree_chat_api_validates_session_and_returns_updated_map(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    expected_tree = db.get_learning_tree(tree_id, "learner-a")
    assert expected_tree is not None
    expected = {
        "reply": "Added the topic.",
        "action": {"type": "add_topic", "path": []},
        "tree": expected_tree,
    }

    def fake_customize_tree(session_id, requested_tree_id, message):
        assert session_id == "learner-a"
        assert requested_tree_id == tree_id
        assert message == "Add a topic"
        return expected

    monkeypatch.setattr(agent, "customize_tree", fake_customize_tree)

    with TestClient(main.app) as client:
        response = client.post(
            f"/trees/{tree_id}/chat",
            json={"session_id": "learner-a", "message": "Add a topic"},
        )
        history = client.get(
            f"/trees/{tree_id}/chat", params={"session_id": "learner-a"}
        )
        unauthorized = client.post(
            f"/trees/{tree_id}/chat",
            json={"session_id": "learner-b", "message": "Remove a topic"},
        )

    assert response.status_code == 200
    assert response.json() == expected
    assert history.status_code == 200
    assert history.json() == []
    assert unauthorized.status_code == 404


@pytest.mark.parametrize(
    ("operation", "expected_trigger"),
    [("create", "create"), ("expand", "expand"), ("deeper", "deeper")],
)
def test_tree_generation_endpoints_set_trigger(
    monkeypatch, tmp_path, operation, expected_trigger
):
    setup_database(monkeypatch, tmp_path)
    calls = []

    def fake_generate_topics(topic_name, context="", *, trigger):
        calls.append((topic_name, context, trigger))
        return [topic("Python"), topic("Data structures"), topic("Functions")]

    monkeypatch.setattr(agent, "generate_topics", fake_generate_topics)

    with TestClient(main.app) as client:
        if operation == "create":
            response = client.post(
                "/trees",
                json={"session_id": "learner-a", "topic": "AI engineering"},
            )
        else:
            tree_id = create_tree()
            tree = db.get_learning_tree(tree_id, "learner-a")
            assert tree is not None
            node_id = tree["nodes"][0]["id"]
            response = client.post(
                f"/nodes/{node_id}/{operation}",
                json={"session_id": "learner-a"},
            )

    assert response.status_code == 200
    assert calls[-1][2] == expected_trigger
