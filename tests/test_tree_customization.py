import json
from types import SimpleNamespace

import pytest

import agent
import db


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


def create_tree(session_id="learner-a"):
    return db.create_learning_tree(
        session_id,
        "Machine learning",
        [topic("Python fundamentals"), topic("ML fundamentals")],
    )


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


def test_tree_chat_rejects_untrusted_or_invalid_model_paths(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)
    tree_id = create_tree()
    generated_action = {
        "type": "remove_path",
        "path": ["Python fundamentals", "Invented topic"],
    }

    class FakeCompletions:
        def create(self, **kwargs):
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
