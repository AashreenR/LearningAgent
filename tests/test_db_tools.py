import db
import tools


def setup_database(monkeypatch, tmp_path):
    monkeypatch.setattr(db, "DB_PATH", tmp_path / "test.db")
    db.init_db()


def test_plan_crud_and_step_completion(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)
    steps = [{"title": f"Step {number}", "url": ""} for number in range(1, 6)]

    created = tools.create_plan("Backend basics", steps)
    plans = tools.get_plans()
    assert created["id"] == plans[0]["id"]
    assert plans[0]["topic"] == "Backend basics"
    assert len(plans[0]["steps"]) == 5
    assert plans[0]["steps"][0]["position"] == 1
    assert plans[0]["steps"][0]["done"] is False

    updated = tools.mark_step_done(plans[0]["steps"][0]["id"])
    assert updated["done"] is True
    assert tools.get_plans()[0]["steps"][0]["done"] is True


def test_plan_tool_rejects_invalid_step_count(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)

    try:
        tools.create_plan("Backend basics", [{"title": "Only step", "url": ""}])
    except ValueError as error:
        assert "between 5 and 10" in str(error)
    else:
        raise AssertionError("Expected invalid step count to be rejected")
    assert db.get_plans() == []


def test_learning_tree_expansion_and_progress_are_session_scoped(monkeypatch, tmp_path):
    setup_database(monkeypatch, tmp_path)
    topics = [
        {
            "title": "Python basics",
            "description": "Learn core syntax.",
            "estimated_time": "2 weeks",
            "resources": [{"title": "Python tutorial", "url": "https://docs.python.org/3/tutorial/"}],
        },
        {
            "title": "Data structures",
            "description": "Choose useful collections.",
            "estimated_time": "1 week",
            "resources": [{"title": "Python data structures", "url": "https://docs.python.org/3/tutorial/datastructures.html"}],
        },
        {
            "title": "Functions",
            "description": "Organize reusable logic.",
            "estimated_time": "3 days",
            "resources": [{"title": "Defining functions", "url": "https://docs.python.org/3/tutorial/controlflow.html"}],
        },
    ]

    tree_id = db.create_learning_tree("learner-a", "AI engineering", topics)
    tree = db.get_learning_tree(tree_id, "learner-a")
    assert tree is not None
    assert [node["title"] for node in tree["nodes"]] == [
        "Python basics",
        "Data structures",
        "Functions",
    ]
    assert db.get_learning_tree(tree_id, "learner-b") is None

    parent = tree["nodes"][0]
    children = [{**topics[0], "title": "Variables and types"}]
    assert db.add_learning_children(parent["id"], children) is True
    assert db.add_learning_children(parent["id"], children) is True

    expanded = db.get_learning_tree(tree_id, "learner-a")
    assert expanded is not None
    expanded_parent = expanded["nodes"][0]
    assert expanded_parent["children_generated"] is True
    assert [node["title"] for node in expanded_parent["children"]] == [
        "Variables and types"
    ]
    completed = db.set_learning_node_done(parent["id"], "learner-a", True)
    assert completed is not None and completed["done"] is True
    assert db.set_learning_node_done(parent["id"], "learner-b", True) is None
    assert len(db.get_learning_trees("learner-a")) == 1
    assert db.get_learning_trees("learner-b") == []
