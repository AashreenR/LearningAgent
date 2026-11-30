from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).with_name("learning_coach.db")


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db() -> None:
    with _connect() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS plans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plan_id INTEGER NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL DEFAULT '',
                done INTEGER NOT NULL DEFAULT 0 CHECK (done IN (0, 1)),
                UNIQUE (plan_id, position)
            );
            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                message_json TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_chat_messages_session
                ON chat_messages(session_id, id);
            CREATE TABLE IF NOT EXISTS learning_trees (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_learning_trees_session
                ON learning_trees(session_id, id);
            CREATE TABLE IF NOT EXISTS learning_nodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tree_id INTEGER NOT NULL REFERENCES learning_trees(id) ON DELETE CASCADE,
                parent_id INTEGER REFERENCES learning_nodes(id) ON DELETE CASCADE,
                position INTEGER NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                estimated_time TEXT NOT NULL DEFAULT '',
                resources_json TEXT NOT NULL DEFAULT '[]',
                done INTEGER NOT NULL DEFAULT 0 CHECK (done IN (0, 1)),
                children_generated INTEGER NOT NULL DEFAULT 0 CHECK (children_generated IN (0, 1)),
                UNIQUE (tree_id, parent_id, position)
            );
            CREATE INDEX IF NOT EXISTS idx_learning_nodes_tree
                ON learning_nodes(tree_id, parent_id, position);
            """
        )


def save_message(session_id: str, message: dict[str, Any]) -> None:
    with _connect() as connection:
        connection.execute(
            "INSERT INTO chat_messages (session_id, message_json) VALUES (?, ?)",
            (session_id, json.dumps(message)),
        )


def get_history(session_id: str) -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT message_json FROM chat_messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
    return [json.loads(row["message_json"]) for row in rows]


def create_plan(topic: str, steps: list[dict[str, str]]) -> dict[str, Any]:
    with _connect() as connection:
        cursor = connection.execute("INSERT INTO plans (topic) VALUES (?)", (topic,))
        plan_id = cursor.lastrowid
        connection.executemany(
            """
            INSERT INTO steps (plan_id, position, title, url)
            VALUES (?, ?, ?, ?)
            """,
            [
                (plan_id, position, step["title"], step["url"])
                for position, step in enumerate(steps, start=1)
            ],
        )
    return {"id": plan_id, "topic": topic, "steps": len(steps)}


def get_plans() -> list[dict[str, Any]]:
    with _connect() as connection:
        plans = connection.execute(
            "SELECT id, topic, created_at FROM plans ORDER BY id DESC"
        ).fetchall()
        result: list[dict[str, Any]] = []
        for plan in plans:
            steps = connection.execute(
                """
                SELECT id, title, url, done, position
                FROM steps WHERE plan_id = ? ORDER BY position
                """,
                (plan["id"],),
            ).fetchall()
            result.append(
                {
                    "id": plan["id"],
                    "topic": plan["topic"],
                    "created_at": plan["created_at"],
                    "steps": [
                        {
                            "id": step["id"],
                            "title": step["title"],
                            "url": step["url"],
                            "done": bool(step["done"]),
                            "position": step["position"],
                        }
                        for step in steps
                    ],
                }
            )
    return result


def set_step_done(step_id: int, done: bool) -> dict[str, Any] | None:
    with _connect() as connection:
        cursor = connection.execute(
            "UPDATE steps SET done = ? WHERE id = ?", (int(done), step_id)
        )
        if cursor.rowcount == 0:
            return None
        row = connection.execute(
            "SELECT id, plan_id, title, url, done, position FROM steps WHERE id = ?",
            (step_id,),
        ).fetchone()
    return {
        "id": row["id"],
        "plan_id": row["plan_id"],
        "title": row["title"],
        "url": row["url"],
        "done": bool(row["done"]),
        "position": row["position"],
    }


def toggle_step(step_id: int) -> dict[str, Any] | None:
    with _connect() as connection:
        row = connection.execute(
            "SELECT done FROM steps WHERE id = ?", (step_id,)
        ).fetchone()
        if row is None:
            return None
        done = not bool(row["done"])
    return set_step_done(step_id, done)


def create_learning_tree(
    session_id: str, topic: str, topics: list[dict[str, Any]]
) -> int:
    with _connect() as connection:
        cursor = connection.execute(
            "INSERT INTO learning_trees (session_id, topic) VALUES (?, ?)",
            (session_id, topic),
        )
        tree_id = cursor.lastrowid
        connection.executemany(
            """
            INSERT INTO learning_nodes (
                tree_id, parent_id, position, title, description, estimated_time,
                resources_json
            ) VALUES (?, NULL, ?, ?, ?, ?, ?)
            """,
            [
                (
                    tree_id,
                    position,
                    item["title"],
                    item["description"],
                    item["estimated_time"],
                    json.dumps(item["resources"]),
                )
                for position, item in enumerate(topics, start=1)
            ],
        )
    return tree_id


def _node_tree(connection: sqlite3.Connection, tree_id: int) -> dict[str, Any] | None:
    tree = connection.execute(
        "SELECT id, topic, created_at FROM learning_trees WHERE id = ?", (tree_id,)
    ).fetchone()
    if tree is None:
        return None
    rows = connection.execute(
        """
        SELECT id, parent_id, position, title, description, estimated_time,
               resources_json, done, children_generated
        FROM learning_nodes WHERE tree_id = ? ORDER BY parent_id, position, id
        """,
        (tree_id,),
    ).fetchall()
    nodes: dict[int, dict[str, Any]] = {}
    roots: list[dict[str, Any]] = []
    for row in rows:
        node = {
            "id": row["id"],
            "parent_id": row["parent_id"],
            "position": row["position"],
            "title": row["title"],
            "description": row["description"],
            "estimated_time": row["estimated_time"],
            "resources": json.loads(row["resources_json"]),
            "done": bool(row["done"]),
            "children_generated": bool(row["children_generated"]),
            "children": [],
        }
        nodes[row["id"]] = node
        if row["parent_id"] is None:
            roots.append(node)
        else:
            parent = nodes.get(row["parent_id"])
            if parent is not None:
                parent["children"].append(node)
    return {
        "id": tree["id"],
        "topic": tree["topic"],
        "created_at": tree["created_at"],
        "nodes": roots,
    }


def get_learning_trees(session_id: str) -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT id FROM learning_trees WHERE session_id = ? ORDER BY id DESC",
            (session_id,),
        ).fetchall()
        return [
            tree
            for row in rows
            if (tree := _node_tree(connection, row["id"])) is not None
        ]


def get_learning_node(node_id: int, session_id: str) -> dict[str, Any] | None:
    with _connect() as connection:
        row = connection.execute(
            """
            SELECT n.id, n.tree_id, n.parent_id, n.title, n.description,
                   n.estimated_time, n.resources_json, n.done, n.children_generated,
                   t.topic
            FROM learning_nodes n
            JOIN learning_trees t ON t.id = n.tree_id
            WHERE n.id = ? AND t.session_id = ?
            """,
            (node_id, session_id),
        ).fetchone()
    if row is None:
        return None
    return {
        "id": row["id"],
        "tree_id": row["tree_id"],
        "parent_id": row["parent_id"],
        "title": row["title"],
        "description": row["description"],
        "estimated_time": row["estimated_time"],
        "resources": json.loads(row["resources_json"]),
        "done": bool(row["done"]),
        "children_generated": bool(row["children_generated"]),
        "topic": row["topic"],
    }


def add_learning_children(node_id: int, topics: list[dict[str, Any]]) -> bool:
    with _connect() as connection:
        node = connection.execute(
            "SELECT tree_id, children_generated FROM learning_nodes WHERE id = ?",
            (node_id,),
        ).fetchone()
        if node is None:
            return False
        if node["children_generated"]:
            return True
        connection.executemany(
            """
            INSERT INTO learning_nodes (
                tree_id, parent_id, position, title, description, estimated_time,
                resources_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    node["tree_id"],
                    node_id,
                    position,
                    item["title"],
                    item["description"],
                    item["estimated_time"],
                    json.dumps(item["resources"]),
                )
                for position, item in enumerate(topics, start=1)
            ],
        )
        connection.execute(
            "UPDATE learning_nodes SET children_generated = 1 WHERE id = ?", (node_id,)
        )
    return True


def set_learning_node_done(
    node_id: int, session_id: str, done: bool
) -> dict[str, Any] | None:
    with _connect() as connection:
        cursor = connection.execute(
            """
            UPDATE learning_nodes SET done = ?
            WHERE id = ? AND tree_id IN (
                SELECT id FROM learning_trees WHERE session_id = ?
            )
            """,
            (int(done), node_id, session_id),
        )
    if cursor.rowcount == 0:
        return None
    return get_learning_node(node_id, session_id)


def get_learning_tree(tree_id: int, session_id: str) -> dict[str, Any] | None:
    with _connect() as connection:
        owner = connection.execute(
            "SELECT 1 FROM learning_trees WHERE id = ? AND session_id = ?",
            (tree_id, session_id),
        ).fetchone()
        if owner is None:
            return None
        return _node_tree(connection, tree_id)
