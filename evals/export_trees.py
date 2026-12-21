from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import db


FIXTURE_DIR = ROOT / "evals" / "fixtures" / "trees"


def slugify(topic: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")
    return slug or "untitled"


def clean_node(node: dict[str, Any]) -> dict[str, Any]:
    return {
        "title": node["title"],
        "description": node["description"],
        "estimated_time": node["estimated_time"],
        "resources": node["resources"],
        "children": [clean_node(child) for child in node.get("children", [])],
    }


def clean_tree(tree: dict[str, Any]) -> dict[str, Any]:
    return {
        "topic": tree["topic"],
        "nodes": [clean_node(node) for node in tree["nodes"]],
    }


def get_session_ids() -> list[str]:
    with sqlite3.connect(db.DB_PATH) as connection:
        rows = connection.execute(
            "SELECT DISTINCT session_id FROM learning_trees ORDER BY session_id"
        ).fetchall()
    return [row[0] for row in rows]


def export_trees(output_dir: Path = FIXTURE_DIR) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    used_slugs: dict[str, int] = {}

    for session_id in get_session_ids():
        for summary in db.get_learning_trees(session_id):
            tree_id = summary["id"]
            tree = db.get_learning_tree(tree_id, session_id)
            if tree is None:
                continue

            slug = slugify(tree["topic"])
            count = used_slugs.get(slug, 0)
            used_slugs[slug] = count + 1
            filename = slug if count == 0 else f"{slug}-{count + 1}"
            path = output_dir / f"{filename}.json"

            path.write_text(
                json.dumps(clean_tree(tree), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            exported.append(path)

    return exported


if __name__ == "__main__":
    export_trees()
