from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langsmith import Client


ROOT = Path(__file__).resolve().parent
DATASET_NAME = "tree-edits-v1"
DATASET_PATH = ROOT / "datasets" / "tree_edits_v1.jsonl"
FIXTURE_DIR = ROOT / "fixtures" / "trees"


def load_examples() -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    with DATASET_PATH.open(encoding="utf-8") as dataset_file:
        for line in dataset_file:
            if not line.strip():
                continue
            record = json.loads(line)
            inputs = dict(record["inputs"])
            fixture_name = inputs["tree_fixture"]
            fixture_path = FIXTURE_DIR / f"{fixture_name.replace('_', '-')}.json"
            inputs["tree_fixture"] = json.loads(
                fixture_path.read_text(encoding="utf-8")
            )
            examples.append(
                {
                    "inputs": inputs,
                    "reference_outputs": record["reference_outputs"],
                    "metadata": record["metadata"],
                }
            )
    return examples


def upload_dataset(client: Client | None = None) -> int:
    if client is None:
        client = Client()

    dataset_exists = client.has_dataset(dataset_name=DATASET_NAME)
    if dataset_exists:
        existing_example = next(
            client.list_examples(dataset_name=DATASET_NAME, limit=1), None
        )
        if existing_example is not None:
            raise SystemExit(
                f"Dataset {DATASET_NAME!r} already has examples; "
                "refusing to upload duplicates."
            )

    examples = load_examples()
    if not dataset_exists:
        client.create_dataset(dataset_name=DATASET_NAME)

    client.create_examples(dataset_name=DATASET_NAME, examples=examples)
    return len(examples)


if __name__ == "__main__":
    load_dotenv()
    count = upload_dataset()
    print(f"Uploaded {count} examples to dataset {DATASET_NAME!r}.")
