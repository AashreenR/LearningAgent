import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evals" / "datasets" / "tree_edits_v1.jsonl"
FIXTURE_DIR = ROOT / "evals" / "fixtures" / "trees"


def collect_title_paths(nodes, ancestors=()):
    paths = set()
    for node in nodes:
        path = (*ancestors, node["title"])
        paths.add(path)
        paths.update(collect_title_paths(node["children"], path))
    return paths


def test_tree_edit_dataset_paths_exist_in_fixtures():
    fixture_paths = {}
    with DATASET_PATH.open(encoding="utf-8") as dataset_file:
        examples = [
            (line_number, json.loads(line))
            for line_number, line in enumerate(dataset_file, start=1)
            if line.strip()
        ]

    for line_number, example in examples:
        fixture_name = example["inputs"]["tree_fixture"]
        if fixture_name not in fixture_paths:
            fixture_path = FIXTURE_DIR / f"{fixture_name.replace('_', '-')}.json"
            fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
            fixture_paths[fixture_name] = collect_title_paths(fixture["nodes"])

        title_paths = fixture_paths[fixture_name]
        reference = example["reference_outputs"]

        paths = reference.get("path")
        if paths is not None:
            assert tuple(paths) in title_paths, (
                f"{DATASET_PATH}:{line_number}: path {paths!r} "
                f"does not exist in {fixture_name}"
            )

        for path in reference.get("paths", []):
            assert tuple(path) in title_paths, (
                f"{DATASET_PATH}:{line_number}: path {path!r} "
                f"does not exist in {fixture_name}"
            )

        for parent_path in reference.get("acceptable_parent_paths") or []:
            assert not parent_path or tuple(parent_path) in title_paths, (
                f"{DATASET_PATH}:{line_number}: acceptable parent path "
                f"{parent_path!r} does not exist in {fixture_name}"
            )
