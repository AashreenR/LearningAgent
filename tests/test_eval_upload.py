import json
from pathlib import Path

import pytest

from evals import upload_dataset


ROOT = Path(__file__).resolve().parents[1]


class FakeClient:
    def __init__(self, dataset_exists, existing_examples=()):
        self.dataset_exists = dataset_exists
        self.existing_examples = existing_examples
        self.created_dataset = False
        self.uploaded = None

    def has_dataset(self, *, dataset_name):
        assert dataset_name == upload_dataset.DATASET_NAME
        return self.dataset_exists

    def list_examples(self, *, dataset_name, limit):
        assert dataset_name == upload_dataset.DATASET_NAME
        assert limit == 1
        return iter(self.existing_examples)

    def create_dataset(self, *, dataset_name):
        assert dataset_name == upload_dataset.DATASET_NAME
        self.created_dataset = True

    def create_examples(self, *, dataset_name, examples):
        assert dataset_name == upload_dataset.DATASET_NAME
        self.uploaded = examples


def test_upload_creates_missing_dataset_and_expands_fixture_inputs():
    client = FakeClient(dataset_exists=False)

    count = upload_dataset.upload_dataset(client)

    assert client.created_dataset is True
    assert client.uploaded is not None
    assert count == len(client.uploaded) == 25
    first = client.uploaded[0]
    expected_tree = json.loads(
        (ROOT / "evals" / "fixtures" / "trees" / "ai-engineering.json").read_text(
            encoding="utf-8"
        )
    )
    assert first["inputs"]["tree_fixture"] == expected_tree
    assert set(first) == {"inputs", "reference_outputs", "metadata"}


def test_upload_refuses_dataset_that_already_has_examples():
    client = FakeClient(dataset_exists=True, existing_examples=[object()])

    with pytest.raises(SystemExit, match="already has examples"):
        upload_dataset.upload_dataset(client)

    assert client.created_dataset is False
    assert client.uploaded is None


def test_upload_reuses_existing_empty_dataset():
    client = FakeClient(dataset_exists=True)

    count = upload_dataset.upload_dataset(client)

    assert client.created_dataset is False
    assert client.uploaded is not None
    assert count == len(client.uploaded) == 25
