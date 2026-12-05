"""Dataset loading and schema validation for intents.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class IntentRecord:
    """Validated intent entry containing tag, training patterns, and responses."""

    tag: str
    patterns: tuple[str, ...]
    responses: tuple[str, ...]


@dataclass(frozen=True)
class IntentDataset:
    """Validated collection of intents ready for training and response lookup."""

    intents: tuple[IntentRecord, ...]
    responses_by_tag: dict[str, tuple[str, ...]]

    @property
    def training_pairs(self) -> tuple[list[str], list[str]]:
        """Return parallel lists of (patterns, labels) for supervised training."""
        texts: list[str] = []
        labels: list[str] = []
        for record in self.intents:
            for pattern in record.patterns:
                texts.append(pattern)
                labels.append(record.tag)
        return texts, labels

    @property
    def tags(self) -> list[str]:
        """Return ordered list of intent tags."""
        return [record.tag for record in self.intents]


def load_intents(path: str | Path) -> IntentDataset:
    """Load and validate an intents JSON file."""
    intents_path = Path(path)
    if not intents_path.exists():
        raise FileNotFoundError(f"Intents file not found: {intents_path}")

    with intents_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    if not isinstance(raw, dict) or not isinstance(raw.get("intents"), list):
        raise ValueError("intents.json must be a JSON object with an 'intents' list.")

    records: list[IntentRecord] = []
    responses_by_tag: dict[str, tuple[str, ...]] = {}
    seen_tags: set[str] = set()

    for idx, item in enumerate(raw["intents"]):
        if not isinstance(item, dict):
            raise ValueError(f"Intent entry at index {idx} must be an object.")
        tag = str(item.get("tag", "")).strip()
        if not tag:
            raise ValueError(f"Intent entry at index {idx} is missing a non-empty 'tag'.")
        if tag in seen_tags:
            raise ValueError(f"Duplicate intent tag found: '{tag}'.")
        seen_tags.add(tag)

        patterns = tuple(
            str(p).strip() for p in item.get("patterns", []) if str(p).strip()
        )
        responses = tuple(
            str(r).strip() for r in item.get("responses", []) if str(r).strip()
        )
        if not patterns:
            raise ValueError(f"Intent '{tag}' must contain at least one pattern.")
        if not responses:
            raise ValueError(f"Intent '{tag}' must contain at least one response.")

        records.append(IntentRecord(tag=tag, patterns=patterns, responses=responses))
        responses_by_tag[tag] = responses

    if not records:
        raise ValueError("intents.json contains no intent definitions.")

    return IntentDataset(intents=tuple(records), responses_by_tag=responses_by_tag)
