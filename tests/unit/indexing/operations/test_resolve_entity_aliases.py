# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for the resolve_entity_aliases operation."""

from pathlib import Path

import pandas as pd
import pytest
from graphrag.index.operations.resolve_entity_aliases import (
    load_alias_mapping,
    resolve_entity_aliases,
)


def _entity(
    title: str,
    entity_id: str,
    description: str = "",
    text_unit_ids: list[str] | None = None,
    frequency: int = 1,
    entity_type: str = "ORGANIZATION",
) -> dict:
    return {
        "id": entity_id,
        "title": title,
        "type": entity_type,
        "description": description,
        "text_unit_ids": text_unit_ids or [],
        "frequency": frequency,
    }


def _relationship(
    source: str,
    target: str,
    rel_id: str,
    description: str = "",
    weight: float = 1.0,
    text_unit_ids: list[str] | None = None,
) -> dict:
    return {
        "id": rel_id,
        "source": source,
        "target": target,
        "description": description,
        "weight": weight,
        "text_unit_ids": text_unit_ids or [],
    }


def test_noop_when_mapping_empty():
    entities = pd.DataFrame([_entity("A", "1"), _entity("B", "2")])
    relationships = pd.DataFrame([_relationship("A", "B", "r1")])
    out_e, out_r = resolve_entity_aliases(entities, relationships, {})
    assert len(out_e) == 2
    assert len(out_r) == 1


def test_merges_alias_into_canonical():
    entities = pd.DataFrame([
        _entity(
            "Broadcom Inc.",
            "1",
            description="semiconductor and software company",
            text_unit_ids=["chunk_1"],
            frequency=3,
        ),
        _entity(
            "Broadcom",
            "2",
            description="wireless chip supplier",
            text_unit_ids=["chunk_2", "chunk_3"],
            frequency=2,
        ),
        _entity("Apple", "3", text_unit_ids=["chunk_4"], frequency=1),
    ])
    relationships = pd.DataFrame([
        _relationship("Broadcom Inc.", "Apple", "r1", weight=1.0),
        _relationship("Broadcom", "Apple", "r2", weight=2.0),
    ])

    out_e, out_r = resolve_entity_aliases(
        entities, relationships, {"Broadcom": "Broadcom Inc."}
    )

    # Broadcom entity row should be removed
    assert set(out_e["title"]) == {"Broadcom Inc.", "Apple"}

    canonical = out_e[out_e["title"] == "Broadcom Inc."].iloc[0]
    assert sorted(canonical["text_unit_ids"]) == ["chunk_1", "chunk_2", "chunk_3"]
    assert canonical["frequency"] == 5
    assert "semiconductor and software company" in canonical["description"]
    assert "wireless chip supplier" in canonical["description"]
    assert "Also known as: Broadcom" in canonical["description"]
    # Canonical's id is preserved (not the alias's)
    assert canonical["id"] == "1"

    # The two parallel edges collapse into one
    assert len(out_r) == 1
    edge = out_r.iloc[0]
    assert edge["source"] == "Broadcom Inc."
    assert edge["target"] == "Apple"
    assert edge["weight"] == 3.0


def test_drops_self_loops_when_merged_entities_were_connected():
    entities = pd.DataFrame([
        _entity("Canonical", "1"),
        _entity("Alias", "2"),
        _entity("Other", "3"),
    ])
    relationships = pd.DataFrame([
        _relationship("Alias", "Canonical", "r1", description="same as"),
        _relationship("Canonical", "Other", "r2"),
    ])

    _, out_r = resolve_entity_aliases(entities, relationships, {"Alias": "Canonical"})

    assert len(out_r) == 1
    assert {out_r.iloc[0]["source"], out_r.iloc[0]["target"]} == {
        "Canonical",
        "Other",
    }


def test_warns_and_skips_unknown_canonical(caplog):
    entities = pd.DataFrame([_entity("A", "1"), _entity("B", "2")])
    relationships = pd.DataFrame([_relationship("A", "B", "r1")])
    with caplog.at_level("WARNING"):
        out_e, _ = resolve_entity_aliases(
            entities, relationships, {"A": "DoesNotExist"}
        )
    assert len(out_e) == 2
    assert "not found in entities" in caplog.text


def test_warns_and_skips_unknown_alias(caplog):
    entities = pd.DataFrame([_entity("A", "1"), _entity("B", "2")])
    relationships = pd.DataFrame([_relationship("A", "B", "r1")])
    with caplog.at_level("WARNING"):
        out_e, _ = resolve_entity_aliases(entities, relationships, {"Ghost": "A"})
    assert len(out_e) == 2
    assert "nothing to merge" in caplog.text


def test_handles_multiple_aliases_per_canonical():
    entities = pd.DataFrame([
        _entity("Broadcom Inc.", "1", text_unit_ids=["c1"], frequency=1),
        _entity("Broadcom", "2", text_unit_ids=["c2"], frequency=1),
        _entity("Avago Technologies", "3", text_unit_ids=["c3"], frequency=2),
        _entity("AVGO", "4", text_unit_ids=["c4"], frequency=1),
    ])
    relationships = pd.DataFrame([_relationship("Broadcom", "AVGO", "r1")])

    out_e, _ = resolve_entity_aliases(
        entities,
        relationships,
        {
            "Broadcom": "Broadcom Inc.",
            "Avago Technologies": "Broadcom Inc.",
            "AVGO": "Broadcom Inc.",
        },
    )
    assert len(out_e) == 1
    canonical = out_e.iloc[0]
    assert canonical["title"] == "Broadcom Inc."
    assert canonical["frequency"] == 5
    assert sorted(canonical["text_unit_ids"]) == ["c1", "c2", "c3", "c4"]
    # All alias names visible in the description
    for alias in ("Broadcom", "Avago Technologies", "AVGO"):
        assert alias in canonical["description"]


def test_load_alias_mapping_from_yaml(tmp_path: Path):
    mapping_file = tmp_path / "aliases.yaml"
    mapping_file.write_text(
        """
- canonical: "Broadcom Inc."
  aliases: ["Broadcom", "Avago Technologies", "AVGO"]
- canonical: "Apple Inc."
  aliases: ["Apple", "AAPL"]
""".strip(),
        encoding="utf-8",
    )

    mapping = load_alias_mapping(mapping_file)
    assert mapping == {
        "Broadcom": "Broadcom Inc.",
        "Avago Technologies": "Broadcom Inc.",
        "AVGO": "Broadcom Inc.",
        "Apple": "Apple Inc.",
        "AAPL": "Apple Inc.",
    }


def test_load_alias_mapping_rejects_conflicting_alias(tmp_path: Path):
    mapping_file = tmp_path / "aliases.yaml"
    mapping_file.write_text(
        """
- canonical: "A"
  aliases: ["X"]
- canonical: "B"
  aliases: ["X"]
""".strip(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="mapped to both"):
        load_alias_mapping(mapping_file)


def test_load_alias_mapping_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_alias_mapping(tmp_path / "does-not-exist.yaml")


def test_load_alias_mapping_rejects_non_list(tmp_path: Path):
    mapping_file = tmp_path / "aliases.yaml"
    mapping_file.write_text("not_a_list: true", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML list"):
        load_alias_mapping(mapping_file)
