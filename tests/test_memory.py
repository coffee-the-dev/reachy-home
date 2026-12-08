import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import reachy_home.prompts as prompts_mod
from reachy_home.config import config
from reachy_home.memory import (
    MAX_FACTS,
    MAX_FACT_CHARS,
    MemoryFact,
    add_memory_fact,
    list_memory_facts,
    clear_memory_facts,
    forget_memory_fact,
    format_memory_for_prompt,
    memory_path_for_instance,
)
from reachy_home.tools.forget import Forget
from reachy_home.tools.remember import Remember
from reachy_home.tools.core_tools import ToolDependencies


def test_memory_store_adds_dedupes_caps_and_formats(tmp_path: Path) -> None:
    """Memory facts should be normalized, deduplicated, capped, and prompt-formatted."""
    first = add_memory_fact(tmp_path, "  Likes   jazz  ")
    duplicate = add_memory_fact(tmp_path, "likes jazz")

    assert first is not None
    assert duplicate == first
    assert [fact.text for fact in list_memory_facts(tmp_path)] == ["Likes jazz"]

    long_text = "x" * (MAX_FACT_CHARS + 20)
    stored_long = add_memory_fact(tmp_path, long_text)

    assert stored_long is not None
    assert len(stored_long.text) == MAX_FACT_CHARS
    assert stored_long.text.endswith("...")

    for index in range(MAX_FACTS + 5):
        add_memory_fact(tmp_path, f"Fact {index}")

    facts = list_memory_facts(tmp_path)
    assert len(facts) == MAX_FACTS
    assert facts[0].text == f"Fact {MAX_FACTS + 4}"
    assert "Likes jazz" not in [fact.text for fact in facts]

    prompt = format_memory_for_prompt(tmp_path)
    assert prompt.startswith("Things you remember about the user")
    assert f"- Fact {MAX_FACTS + 4}" in prompt


def test_memory_store_reads_mobile_json_shape_and_forgets_by_query(tmp_path: Path) -> None:
    """The Python store should preserve the mobile app JSON envelope shape."""
    path = memory_path_for_instance(tmp_path)
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "facts": [
                    {"id": "m_1", "text": "Likes jazz", "createdAt": 1000},
                    {"id": "m_2", "text": "Likes jazz piano", "createdAt": 900},
                    {"id": "bad"},
                ],
            }
        ),
        encoding="utf-8",
    )

    result = forget_memory_fact(tmp_path, query="jazz")

    assert result.removed == MemoryFact(id="m_1", text="Likes jazz", created_at=1000)
    assert [candidate.text for candidate in result.candidates] == ["Likes jazz", "Likes jazz piano"]
    assert [fact.text for fact in list_memory_facts(tmp_path)] == ["Likes jazz piano"]


@pytest.mark.asyncio
async def test_memory_tools_use_instance_storage(tmp_path: Path) -> None:
    """Remember and forget tools should read/write through ToolDependencies.instance_path."""
    deps = ToolDependencies(
        reachy_mini=MagicMock(),
        movement_manager=MagicMock(),
        instance_path=tmp_path,
    )

    remember_result = await Remember()(deps, fact="Has a dog named Mochi")
    forget_result = await Forget()(deps, query="Mochi")

    assert remember_result["saved"] == "Has a dog named Mochi"
    assert forget_result["removed"] == "Has a dog named Mochi"
    assert list_memory_facts(tmp_path) == []


def test_prompt_includes_memory_fragment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Session instructions should prepend saved memories for the active app instance."""
    monkeypatch.setattr(config, "REACHY_MINI_CUSTOM_PROFILE", None)
    clear_memory_facts(tmp_path)
    add_memory_fact(tmp_path, "Prefers concise answers")

    instructions = prompts_mod.get_session_instructions(instance_path=tmp_path)

    assert instructions.startswith("Things you remember about the user")
    assert "- Prefers concise answers" in instructions
    assert "## IDENTITY" in instructions


def test_facts_without_a_person_still_load_and_stay_general(tmp_path: Path) -> None:
    """A memory file from before per-person memory loads with every fact general, and is written back unchanged."""
    path = memory_path_for_instance(tmp_path)
    path.write_text(json.dumps({"version": 1, "facts": [{"id": "m_1", "text": "Likes jazz", "createdAt": 1000}]}))

    (fact,) = list_memory_facts(tmp_path)
    add_memory_fact(tmp_path, "Has a dog")

    assert fact.person is None
    assert "person" not in json.loads(path.read_text())["facts"][1]


@pytest.mark.asyncio
async def test_remember_tags_the_fact_with_the_identified_speaker_or_the_named_person(tmp_path: Path) -> None:
    """The speaker is the default owner of a fact, an explicit person wins, and nobody known leaves it general."""
    people = MagicMock()
    people.speaker_name.return_value = "Alex"
    deps = ToolDependencies(
        reachy_mini=MagicMock(), movement_manager=MagicMock(), instance_path=tmp_path, people=people
    )

    by_speaker = await Remember()(deps, fact="Likes jazz")
    explicit = await Remember()(deps, fact="Is allergic to nuts", person="Bea")
    people.speaker_name.return_value = None
    unknown = await Remember()(deps, fact="Lives in Lyon")

    assert [by_speaker["person"], explicit["person"], unknown["person"]] == ["Alex", "Bea", None]
    assert {fact.text: fact.person for fact in list_memory_facts(tmp_path)} == {
        "Likes jazz": "Alex",
        "Is allergic to nuts": "Bea",
        "Lives in Lyon": None,
    }


def test_the_same_sentence_about_two_people_is_two_facts(tmp_path: Path) -> None:
    """Deduplication is per person: Bea liking jazz does not swallow Alex liking jazz."""
    alex = add_memory_fact(tmp_path, "Likes jazz", person="Alex")
    bea = add_memory_fact(tmp_path, "likes jazz", person="Bea")
    again = add_memory_fact(tmp_path, "Likes jazz", person="Alex")

    assert alex is not None and bea is not None and alex.id != bea.id
    assert again == alex


def test_prompt_lists_general_facts_then_a_section_per_person(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The model sees which facts are about whom."""
    monkeypatch.setattr(config, "MEMORY_ENABLED", True)
    add_memory_fact(tmp_path, "The house is blue")
    add_memory_fact(tmp_path, "Likes jazz", person="Bea")
    add_memory_fact(tmp_path, "Plays chess", person="Alex")
    add_memory_fact(tmp_path, "Has a dog", person="Bea")

    prompt = format_memory_for_prompt(tmp_path)

    assert prompt.splitlines()[2:] == [
        "- The house is blue",
        "Several people talk to you. Use a name only when you are told who is speaking or in front of you, "
        "never from these facts alone.",
        "About Alex:",
        "- Plays chess",
        "About Bea:",
        "- Has a dog",
        "- Likes jazz",
    ]
