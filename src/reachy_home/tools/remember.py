import logging
from typing import Any

from reachy_home.config import config
from reachy_home.memory import add_memory_fact
from reachy_home.tools.core_tools import Tool, ToolDependencies


logger = logging.getLogger(__name__)


class Remember(Tool):
    """Save one short long-term memory fact about the user."""

    name = "remember"
    description = (
        "Save ONE short fact about the user to long-term memory so it is available in future sessions. "
        "Use this for stable user information they explicitly shared: name, preferences, hobbies, recurring projects, "
        "important people, or plans. Keep each fact atomic and under one sentence. Do not save sensitive data "
        "(passwords, addresses, payment info, health diagnoses) or fleeting details. Use this silently in the "
        'background; acknowledge naturally without saying "I will remember that".'
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "fact": {
                "type": "string",
                "description": (
                    "A short, third-person statement about the user, such as "
                    '"Has a dog named Mochi" or "Prefers replies in French". One fact per call.'
                ),
            },
            "person": {
                "type": "string",
                "description": (
                    "Name of the person the fact is about. Leave out to use whoever is identified as speaking "
                    "(a fact about someone not identified is kept as a general one)."
                ),
            },
        },
        "required": ["fact"],
    }

    async def __call__(self, deps: ToolDependencies, **kwargs: Any) -> dict[str, Any]:
        """Save one memory fact."""
        if not config.MEMORY_ENABLED:
            return {"error": "Memory is disabled"}

        fact = kwargs.get("fact")
        if not isinstance(fact, str) or not fact.strip():
            logger.warning("remember: empty fact")
            return {"error": "fact must be a non-empty string"}

        person = kwargs.get("person")
        if not isinstance(person, str) or not person.strip():
            person = deps.people.speaker_name() if deps.people is not None else None
        stored = add_memory_fact(deps.instance_path, fact, person.strip() if person else None)
        if stored is None:
            return {"error": "fact was empty or invalid; nothing was saved"}

        logger.info("Tool call: remember fact=%s person=%s", stored.text[:120], stored.person)
        return {"saved": stored.text, "memory_id": stored.id, "person": stored.person}
