"""Story Bible models and prompt construction for narrative roleplay."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class NarrativeStructure(str, Enum):
    THREE_ACT = "three_act"
    KISHOTENKETSU = "kishotenketsu"


@dataclass
class StoryAct:
    key: str
    name: str
    goal: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError("Each act must have a non-empty key")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Each act must have a non-empty name")
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise ValueError(f"Act {self.name!r} must have a defined goal")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StoryAct:
        if not isinstance(data, dict):
            raise ValueError("Each act must be an object")
        return cls(key=data["key"], name=data["name"], goal=data["goal"])

    def to_dict(self) -> dict[str, str]:
        return {"key": self.key, "name": self.name, "goal": self.goal}


@dataclass
class WorldRule:
    text: str
    hard_constraint: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("World rules must have non-empty text")
        if not isinstance(self.hard_constraint, bool):
            raise ValueError("hard_constraint must be a boolean")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldRule:
        if not isinstance(data, dict):
            raise ValueError("Each world rule must be an object")
        return cls(
            text=data["text"],
            hard_constraint=data.get("hard_constraint", True),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "hard_constraint": self.hard_constraint}


_DEFAULT_ACTS: dict[NarrativeStructure, tuple[StoryAct, ...]] = {
    NarrativeStructure.THREE_ACT: (
        StoryAct(
            "setup",
            "Setup",
            "Establish the protagonist, their world, and the central stakes that "
            "will draw them into the story.",
        ),
        StoryAct(
            "confrontation",
            "Confrontation",
            "Escalate the central conflict through meaningful obstacles, choices, "
            "and consequences.",
        ),
        StoryAct(
            "resolution",
            "Resolution",
            "Resolve the central conflict and show the consequences of the "
            "protagonist's choices.",
        ),
    ),
    NarrativeStructure.KISHOTENKETSU: (
        StoryAct("ki", "Ki", "Introduce the setting, characters, and ordinary situation."),
        StoryAct("sho", "Sho", "Develop the established situation and its details."),
        StoryAct("ten", "Ten", "Introduce a surprising turn that reframes the situation."),
        StoryAct(
            "ketsu",
            "Ketsu",
            "Bring the elements together and resolve the new understanding.",
        ),
    ),
}


def _default_acts(mode: NarrativeStructure) -> list[StoryAct]:
    return [
        StoryAct(key=act.key, name=act.name, goal=act.goal)
        for act in _DEFAULT_ACTS[mode]
    ]


@dataclass
class StoryBible:
    premise: str = ""
    structure_mode: NarrativeStructure = NarrativeStructure.THREE_ACT
    acts: list[StoryAct] | None = None
    current_act: str | None = None
    world_rules: list[WorldRule] = field(default_factory=list)
    characters: list[dict[str, Any]] = field(default_factory=list)
    memories: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        try:
            self.structure_mode = NarrativeStructure(self.structure_mode)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Unsupported narrative structure: {self.structure_mode!r}"
            ) from exc

        if not isinstance(self.premise, str):
            raise ValueError("premise must be a string")
        if self.acts is None:
            self.acts = _default_acts(self.structure_mode)
        else:
            if not isinstance(self.acts, list):
                raise ValueError("acts must be a list")
            try:
                self.acts = [
                    act if isinstance(act, StoryAct) else StoryAct.from_dict(act)
                    for act in self.acts
                ]
            except (KeyError, TypeError) as exc:
                raise ValueError("Each act must define key, name, and goal") from exc
        if not self.acts:
            raise ValueError("A Story Bible must define at least one act")

        if not isinstance(self.world_rules, list):
            raise ValueError("world_rules must be a list")
        try:
            self.world_rules = [
                rule if isinstance(rule, WorldRule) else WorldRule.from_dict(rule)
                for rule in self.world_rules
            ]
        except (KeyError, TypeError) as exc:
            raise ValueError("Each world rule must define text") from exc

        if not isinstance(self.characters, list) or not all(
            isinstance(character, dict) for character in self.characters
        ):
            raise ValueError("characters must be a list of objects")
        if not isinstance(self.memories, list) or not all(
            isinstance(memory, str) for memory in self.memories
        ):
            raise ValueError("memories must be a list of strings")

        act_keys = [act.key for act in self.acts]
        if len(set(act_keys)) != len(act_keys):
            raise ValueError("Act keys must be unique")
        if self.current_act is None:
            self.current_act = self.acts[0].key
        elif not isinstance(self.current_act, str) or self.current_act not in act_keys:
            raise ValueError("current_act must match an act key in this Story Bible")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StoryBible:
        if not isinstance(data, dict):
            raise ValueError("Story Bible data must be an object")
        return cls(
            premise=data.get("premise", ""),
            structure_mode=data.get("structure_mode", NarrativeStructure.THREE_ACT),
            acts=data.get("acts"),
            current_act=data.get("current_act"),
            world_rules=data.get("world_rules", []),
            characters=data.get("characters", []),
            memories=data.get("memories", []),
        )

    @classmethod
    def from_json(cls, value: str) -> StoryBible:
        try:
            data = json.loads(value)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError("Story Bible must be valid JSON") from exc
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "premise": self.premise,
            "structure_mode": self.structure_mode.value,
            "acts": [act.to_dict() for act in self.acts or []],
            "current_act": self.current_act,
            "world_rules": [rule.to_dict() for rule in self.world_rules],
            "characters": self.characters,
            "memories": self.memories,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    def set_structure_mode(self, mode: NarrativeStructure | str) -> None:
        try:
            new_mode = NarrativeStructure(mode)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Unsupported narrative structure: {mode!r}") from exc
        if new_mode == self.structure_mode:
            return
        self.structure_mode = new_mode
        self.acts = _default_acts(new_mode)
        self.current_act = self.acts[0].key


def build_story_bible_context(bible: StoryBible | dict[str, Any]) -> str:
    """Render the active Story Bible as explicit DM instructions and context."""
    if not isinstance(bible, StoryBible):
        bible = StoryBible.from_dict(bible)

    act = next(act for act in bible.acts or [] if act.key == bible.current_act)
    lines = [
        "STORY BIBLE - DM GUIDANCE",
        "Preserve player freedom: never dictate the player's actions, thoughts, "
        "or decisions, and do not railroad them.",
        "Generate occasional in-world hooks that gently connect the player's "
        "choices to the current act goal. Offer openings, not forced outcomes.",
        f"Structure: {bible.structure_mode.value}",
        f"Current act: {act.name}",
        f"Current act goal: {act.goal}",
    ]
    if bible.premise:
        lines.append(f"Premise: {bible.premise}")

    hard_rules = [rule.text for rule in bible.world_rules if rule.hard_constraint]
    soft_rules = [rule.text for rule in bible.world_rules if not rule.hard_constraint]
    if hard_rules:
        lines.append(
            "Hard world rules (absolute constraints): "
            + "; ".join(hard_rules)
            + ". These rules override free improvisation and hook ideas; never "
            "contradict them. Find a compatible alternative."
        )
    if soft_rules:
        lines.append("World details (flexible guidance): " + "; ".join(soft_rules))
    if bible.characters:
        lines.append("Characters: " + json.dumps(bible.characters, ensure_ascii=False))
    if bible.memories:
        lines.append("Story memories: " + json.dumps(bible.memories, ensure_ascii=False))
    return "\n".join(lines)


def generate_story_bible(
    *,
    premise: str,
    model: str,
    ollama_client: Any,
    structure_mode: NarrativeStructure | str = NarrativeStructure.THREE_ACT,
    characters: list[dict[str, Any]] | None = None,
    memories: list[str] | None = None,
) -> StoryBible:
    """Ask the configured chat model for a premise-based, validated Story Bible."""
    if not isinstance(premise, str) or not premise.strip():
        raise ValueError("premise must be a non-empty string")
    try:
        mode = NarrativeStructure(structure_mode)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Unsupported narrative structure: {structure_mode!r}"
        ) from exc

    expected_acts = _DEFAULT_ACTS[mode]
    act_outline = ", ".join(f"{act.key} ({act.name})" for act in expected_acts)
    generation_prompt = (
        "Create a Story Bible from the premise and supplied story context. "
        "Retain and build on supplied characters and memories. "
        "Return only valid JSON with "
        "these fields: acts (an array of objects with key, name, and a clear "
        "non-empty goal), world_rules (objects with text and hard_constraint), "
        "characters (objects), and memories (strings). Every act must have a "
        f"defined goal. Use structure mode {mode.value!r} with acts in this "
        f"order: {act_outline}. Do not add markdown "
        "or prose outside the JSON."
    )
    existing_context = json.dumps(
        {
            "premise": premise.strip(),
            "characters": characters or [],
            "memories": memories or [],
        },
        ensure_ascii=False,
    )
    response = ollama_client.chat(
        model=model,
        messages=[
            {"role": "system", "content": generation_prompt},
            {"role": "user", "content": existing_context},
        ],
    )
    try:
        generated = json.loads(response)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ValueError("The model did not return valid Story Bible JSON") from exc
    if not isinstance(generated, dict):
        raise ValueError("The model must return a Story Bible JSON object")
    if not isinstance(generated.get("acts"), list) or not generated["acts"]:
        raise ValueError("The model did not generate Story Bible acts")
    try:
        generated_acts = [StoryAct.from_dict(act) for act in generated["acts"]]
    except (KeyError, TypeError) as exc:
        raise ValueError("Each generated act must define key, name, and goal") from exc
    expected_keys = [act.key for act in expected_acts]
    if [act.key for act in generated_acts] != expected_keys:
        raise ValueError(f"The model must generate acts in this order: {act_outline}")

    generated["premise"] = premise.strip()
    generated["structure_mode"] = mode.value
    for field_name, existing in (
        ("characters", characters or []),
        ("memories", memories or []),
    ):
        generated_values = generated.get(field_name, [])
        if not isinstance(generated_values, list):
            raise ValueError(f"Generated {field_name} must be a list")
        generated[field_name] = list(existing) + [
            item for item in generated_values if item not in existing
        ]
    return StoryBible.from_dict(generated)
