"""Story Bible models, 1-in-7 structure selection, prompt rendering, and silent act checks."""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

ACT_CHECK_INTERVAL = 3
ACT_CHECK_OPTIONS = {"num_predict": 40, "temperature": 0.1}
STORY_BIBLE_GEN_OPTIONS = {"num_predict": 550, "temperature": 0.6}


class NarrativeStructure(str, Enum):
    FREEFORM = "freeform"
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
        self.key = self.key.strip()
        self.name = self.name.strip()
        self.goal = self.goal.strip()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StoryAct:
        if not isinstance(data, dict):
            raise ValueError("Each act must be an object")
        return cls(
            key=str(data["key"]),
            name=str(data["name"]),
            goal=str(data["goal"]),
        )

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
        self.text = self.text.strip()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldRule:
        if isinstance(data, str):
            return cls(text=data, hard_constraint=True)
        if not isinstance(data, dict):
            raise ValueError("Each world rule must be an object")
        return cls(
            text=str(data["text"]),
            hard_constraint=bool(data.get("hard_constraint", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "hard_constraint": self.hard_constraint}


_DEFAULT_ACTS: dict[NarrativeStructure, tuple[StoryAct, ...]] = {
    NarrativeStructure.FREEFORM: (),
    NarrativeStructure.THREE_ACT: (
        StoryAct(
            "setup",
            "Setup",
            "Establish the protagonist, their world, and the central stakes that draw them in.",
        ),
        StoryAct(
            "confrontation",
            "Confrontation",
            "Escalate the central conflict through meaningful obstacles, choices, and consequences.",
        ),
        StoryAct(
            "resolution",
            "Resolution",
            "Resolve the central conflict and show the consequences of the player's choices.",
        ),
    ),
    NarrativeStructure.KISHOTENKETSU: (
        StoryAct("ki", "Ki", "Introduce the setting, characters, and ordinary situation."),
        StoryAct("sho", "Sho", "Develop the established situation, relationships, and details."),
        StoryAct("ten", "Ten", "Introduce a surprising turn that reframes the situation."),
        StoryAct(
            "ketsu",
            "Ketsu",
            "Bring the elements together and resolve the new understanding.",
        ),
    ),
}


def default_acts(mode: NarrativeStructure) -> list[StoryAct]:
    return [
        StoryAct(key=act.key, name=act.name, goal=act.goal)
        for act in _DEFAULT_ACTS[mode]
    ]


def choose_auto_structure(rng: Any = None) -> NarrativeStructure:
    """Pick Kishotenketsu ~1 in 7 times and Three-Act ~6 in 7 times."""
    chooser = rng if rng is not None else random
    if chooser.randrange(7) == 0:
        return NarrativeStructure.KISHOTENKETSU
    return NarrativeStructure.THREE_ACT


def normalize_structure_mode(
    value: NarrativeStructure | str | None,
    *,
    default: NarrativeStructure = NarrativeStructure.FREEFORM,
) -> NarrativeStructure:
    if value is None:
        return default
    if isinstance(value, NarrativeStructure):
        return value
    cleaned = str(value).strip().lower()
    if not cleaned:
        return default
    try:
        return NarrativeStructure(cleaned)
    except ValueError as exc:
        raise ValueError(f"Unsupported narrative structure: {value!r}") from exc


@dataclass
class StoryBible:
    premise: str = ""
    structure_mode: NarrativeStructure = NarrativeStructure.FREEFORM
    acts: list[StoryAct] | None = None
    current_act: str | None = None
    world_rules: list[WorldRule] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.structure_mode = normalize_structure_mode(
            self.structure_mode, default=NarrativeStructure.FREEFORM
        )
        if not isinstance(self.premise, str):
            raise ValueError("premise must be a string")
        self.premise = self.premise.strip()

        if self.structure_mode is NarrativeStructure.FREEFORM:
            self.acts = []
            self.current_act = None
        else:
            if self.acts is None or len(self.acts) == 0:
                self.acts = default_acts(self.structure_mode)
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
            act_keys = [act.key for act in self.acts]
            if self.current_act is None or self.current_act not in act_keys:
                self.current_act = act_keys[0]

        if not isinstance(self.world_rules, list):
            raise ValueError("world_rules must be a list")
        parsed_rules: list[WorldRule] = []
        for rule in self.world_rules:
            if isinstance(rule, WorldRule):
                parsed_rules.append(rule)
            elif isinstance(rule, dict):
                text = rule.get("text")
                if isinstance(text, str) and text.strip():
                    parsed_rules.append(WorldRule.from_dict(rule))
            elif isinstance(rule, str) and rule.strip():
                parsed_rules.append(WorldRule(text=rule.strip(), hard_constraint=True))
            else:
                raise ValueError("Each world rule must have non-empty text")
        self.world_rules = parsed_rules

    def is_empty(self) -> bool:
        return (
            self.structure_mode is NarrativeStructure.FREEFORM
            and not self.premise
            and not self.world_rules
        )

    def current_act_obj(self) -> StoryAct | None:
        if not self.acts or not self.current_act:
            return None
        for act in self.acts:
            if act.key == self.current_act:
                return act
        return self.acts[0]

    def next_act_obj(self) -> StoryAct | None:
        if not self.acts or not self.current_act:
            return None
        for index, act in enumerate(self.acts):
            if act.key == self.current_act and index + 1 < len(self.acts):
                return self.acts[index + 1]
        return None

    def advance_act(self) -> StoryBible:
        next_act = self.next_act_obj()
        if next_act is None:
            return self
        return StoryBible(
            premise=self.premise,
            structure_mode=self.structure_mode,
            acts=[StoryAct(a.key, a.name, a.goal) for a in (self.acts or [])],
            current_act=next_act.key,
            world_rules=[
                WorldRule(r.text, r.hard_constraint) for r in self.world_rules
            ],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "premise": self.premise,
            "structure_mode": self.structure_mode.value,
            "acts": [act.to_dict() for act in (self.acts or [])],
            "current_act": self.current_act,
            "world_rules": [rule.to_dict() for rule in self.world_rules],
        }

    def to_json(self) -> str:
        if self.is_empty():
            return ""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> StoryBible:
        if not isinstance(data, dict) or not data:
            return cls()
        return cls(
            premise=data.get("premise", "") or "",
            structure_mode=data.get("structure_mode", NarrativeStructure.FREEFORM),
            acts=data.get("acts"),
            current_act=data.get("current_act"),
            world_rules=data.get("world_rules") or [],
        )

    @classmethod
    def from_json(cls, raw: str | None) -> StoryBible:
        if not isinstance(raw, str) or not raw.strip():
            return cls()
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError):
            return cls()
        if not isinstance(parsed, dict):
            return cls()
        try:
            return cls.from_dict(parsed)
        except ValueError:
            return cls()


def render_story_bible_prompt(
    bible: StoryBible | dict[str, Any] | str | None,
    *,
    include_premise: bool = True,
) -> str:
    """Render a compact, non-railroading Story Bible block for the chat system prompt."""
    if isinstance(bible, str):
        bible = StoryBible.from_json(bible)
    elif isinstance(bible, dict):
        bible = StoryBible.from_dict(bible)
    elif bible is None:
        return ""

    if bible.is_empty():
        return ""
    if (
        not include_premise
        and bible.structure_mode is NarrativeStructure.FREEFORM
        and not bible.world_rules
    ):
        return ""

    lines = [
        "STORY BIBLE (GM GUIDANCE)",
        "Preserve player freedom: never dictate the player's actions, thoughts, or "
        "decisions, and do not railroad them. Offer natural in-world hooks and "
        "openings, not forced outcomes. Pace slowly across many turns—never rush "
        "to finish an act or time-skip through a whole scene in one reply.",
    ]
    if include_premise and bible.premise:
        lines.append(f"Premise: {bible.premise}")

    act = bible.current_act_obj()
    if act is not None:
        lines.append(f"Structure: {bible.structure_mode.value}")
        lines.append(f"Current act: {act.name} — {act.goal}")
        next_act = bible.next_act_obj()
        if next_act is not None:
            lines.append(
                f"Upcoming act (foreshadow naturally, do not rush): {next_act.name} — {next_act.goal}"
            )

    hard_rules = [rule.text for rule in bible.world_rules if rule.hard_constraint]
    soft_rules = [rule.text for rule in bible.world_rules if not rule.hard_constraint]
    if hard_rules:
        lines.append(
            "Hard world rules (absolute constraints, never contradict): "
            + "; ".join(hard_rules)
        )
    if soft_rules:
        lines.append("World details (flexible guidance): " + "; ".join(soft_rules))

    return "\n".join(lines)


def _extract_act_goal(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, dict):
        for key in ("goal", "description", "objective", "summary", "plot", "text"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def parse_generated_story_bible(
    raw_bible: Any,
    *,
    structure_mode: NarrativeStructure,
    fallback_premise: str = "",
) -> StoryBible:
    """Build a valid StoryBible from LLM-generated JSON with safe fallbacks."""
    data = raw_bible if isinstance(raw_bible, dict) else {}
    premise = data.get("premise")
    if not isinstance(premise, str) or not premise.strip():
        premise = fallback_premise

    rules: list[WorldRule] = []
    raw_rules = data.get("world_rules")
    if isinstance(raw_rules, list):
        for item in raw_rules:
            if isinstance(item, dict):
                text = item.get("text") or item.get("rule")
                if isinstance(text, str) and text.strip():
                    hard = item.get("hard_constraint", True)
                    rules.append(WorldRule(text=text.strip(), hard_constraint=bool(hard)))
            elif isinstance(item, str) and item.strip():
                rules.append(WorldRule(text=item.strip(), hard_constraint=True))

    if structure_mode is NarrativeStructure.FREEFORM:
        return StoryBible(
            premise=premise,
            structure_mode=NarrativeStructure.FREEFORM,
            acts=[],
            current_act=None,
            world_rules=rules,
        )

    expected = default_acts(structure_mode)
    by_key: dict[str, StoryAct] = {}
    raw_acts = data.get("acts")
    if isinstance(raw_acts, dict):
        for index, (k, value) in enumerate(raw_acts.items()):
            goal = _extract_act_goal(value)
            if not goal:
                continue
            key_lower = str(k).strip().lower()
            matched = next(
                (a for a in expected if a.key == key_lower or a.name.lower() == key_lower),
                None,
            )
            if matched is None and index < len(expected):
                matched = expected[index]
            if matched is not None and matched.key not in by_key:
                name = (
                    value.get("name").strip()
                    if isinstance(value, dict) and isinstance(value.get("name"), str) and value.get("name").strip()
                    else matched.name
                )
                by_key[matched.key] = StoryAct(matched.key, name, goal)
    elif isinstance(raw_acts, list):
        for index, item in enumerate(raw_acts):
            goal = _extract_act_goal(item)
            if not goal:
                continue
            matched = None
            if isinstance(item, dict):
                for id_field in ("key", "name"):
                    raw_id = item.get(id_field)
                    if isinstance(raw_id, str) and raw_id.strip():
                        id_lower = raw_id.strip().lower()
                        matched = next(
                            (a for a in expected if a.key == id_lower or a.name.lower() == id_lower),
                            None,
                        )
                        if matched is not None:
                            break
            if matched is None and index < len(expected):
                matched = expected[index]
            if matched is not None and matched.key not in by_key:
                name = (
                    item.get("name").strip()
                    if isinstance(item, dict) and isinstance(item.get("name"), str) and item.get("name").strip()
                    else matched.name
                )
                by_key[matched.key] = StoryAct(matched.key, name, goal)

    resolved_acts = [by_key.get(act.key, act) for act in expected]
    return StoryBible(
        premise=premise,
        structure_mode=structure_mode,
        acts=resolved_acts,
        current_act=resolved_acts[0].key,
        world_rules=rules,
    )


def build_story_bible_generation_messages(
    story,
    messages,
    structure_mode: NarrativeStructure,
    *,
    story_preferences: str = "",
) -> list[dict[str, str]]:
    if structure_mode is NarrativeStructure.FREEFORM:
        act_instruction = 'Use an empty array [] for "acts".'
    else:
        outline = ", ".join(
            f'{act.key} ("{act.name}")' for act in default_acts(structure_mode)
        )
        act_instruction = (
            f'Include "acts" as an array of objects with string keys "key", "name", and '
            f'"goal" (1 concrete, story-specific sentence naming real people, places, or '
            f"mysteries from THIS story—NEVER write generic template filler like "
            f"'establish the protagonist', 'escalate the conflict', 'face moral dilemmas', "
            f"or 'delve deeper') in this exact order: {outline}."
        )
    system = (
        "You create a compact, concrete Story Bible for an interactive roleplay story. "
        "Reply with ONLY a single JSON object and nothing else. "
        'Keys: "acts" (array) and "world_rules" (2-4 concrete objects with string '
        '"text" and boolean "hard_constraint"). '
        + act_instruction
        + " Keep every entry specific, grounded, and short."
    )
    if story_preferences and story_preferences.strip():
        system += (
            " Story preferences & boundaries (must follow strictly): "
            + story_preferences.strip()
        )
    parts = [f"Title: {story.title}"]
    if story.setup_prompt.strip():
        parts.append("Story setup:\n" + story.setup_prompt.strip())
    if story.story_memory.strip():
        parts.append("Story memory:\n" + story.story_memory.strip())
    recent = [m for m in (messages or ()) if m.content.strip()][-8:]
    if recent:
        parts.append(
            "Recent transcript:\n"
            + "\n".join(f"{m.role}: {m.content}" for m in recent)
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def maybe_advance_story_act(store, story, ollama_client, model: str):
    """Silently check whether the current act goal is met and advance if so.

    Best-effort: never raises, returns the latest Story from ``store``.
    """
    bible = StoryBible.from_json(getattr(story, "story_bible", ""))
    current = bible.current_act_obj()
    next_act = bible.next_act_obj()
    if current is None or next_act is None or not model:
        return story

    recent_messages = store.list_messages(story.id)[-6:]
    if not recent_messages:
        return story

    system = (
        "You track narrative pacing for an interactive roleplay story. "
        'Reply with ONLY a JSON object: {"advance": true} or {"advance": false}. '
        "Return true ONLY when the current act's goal has clearly been accomplished "
        "and the story has naturally moved into the next act. When in doubt, return false."
    )
    transcript = "\n".join(f"{m.role}: {m.content}" for m in recent_messages)
    user_parts = [
        f"Current act: {current.name} — {current.goal}",
        f"Next act: {next_act.name} — {next_act.goal}",
    ]
    if story.story_memory.strip():
        user_parts.append("Story memory:\n" + story.story_memory.strip())
    user_parts.append("Recent messages:\n" + transcript)

    try:
        reply = ollama_client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": "\n\n".join(user_parts)},
            ],
            format="json",
            options=dict(ACT_CHECK_OPTIONS),
        )
    except Exception as exc:
        logger.debug("Silent act-progression check skipped: %s", exc)
        return story

    from app.prompts import parse_json_object

    parsed = parse_json_object(reply)
    if isinstance(parsed, dict) and parsed.get("advance") is True:
        advanced = bible.advance_act()
        logger.info(
            "Story %s seamlessly advanced act: %s -> %s",
            story.id,
            bible.current_act,
            advanced.current_act,
        )
        return store.update_story(story.id, story_bible=advanced.to_json())
    return story
