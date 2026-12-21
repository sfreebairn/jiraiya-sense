"""Prompt text and model-output parsing for Jiraiya Sense."""

from __future__ import annotations

import json
import re

NARRATOR_RULE = (
    "There is a player insert character in this story who represents the user. "
    "Never think, speak, feel, decide, or act on behalf of the user's character. "
    "Only narrate the world, the environment, and the other characters (NPCs), "
    "then stop to let the user decide their own character's thoughts, words, and actions."
)
VISUAL_STYLES = {"photorealistic", "anime", "digital-art", "oil-painting", "watercolor"}


def parse_json_object(text: str) -> dict | None:
    if not isinstance(text, str) or not text.strip():
        return None

    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
    except (json.JSONDecodeError, TypeError, ValueError):
        parsed = None
    else:
        return parsed if isinstance(parsed, dict) else None

    fenced = []
    for match in re.finditer(
        r"```(?:json)?\s*(.*?)```",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    ):
        fenced.append(match.group(1).strip())

    for candidate in fenced:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed
        return None

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end >= start:
        candidate = text[start:end + 1]
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError, ValueError):
            parsed = None
        if isinstance(parsed, dict):
            return parsed
    return None


def build_story_messages(store, story, content: str) -> list[dict[str, str]]:
    sections: list[str] = []
    if story.setup_prompt.strip():
        sections.append(story.setup_prompt.strip())
    if story.story_memory.strip():
        sections.append("Story memory:\n" + story.story_memory.strip())

    characters = store.list_characters(story.id)
    if characters:
        character_lines = []
        for character in characters:
            line = "- " + character.name
            if character.appearance.strip():
                line += ": " + character.appearance.strip()
            if character.notes.strip():
                line += " (" + character.notes.strip() + ")"
            character_lines.append(line)
        sections.append("Characters:\n" + "\n".join(character_lines))
    if story.style.strip():
        sections.append("Visual style: " + story.style.strip())
    sections.append(NARRATOR_RULE)

    ollama_messages: list[dict[str, str]] = [
        {"role": "system", "content": "\n\n".join(sections)}
    ]
    ollama_messages.extend(
        {"role": message.role, "content": message.content}
        for message in store.list_messages(story.id)
    )
    ollama_messages.append({"role": "user", "content": content})
    return ollama_messages


def build_scene_image_prompt_messages(
    story,
    characters,
    recent_messages,
    target_message,
) -> list[dict[str, str]]:
    """Build a grounded request for one still illustration of a story scene."""
    system = (
        'Create prompts for one still image. Reply with ONLY a JSON object with '
        'string keys "positive_prompt" and "negative_prompt". Describe the subject, '
        'setting, lighting, composition, and visual style in English. Do not include '
        "dialogue or story text in the image."
    )
    details = ["Visual style: " + (story.style.strip() or "unspecified")]
    if story.story_memory.strip():
        details.append("Story memory:\n" + story.story_memory.strip())
    character_lines = [
        f"- {character.name}: {character.appearance.strip()}"
        for character in characters
        if character.appearance.strip()
    ]
    if character_lines:
        details.append("Character appearances:\n" + "\n".join(character_lines))
    context_lines = [
        f"{message.role}: {message.content}"
        for message in recent_messages
        if message.content.strip()
    ]
    if context_lines:
        details.append("Recent story context:\n" + "\n".join(context_lines))
    details.append("Target scene:\n" + target_message.content.strip())
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(details)},
    ]


def build_surprise_prompt(concept: str) -> str:
    if concept:
        premise_instruction = (
            f"Build the story around this genre or concept: {concept}"
        )
    else:
        premise_instruction = (
            "Invent an original genre, setting, and premise yourself from scratch. "
            "Choose any genre; do not rely on a user concept."
        )
    prompt = "\n\n".join(
        (
            "Create a complete, playable story. Reply with ONLY a single JSON object "
            "and nothing else, with these keys: \"title\" (a short, non-empty string), "
            "\"setup_prompt\" (story setup and narrator instructions as a string), "
            "\"story_memory\" (concise starting Story Memory as a string), "
            "\"visual_style\" (one of photorealistic, anime, digital-art, oil-painting, "
            "watercolor), \"characters\" (an array of objects with string fields "
            "\"name\", \"notes\", and \"appearance\"; it may be empty), and "
            "\"opening_message\" (a non-empty narrator opening scene as a string). "
            "Use valid JSON with double-quoted strings.",
            premise_instruction,
            "The story has a player insert character who represents the user. "
            "The opening_message must set the scene, introduce other characters and "
            "story hooks without thinking, speaking, feeling, deciding, or acting for "
            "the user's character. Leave room for the user's first move.\n\n"
            + NARRATOR_RULE,
        )
    )
    return prompt


def build_auto_memory_messages(
    story,
    existing_characters,
    messages,
) -> list[dict[str, str]]:
    system_sections = [
        "You extract concise, pinned Story Memory and character profiles "
        "from a roleplay conversation.",
        "Keep existing character names exactly as they are. Keep facts "
        "already pinned unless the conversation clearly updates them.",
        "Reply with ONLY a single JSON object and nothing else: no "
        "markdown fences, no commentary before or after it.",
        'The JSON object must have exactly two keys: "story_memory" '
        "(a string with the concise updated pinned summary) and "
        '"characters" (an array of objects, one per character, each with '
        'the string fields "name", "notes", and "appearance"). Shape: '
        '{"story_memory":"...","characters":[{"name":"...","notes":"...","appearance":"..."}]}',
        'If there are no characters, use an empty array for "characters". '
        "Every value must be valid JSON with double-quoted strings.",
    ]
    if story.setup_prompt.strip():
        system_sections.append("Story setup:\n" + story.setup_prompt.strip())
    if story.story_memory.strip():
        system_sections.append(
            "Existing story memory:\n" + story.story_memory.strip()
        )
    if existing_characters:
        character_lines = []
        for character in existing_characters:
            details = []
            if character.appearance.strip():
                details.append("appearance: " + character.appearance.strip())
            if character.notes.strip():
                details.append("notes: " + character.notes.strip())
            character_lines.append(
                "- " + character.name
                + (": " + "; ".join(details) if details else "")
            )
        system_sections.append("Existing characters:\n" + "\n".join(character_lines))

    transcript = "\n".join(
        f"{message.role}: {message.content}" for message in messages
    )
    ollama_messages = [
        {"role": "system", "content": "\n\n".join(system_sections)},
        {
            "role": "user",
            "content": "Conversation transcript:\n"
            + transcript
            + "\n\nReturn ONLY the JSON object described above.",
        },
    ]
    return ollama_messages
