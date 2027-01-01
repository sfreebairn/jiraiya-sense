"""Prompt text and model-output parsing for Jiraiya Sense."""

from __future__ import annotations

import json
import re

from app.story_bible import (
    NarrativeStructure,
    default_acts,
    render_story_bible_prompt,
)

NARRATOR_RULE = (
    "There is a player insert character in this story who represents the user. "
    "Never think, speak, feel, decide, or act on behalf of the user's character. "
    "Only narrate the world, the environment, and the other characters (NPCs), "
    "then stop to let the user decide their own character's thoughts, words, and actions."
)
PACING_RULE = (
    "Stay strictly in-character as the narrator—NEVER break the fourth wall, "
    "speak to the user out of character, or say you are awaiting input. Even "
    "if the player sends a single word or short dialogue (such as '\"And?\"'), "
    "treat it as spoken or acted inside the scene and have the NPCs react "
    "immediately. Stay in the immediate moment: narrate only the next "
    "immediate reaction, dialogue exchange, or beat; never time-skip ahead "
    "through a whole evening, night, day, or multiple scenes."
)
REPLY_LENGTH_SETTINGS: dict[str, dict[str, object]] = {
    "short": {
        "instruction": (
            "STRICT LENGTH (Short): Write ONLY 1 brief paragraph of 2 to 4 "
            "sentences (~40-75 words). Keep dialogue and NPC reactions crisp, "
            "and end on a complete sentence."
        ),
        "num_predict": 160,
    },
    "normal": {
        "instruction": (
            "STRICT LENGTH (Normal): Write 2 focused paragraphs (~120-220 words), "
            "staying in the current beat and ending on a complete sentence."
        ),
        "num_predict": 420,
    },
    "detailed": {
        "instruction": (
            "STRICT LENGTH (Detailed): Write 4 to 6 rich, immersive paragraphs "
            "(~350-550 words) with vivid sensory detail, atmosphere, body "
            "language, and dialogue while staying in the current scene without "
            "time-skipping, ending on a complete sentence."
        ),
        "num_predict": 1000,
    },
}


def resolve_reply_length_options(
    options: dict | None,
    reply_length: str | None,
) -> dict | None:
    """Attach a default num_predict cap when reply_length is specified."""
    key = (reply_length or "").strip().lower()
    preset = REPLY_LENGTH_SETTINGS.get(key)
    if preset is None:
        return options
    merged = dict(options) if isinstance(options, dict) else {}
    if "num_predict" not in merged:
        merged["num_predict"] = preset["num_predict"]
    return merged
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



_POSITIVE_LABEL = re.compile(
    r"^\s*[*_`~#>-]*(?:positive[ _-]?prompt|positive|prompt)"
    r"[*_`~]*\s*[:=]\s*[*_`~]*(.*?)\s*$",
    re.IGNORECASE,
)
_NEGATIVE_LABEL = re.compile(
    r"^\s*[*_`~#>-]*(?:negative[ _-]?prompt|negative)"
    r"[*_`~]*\s*[:=]\s*[*_`~]*(.*?)\s*$",
    re.IGNORECASE,
)
_REFUSAL_START = re.compile(
    r"^(?:sorry|apologies|i\s+apolog(?:ize|ise)|i\s+am\s+sorry|"
    r"i\s+can(?:no|')t|i\s+cannot|i\s+am\s+unable|i'm\s+unable|i\s+won't|"
    r"i\s+will\s+not|as\s+an\s+ai|unfortunately)\b",
    re.IGNORECASE,
)


def _clean_prompt_text(text: str) -> str:
    text = text.strip().strip("*_~`").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return " ".join(text.split())


_PROMPT_KEYS = ("positive_prompt", "prompt", "positive", "description", "image_prompt")


def _usable_prompt_value(value) -> str | None:
    if isinstance(value, list):
        if not value or not all(isinstance(item, str) for item in value):
            return None
        value = ", ".join(value)
    if not isinstance(value, str):
        return None
    prompt = _clean_prompt_text(value).strip(" ,")
    if not prompt or _REFUSAL_START.match(prompt):
        return None
    return prompt


def _prompt_from_object(parsed: dict) -> dict | None:
    values = {str(key).casefold(): value for key, value in parsed.items()}
    for key in _PROMPT_KEYS:
        if key not in values:
            continue
        prompt = _usable_prompt_value(values[key])
        if prompt is None:
            continue
        if key == "positive_prompt" and isinstance(values[key], str):
            return parsed
        result = dict(parsed)
        result["positive_prompt"] = prompt
        return result
    return None


def _recover_truncated_prompt(text: str) -> str | None:
    key_pattern = "|".join(re.escape(key) for key in _PROMPT_KEYS)
    match = re.search(rf'"(?:{key_pattern})"\s*:\s*"', text, re.IGNORECASE)
    if match is None:
        return None
    raw = text[match.end():]
    escaped = False
    end = None
    for index, character in enumerate(raw):
        if character == '"' and not escaped:
            end = index
            break
        if character == "\\" and not escaped:
            escaped = True
        else:
            escaped = False
    if end is not None:
        raw = raw[:end]
    else:
        raw = raw.rstrip("\\")
    try:
        value = json.loads('"' + raw + '"')
    except (json.JSONDecodeError, TypeError, ValueError):
        return None
    return _usable_prompt_value(value)


def parse_image_prompt_response(text: str) -> dict | None:
    """Parse an image-prompt reply given as JSON or plain text.

    Accepts a JSON object (plain, fenced, or surrounded by commentary),
    labelled plain-text lines such as 'positive_prompt: ...', or a plain
    comma-separated tag list. Returns a dict with 'positive_prompt' (and
    'negative_prompt' when present), or None when the reply is not a usable
    prompt (empty, prose, a refusal, or a non-object JSON value).
    """
    if not isinstance(text, str) or not text.strip():
        return None

    parsed = parse_json_object(text)
    if parsed is not None:
        return _prompt_from_object(parsed)
    stripped = text.strip()
    # A JSON array/string/number, or fenced content that is not an object,
    # is not a plain-text prompt.
    if stripped.startswith("{"):
        recovered = _recover_truncated_prompt(stripped)
        return {"positive_prompt": recovered} if recovered else None
    if stripped[0] == "[" or stripped.startswith(chr(96) * 3):
        return None
    try:
        json.loads(stripped)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    else:
        return None

    positive_lines: list[str] = []
    negative: str | None = None
    labelled = False
    for line in stripped.splitlines():
        line = line.strip()
        if not line or line.startswith(chr(96) * 3):
            continue
        neg_match = _NEGATIVE_LABEL.match(line)
        if neg_match:
            labelled = True
            negative = _clean_prompt_text(neg_match.group(1))
            continue
        pos_match = _POSITIVE_LABEL.match(line)
        if pos_match:
            labelled = True
            positive_lines.append(_clean_prompt_text(pos_match.group(1)))
            continue
        if not labelled and not positive_lines and line.endswith(":") and len(line.split()) <= 8:
            continue
        if labelled and positive_lines and negative is None:
            positive_lines.append(_clean_prompt_text(line))
        elif not labelled:
            positive_lines.append(_clean_prompt_text(line))

    positive = ', '.join(part.strip(' ,') for part in positive_lines if part.strip(' ,'))
    if not positive:
        return None
    if _REFUSAL_START.match(positive):
        return None
    if not labelled:
        if positive.count(",") < 2 and len(positive.split()) < 6:
            return None
        if len(positive.split()) > 120:
            return None
    result: dict = {'positive_prompt': positive}
    if negative:
        result['negative_prompt'] = negative
    return result


def build_story_messages(
    store,
    story,
    content: str,
    *,
    before_message_id: int | None = None,
    reply_length: str | None = None,
) -> list[dict[str, str]]:
    sections: list[str] = []
    if story.setup_prompt.strip():
        sections.append(story.setup_prompt.strip())
    if story.story_memory.strip():
        sections.append("Story memory:\n" + story.story_memory.strip())
    bible_block = render_story_bible_prompt(
        getattr(story, "story_bible", ""),
        include_premise=not bool(story.setup_prompt.strip()),
    )
    if bible_block:
        sections.append(bible_block)
    if getattr(store, "get_player_profile", None):
        profile = store.get_player_profile()
        prefs = (getattr(profile, "story_preferences", "") or "").strip()
        if prefs:
            sections.append(
                "Story preferences & boundaries (follow strictly):\n" + prefs
            )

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
    if reply_length:
        length_key = reply_length.strip().lower()
        length_preset = REPLY_LENGTH_SETTINGS.get(
            length_key, REPLY_LENGTH_SETTINGS["normal"]
        )
        player_names = [
            character.name.strip()
            for character in characters
            if character.name.strip()
            and getattr(store, "get_character_role", None)
            and store.get_character_role(character.id).strip()
        ]
        if player_names:
            who = ", ".join(player_names)
            agency_rule = (
                f"CRITICAL PLAYER AGENCY RULE: {who} is controlled exclusively "
                f"by the player. NEVER write dialogue, actions, movements, "
                f"thoughts, feelings, or reactions for {who} or 'you'. Only "
                "narrate NPCs and the environment, and end your reply right "
                "after an NPC finishes speaking or acting."
            )
        else:
            agency_rule = (
                "CRITICAL PLAYER AGENCY RULE: NEVER write dialogue, actions, "
                "movements, thoughts, feelings, or reactions for 'you'. Only "
                "narrate NPCs and the environment, and end your reply right "
                "after an NPC finishes speaking or acting."
            )
        sections.append(NARRATOR_RULE)
        sections.append(PACING_RULE)
        sections.append(str(length_preset["instruction"]))
        sections.append(agency_rule)
    else:
        sections.append(NARRATOR_RULE)

    ollama_messages: list[dict[str, str]] = [
        {"role": "system", "content": "\n\n".join(sections)}
    ]
    history = store.list_messages(story.id)
    if before_message_id is not None:
        history = [message for message in history if message.id < before_message_id]
    ollama_messages.extend(
        {"role": message.role, "content": message.content}
        for message in history
    )
    ollama_messages.append({"role": "user", "content": content})
    return ollama_messages


def build_scene_image_prompt_messages(
    story,
    characters,
    recent_messages,
    target_message,
    *,
    player_character_ids: set[int] | None = None,
    engine: str = "sdxl",
) -> list[dict[str, str]]:
    """Build a grounded request for one still illustration of a story scene."""
    if (engine or "sdxl").strip().lower() == "flux":
        system = (
            "You write prompts for one still image generated by a Flux.1 image model. "
            'Reply with ONLY a JSON object with string keys "positive_prompt" and '
            '"negative_prompt" (empty string ""), plus an optional JSON array key '
            '"visible_characters" listing ONLY the exact Cast names of characters who '
            "are physically present and visible in the target scene (omit characters "
            "who are only mentioned in rumors, whispers, dialogue, memories, or off-screen). "
            "Write positive_prompt as 2 to 4 vivid, natural-language English sentences "
            "(at most 110 words) starting with the visual style and camera framing, then "
            "describing the exact visible characters (their distinct appearance, clothing, "
            "relative positions, poses, facial expressions, and physical interaction), "
            "concrete props in their hands or surroundings, and the exact environment and "
            "lighting. Focus heavily on what is actively happening in the target scene so "
            "the image captures the live narrative moment rather than a static pose. "
            "When two or more people appear, explicitly state the headcount and a wide "
            "or medium wide shot so every visible person fits clearly in frame. "
            'If a Cast character is marked as the player character ("you"), depict "you" '
            "as that character—do not add a separate protagonist. Only describe what can "
            "be seen visually; never write dialogue, quotes, narration, or internal thoughts."
        )
    else:
        system = (
            "You write prompts for one still image generated by an SDXL image model. "
            'Reply with ONLY a JSON object with string keys "positive_prompt" and '
            '"negative_prompt", plus an optional JSON array key "visible_characters" '
            "listing ONLY the exact Cast names of characters who are physically "
            "present and visible in the target scene (omit characters who are only "
            "mentioned in rumors, whispers, dialogue, memories, or off-screen). "
            "positive_prompt must be a comma-separated list of short, concrete English "
            "visual tags and descriptive phrases, at most 60 words, in this order: "
            "visual style, headcount and camera framing, the visible subjects with concise "
            "key appearance traits (hair, build, clothing—about 5-8 words per person, "
            "never copying long bios), their specific action, pose, expression, and "
            "interaction with each other, concrete props or objects in the scene, "
            "and the exact setting, environment, and lighting. "
            "Dedicate at least half of positive_prompt to what is actively happening "
            "in the target scene—pose, movement, interaction, expressions, props, "
            "setting details, and mood—so the illustration tells the story of the "
            "moment rather than a static portrait. "
            "Include every character who is physically visible in the target scene "
            "and describe them using concise highlights from their appearance "
            "descriptions (especially brief if a character already has a reference "
            "portrait). If a Cast character is marked as the player "
            'character ("you"), depict "you" as that character—do not add a separate '
            "protagonist. Only describe what can be seen. "
            "When two or more people appear, put the exact headcount and a wide "
            "framing immediately after the visual style, such as 'two people, "
            "medium wide shot' or 'three people, wide shot'. Keep everyone clearly "
            "visible side by side or facing each other; never use a close-up, medium "
            "close-up, or portrait of only one person. Briefly describe each person's "
            "distinct appearance and relative position. "
            "When people in the target scene are not in the Cast, use Story Memory, "
            "Story setup, and recent story context for their appearance details. Do "
            "not invent a different look or replace them with Cast members who are "
            "not in the scene. Only describe Cast appearances for Cast members "
            "physically present in the target scene. "
            "Do not write dialogue, quotes, narration, names only, thoughts, or story text. "
            "negative_prompt is a comma-separated list of things to avoid."
        )
    details = ["Visual style: " + (story.style.strip() or "unspecified")]
    setup_prompt = getattr(story, "setup_prompt", "") or ""
    if setup_prompt.strip():
        details.append("Story setup:\n" + setup_prompt.strip())
    if story.story_memory.strip():
        details.append("Story memory:\n" + story.story_memory.strip())
    scene_characters = scene_cast_characters(
        characters,
        target_message,
        recent_messages,
        player_character_ids=player_character_ids,
    )
    character_lines = []
    for character in scene_characters:
        appearance = getattr(character, "appearance", "").strip()
        if not appearance:
            continue
        is_player = bool(
            player_character_ids and getattr(character, "id", None) in player_character_ids
        )
        notes = (getattr(character, "notes", "") or "").strip()
        short_notes = notes[:80].rstrip(" ,;.") if notes else ""
        has_portrait = bool(getattr(character, "reference_image_path", None))
        if is_player:
            label = f'{character.name} (the player character, "you")'
        elif short_notes:
            label = f"{character.name} ({short_notes})"
        else:
            label = character.name
        if has_portrait:
            label += " [has reference portrait—keep appearance brief]"
        character_lines.append(f"- {label}: {appearance}")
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


def build_surprise_prompt(
    concept: str,
    *,
    structure_mode: NarrativeStructure | None = None,
    story_preferences: str = "",
) -> str:
    if concept:
        premise_instruction = (
            f"Build the story around this genre or concept: {concept}"
        )
    else:
        premise_instruction = (
            "Invent an original genre, setting, and premise yourself from scratch. "
            "Choose any genre; do not rely on a user concept."
        )
    bible_instruction = ""
    if structure_mode is not None:
        if structure_mode is NarrativeStructure.FREEFORM:
            act_clause = 'an empty array [] for "acts"'
        else:
            outline = ", ".join(
                f'{act.key} ("{act.name}")' for act in default_acts(structure_mode)
            )
            act_clause = (
                f'"acts" (array of objects with string keys "key", "name", and a concrete, '
                f"story-specific \"goal\" naming real characters, locations, or plot events "
                f"from this story—never generic template filler like 'establish the "
                f"protagonist', 'escalate the conflict', or 'face moral dilemmas'—in this "
                f"exact order: {outline})"
            )
        bible_instruction = (
            ' Also include "story_bible": an object with '
            + act_clause
            + ', and "world_rules" (2-3 concise objects with "text" and boolean "hard_constraint").'
        )
    prompt_parts = [
        "Create a complete, playable story. Reply with ONLY a single JSON object "
        "and nothing else, with these keys: \"title\" (a short, non-empty string), "
        "\"setup_prompt\" (story setup and narrator instructions as a string), "
        "\"story_memory\" (concise starting Story Memory as a string), "
        "\"visual_style\" (one of photorealistic, anime, digital-art, oil-painting, "
        "watercolor), \"characters\" (an array of objects with string fields "
        "\"name\", \"notes\", and \"appearance\"; it may be empty), and "
        "\"opening_message\" (a non-empty narrator opening scene as a string)."
        + bible_instruction
        + " Use valid JSON with double-quoted strings.",
        premise_instruction,
    ]
    if story_preferences and story_preferences.strip():
        prompt_parts.append(
            "Story preferences & boundaries (must follow strictly): "
            + story_preferences.strip()
        )
    prompt_parts.append(
        "The story has a player insert character who represents the user. "
        "The opening_message must set the scene, introduce other characters and "
        "story hooks without thinking, speaking, feeling, deciding, or acting for "
        "the user's character. Leave room for the user's first move.\n\n"
        + NARRATOR_RULE
    )
    prompt = "\n\n".join(prompt_parts)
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
        "Scan the entire conversation transcript for EVERY newly named "
        "character who appeared or was introduced, and add a new object in "
        '"characters" for each newly introduced named character not already '
        "listed under Existing characters (fill in notes and appearance from "
        'the transcript, or "" if not yet described).',
        "Reply with ONLY a single JSON object and nothing else: no "
        "markdown fences, no commentary before or after it.",
        'The JSON object must have exactly two keys: "story_memory" '
        "(a string with the concise updated pinned summary) and "
        '"characters" (an array of objects, one per existing OR newly '
        'introduced named character, each with the string fields "name", '
        '"notes", and "appearance"). Shape: '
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


STYLE_PROMPT_PREFIXES = {
    "photorealistic": "photorealistic photo",
    "anime": "anime style illustration",
    "digital-art": "digital art illustration",
    "oil-painting": "oil painting",
    "watercolor": "watercolor painting",
}
MAX_SCENE_PROMPT_WORDS = 70
_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_PERSON_NOUNS = (
    "people|persons?|men|women|boys?|girls?|children|kids?|characters?|"
    "figures?|individuals?|adults?|couples?|humans?"
)
_GENERAL_PERSON_NOUNS = {
    "people",
    "person",
    "persons",
    "character",
    "characters",
    "figure",
    "figures",
    "individual",
    "individuals",
}
_NUMBERED_PEOPLE = re.compile(
    rf"\b(\d+|{'|'.join(_NUMBER_WORDS)})\s*({_PERSON_NOUNS})\b",
    re.IGNORECASE,
)
_PAIR_OF_PEOPLE = re.compile(
    r"\b(?:a|an|one|the)?\s*(?:man|woman|boy|girl|person|adult|child|"
    r"sailor|character|figure)\s+and\s+(?:a|an|one|the)?\s*"
    r"(?:man|woman|boy|girl|person|adult|child|sailor|character|figure)\b",
    re.IGNORECASE,
)
_WIDE_FRAMING = re.compile(r"\b(?:medium\s+wide|wide|full|long)\s+shot\b", re.IGNORECASE)
_CLOSEUP_FRAMING = re.compile(
    r"\b(?:extreme\s+|medium\s+)?close[\s-]?up(?:\s+shot)?\b|\bheadshot\b|\bportrait(?:\s+shot)?\b",
    re.IGNORECASE,
)
_PLAYER_PROMPT_WORDS = re.compile(r"\b(?:you|your|player|protagonist)\b", re.IGNORECASE)


def _numeric_count(value: str) -> int:
    lowered = value.lower()
    return int(lowered) if lowered.isdigit() else _NUMBER_WORDS[lowered]


def _explicit_person_count(text: str) -> int:
    matches = list(_NUMBERED_PEOPLE.finditer(text))
    if matches:
        counts = [_numeric_count(match.group(1)) for match in matches]
        general_counts = [
            count
            for match, count in zip(matches, counts)
            if match.group(2).lower() in _GENERAL_PERSON_NOUNS
        ]
        return max(general_counts) if general_counts else sum(counts)
    lowered = text.lower()
    if re.search(r"\b(?:couple|pair)\b", lowered):
        return 2
    if re.search(r"\b(?:group|crowd|several|multiple)\b", lowered):
        return 3
    if _PAIR_OF_PEOPLE.search(text):
        return 2
    return 0


def _prompt_headcount(text: str) -> int:
    matches = list(_NUMBERED_PEOPLE.finditer(text))
    if matches:
        counts = [_numeric_count(match.group(1)) for match in matches]
        general_counts = [
            count
            for match, count in zip(matches, counts)
            if match.group(2).lower() in _GENERAL_PERSON_NOUNS
        ]
        return max(general_counts) if general_counts else sum(counts)
    if re.search(r"\b(?:couple|pair)\b", text, re.IGNORECASE):
        return 2
    return 0


_GENERIC_NAME_TOKENS = {
    "the",
    "old",
    "young",
    "little",
    "big",
    "foreign",
    "man",
    "woman",
    "boy",
    "girl",
    "lord",
    "lady",
    "sir",
    "mr",
    "mrs",
    "ms",
    "dr",
    "captain",
    "king",
    "queen",
    "prince",
    "princess",
    "doctor",
    "professor",
    "master",
    "detective",
    "agent",
    "officer",
    "sergeant",
    "brother",
    "sister",
    "father",
    "mother",
    "uncle",
    "aunt",
    "stranger",
    "guard",
    "soldier",
}
_SECOND_PERSON_PRONOUNS = re.compile(r"\b(?:you|your|yours|yourself)\b", re.IGNORECASE)
_FIRST_PERSON_PRONOUNS = re.compile(r"\b(?:i|me|my|mine|myself)\b", re.IGNORECASE)


def _distinctive_name_tokens(characters) -> dict[int, list[str]]:
    token_counts: dict[str, int] = {}
    per_index: dict[int, list[str]] = {}
    for index, character in enumerate(characters):
        name = getattr(character, "name", "") or ""
        if not isinstance(name, str):
            continue
        words = re.findall(r"[A-Za-z][A-Za-z'-]*", name)
        if len(words) < 2:
            continue
        tokens = [
            word
            for word in words
            if len(word) >= 3 and word.casefold() not in _GENERIC_NAME_TOKENS
        ]
        if not tokens:
            continue
        per_index[index] = tokens
        for token in {t.casefold() for t in tokens}:
            token_counts[token] = token_counts.get(token, 0) + 1
    return {
        index: [token for token in tokens if token_counts.get(token.casefold(), 0) == 1]
        for index, tokens in per_index.items()
    }


_RELATIONSHIP_ALIAS_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"dad", "father", "papa", "daddy"}),
    frozenset({"mom", "mother", "mama", "mommy"}),
    frozenset({"brother", "bro"}),
    frozenset({"sister", "sis"}),
    frozenset({"husband"}),
    frozenset({"wife"}),
    frozenset({"son"}),
    frozenset({"daughter"}),
    frozenset({"uncle"}),
    frozenset({"aunt"}),
    frozenset({"grandfather", "grandpa"}),
    frozenset({"grandmother", "grandma"}),
    frozenset({"boss", "manager"}),
    frozenset({"teacher", "sensei", "professor", "mentor"}),
    frozenset({"doctor"}),
    frozenset({"nurse"}),
    frozenset({"captain", "commander"}),
    frozenset({"landlord"}),
    frozenset({"bartender"}),
    frozenset({"neighbor", "neighbour"}),
    frozenset({"king"}),
    frozenset({"queen"}),
    frozenset({"prince"}),
    frozenset({"princess"}),
    frozenset({"boyfriend"}),
    frozenset({"girlfriend"}),
)


def _relationship_mentioned_characters(cast: list, text: str, already_matched: list) -> list:
    if not text or not cast:
        return []
    text_words = {word.casefold() for word in re.findall(r"[A-Za-z]+", text)}
    active_groups = [group for group in _RELATIONSHIP_ALIAS_GROUPS if text_words & group]
    if not active_groups:
        return []
    matched_names = {
        (getattr(c, "name", "") or "").strip().casefold()
        for c in already_matched
        if (getattr(c, "name", "") or "").strip()
    }
    additions: list = []
    for group in active_groups:
        candidates = []
        for character in cast:
            if character in already_matched or character in additions:
                continue
            notes = getattr(character, "notes", "") or ""
            if not isinstance(notes, str) or not notes.strip():
                continue
            note_words = {word.casefold() for word in re.findall(r"[A-Za-z]+", notes)}
            if note_words & group:
                candidates.append(character)
        if len(candidates) == 1:
            additions.append(candidates[0])
        elif len(candidates) > 1 and matched_names:
            linked = [
                c
                for c in candidates
                if any(
                    re.search(rf"(?<!\w){re.escape(name)}(?!\w)", getattr(c, "notes", "") or "", re.IGNORECASE)
                    for name in matched_names
                )
            ]
            if len(linked) == 1:
                additions.append(linked[0])
    return additions


def _mentioned_characters(characters, text: str) -> list:
    cast = list(characters or ())
    distinctive = _distinctive_name_tokens(cast)
    mentioned = []
    for index, character in enumerate(cast):
        name = getattr(character, "name", "") or ""
        if not isinstance(name, str) or not name.strip():
            continue
        if re.search(rf"(?<!\w){re.escape(name.strip())}(?!\w)", text, re.IGNORECASE):
            mentioned.append(character)
            continue
        for token in distinctive.get(index, ()):
            if re.search(rf"(?<!\w){re.escape(token)}(?!\w)", text, re.IGNORECASE):
                mentioned.append(character)
                break
    for related in _relationship_mentioned_characters(cast, text, mentioned):
        if related not in mentioned:
            mentioned.append(related)
    return mentioned


def _scene_includes_player(target_message) -> bool:
    text = getattr(target_message, "content", "") or ""
    role = (getattr(target_message, "role", "") or "").lower()
    if role == "user":
        return _FIRST_PERSON_PRONOUNS.search(text) is not None
    return _SECOND_PERSON_PRONOUNS.search(text) is not None


def scene_cast_characters(
    characters,
    target_message,
    recent_messages=(),
    *,
    player_character_ids: set[int] | None = None,
) -> list:
    """Select cast members relevant to the target message and recent context."""
    cast = list(characters or ())
    target_text = getattr(target_message, "content", "") or ""
    selected: list = []
    mentioned = _mentioned_characters(cast, target_text)
    if mentioned:
        selected = list(mentioned)
    elif len(cast) == 1:
        selected = list(cast)
    else:
        earlier_messages = list(recent_messages or ())
        if earlier_messages:
            last_message = earlier_messages[-1]
            same_target = last_message is target_message
            target_id = getattr(target_message, "id", None)
            last_id = getattr(last_message, "id", None)
            if target_id is not None and last_id == target_id:
                same_target = True
            if (
                target_id is None
                and getattr(last_message, "content", None) == target_text
                and getattr(last_message, "role", None) == getattr(target_message, "role", None)
            ):
                same_target = True
            if same_target:
                earlier_messages.pop()

        for earlier in reversed(earlier_messages):
            names = _mentioned_characters(
                cast, getattr(earlier, "content", "") or ""
            )
            if names:
                selected = list(names)
                break

    if player_character_ids and _scene_includes_player(target_message):
        for character in cast:
            if getattr(character, "id", None) in player_character_ids and character not in selected:
                selected.append(character)
    return selected


def resolve_visible_scene_characters(
    scene_characters,
    generated: dict | None,
    positive_prompt: str,
    *,
    from_model: bool,
    player_character_ids: set[int] | None = None,
    all_characters=None,
) -> list:
    """Narrow candidate scene characters to those physically visible in the scene.

    Uses Ollama's optional ``visible_characters`` list when provided, falling
    back to matching names explicitly written in ``positive_prompt`` so
    off-screen characters mentioned only in rumors or dialogue are excluded.
    When Ollama described subjects visually without naming any Cast member,
    keeps ``scene_characters`` unchanged.
    """
    candidates = list(scene_characters or ())
    pool = list(all_characters) if all_characters is not None else candidates
    if not pool or not from_model:
        return candidates

    raw_visible = (
        generated.get("visible_characters") if isinstance(generated, dict) else None
    )
    if isinstance(raw_visible, list) and all(isinstance(item, str) for item in raw_visible):
        visible_entries = [item.strip() for item in raw_visible if item.strip()]
        if not visible_entries:
            return []
        joined_visible = ", ".join(visible_entries)
        matched = _mentioned_characters(pool, joined_visible)
        if player_character_ids and _PLAYER_PROMPT_WORDS.search(joined_visible):
            for character in pool:
                if (
                    getattr(character, "id", None) in player_character_ids
                    and character not in matched
                ):
                    matched.append(character)
        if matched:
            return matched

    if len(candidates) >= 2 and positive_prompt:
        prompt_matched = _mentioned_characters(candidates, positive_prompt)
        if prompt_matched:
            if player_character_ids and _PLAYER_PROMPT_WORDS.search(positive_prompt):
                for character in candidates:
                    if (
                        getattr(character, "id", None) in player_character_ids
                        and character not in prompt_matched
                    ):
                        prompt_matched.append(character)
            return prompt_matched

    return candidates


def _strip_closeup_framing(prompt: str) -> str:
    cleaned = _CLOSEUP_FRAMING.sub("", prompt)
    cleaned = re.sub(r"\s*,\s*(?:,\s*)+", ", ", cleaned)
    cleaned = re.sub(r"\s+-\s*,", ",", cleaned)
    cleaned = re.sub(r",\s*-\s*", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,-")
    return cleaned


def _person_count_label(count: int) -> str:
    for word, value in _NUMBER_WORDS.items():
        if value == count:
            return word
    return str(count)


def scene_person_count(
    scene: str,
    prompt: str = "",
    characters=(),
    *,
    player_character_ids: set[int] | None = None,
) -> int:
    """Estimate the number of people explicitly present in a target scene."""
    scene_text = scene or ""
    combined_text = f"{scene_text} {prompt or ''}"
    count = _explicit_person_count(combined_text)

    named = _mentioned_characters(characters or (), scene_text)
    named_characters = len(named)
    count = max(count, named_characters)
    player_already_named = bool(
        player_character_ids
        and any(getattr(character, "id", None) in player_character_ids for character in named)
    )
    if (
        named_characters
        and not player_already_named
        and re.search(r"\b(?:you|your)\b", scene_text, re.IGNORECASE)
    ):
        count = max(count, named_characters + 1)
    return count


def _insert_after_style(prompt: str, style: str, prefix: str, addition: str) -> str:
    lowered = prompt.lower()
    if prefix and lowered.startswith(prefix.lower()):
        position = len(prefix)
    else:
        style_text = (style or "").lower()
        position = 0
        for match in re.finditer(r"[^,]+", prompt):
            clause = match.group().strip().lower()
            if style_text and (style_text in clause or prefix.lower() in clause):
                position = match.end()
                break
    before = prompt[:position].rstrip(" ,")
    after = prompt[position:].lstrip(" ,")
    if before and after:
        return f"{before}, {addition}, {after}"
    if before:
        return f"{before}, {addition}"
    if after:
        return f"{addition}, {after}"
    return addition


def _add_framing_after_headcount(prompt: str, shot: str) -> str:
    matches = list(_NUMBERED_PEOPLE.finditer(prompt))
    if matches:
        general_matches = [
            match
            for match in matches
            if match.group(2).lower() in _GENERAL_PERSON_NOUNS
        ]
        if general_matches:
            match_end = max(
                general_matches,
                key=lambda match: _numeric_count(match.group(1)),
            ).end()
        else:
            match_end = matches[0].end()
            for match in matches[1:]:
                separator = prompt[match_end:match.start()]
                if not re.fullmatch(r"[\s,&/+\-]*(?:and[\s,&/+\-]*)?", separator, re.IGNORECASE):
                    break
                match_end = match.end()
    else:
        match = re.search(r"\b(?:couple|pair)\b", prompt, re.IGNORECASE)
        if match is None:
            return prompt
        match_end = match.end()
    if match_end <= 0:
        return prompt
    before = prompt[:match_end].rstrip(" ,")
    after = prompt[match_end:].lstrip(" ,")
    if after:
        return f"{before}, {shot}, {after}"
    return f"{before}, {shot}"


def multi_person_negative_prompt(negative_prompt: str) -> str:
    """Add terms that discourage solo portraits while preserving existing tags."""
    terms = [term.strip() for term in (negative_prompt or "").split(",") if term.strip()]
    existing = {term.casefold() for term in terms}
    for term in ("solo", "single person", "close-up", "headshot", "portrait"):
        if term.casefold() not in existing:
            terms.append(term)
            existing.add(term.casefold())
    return ", ".join(terms)


def style_prompt_prefix(style: str) -> str:
    style = (style or "").strip()
    if not style:
        return ""
    return STYLE_PROMPT_PREFIXES.get(style.lower(), style)


def limit_prompt_words(text: str, limit: int = MAX_SCENE_PROMPT_WORDS) -> str:
    """Keep a prompt inside SDXL CLIP's ~77-token window."""
    words = text.split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]).rstrip(" ,;:.")


def strip_dialogue(text: str) -> str:
    """Remove quoted speech so story dialogue does not fill the prompt."""
    text = re.sub(r'"[^"]*"', " ", text)
    text = re.sub(r"\u201c[^\u201d]*\u201d", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _mentions_style(prompt: str, style: str, prefix: str) -> bool:
    lowered = prompt.lower()
    return bool(style) and (style.lower() in lowered or prefix.lower() in lowered)


def _fallback_prompt(prefix: str, selected_characters, scene: str, characters) -> str:
    scene_words = scene.split()
    people = scene_person_count(scene, "", characters)
    framing_reserve = 5 if people >= 2 else 0
    prefix_words = len(prefix.split())
    appearance_capacity = max(
        0,
        MAX_SCENE_PROMPT_WORDS
        - prefix_words
        - framing_reserve
        - min(len(scene_words), 24),
    )
    appearances = []
    for character in selected_characters:
        name = (getattr(character, "name", "") or "").strip()
        description = getattr(character, "appearance", "") or ""
        description_words = description.split()[:15]
        if description_words:
            description_words[-1] = description_words[-1].rstrip(",;:.!?")
        appearances.append((name, description_words))

    def appearance_word_count() -> int:
        return sum(
            len(name.split()) + len(description_words)
            for name, description_words in appearances
        )

    while appearance_word_count() > appearance_capacity:
        candidates = [
            item for item in appearances if item[1]
        ]
        if candidates:
            longest = max(candidates, key=lambda item: len(item[1]))
            longest[1].pop()
        elif appearances:
            appearances.pop()
        else:
            break

    appearance_parts = []
    for name, description_words in appearances:
        description = " ".join(description_words)
        if name and description:
            appearance_parts.append(f"{name}: {description}")
        elif name:
            appearance_parts.append(name)
        elif description:
            appearance_parts.append(description)

    appearance_word_total = sum(len(part.split()) for part in appearance_parts)
    scene_budget = max(
        0,
        MAX_SCENE_PROMPT_WORDS
        - prefix_words
        - framing_reserve
        - appearance_word_total,
    )
    scene_excerpt = " ".join(scene_words[:scene_budget])
    return ", ".join(part for part in (prefix, ", ".join(appearance_parts), scene_excerpt) if part)


MAX_FLUX_SCENE_PROMPT_WORDS = 120


def finalize_scene_prompt(
    positive_prompt: str,
    story,
    characters,
    target_message,
    *,
    from_model: bool,
    recent_messages=(),
    player_character_ids: set[int] | None = None,
    engine: str = "sdxl",
) -> str:
    """Put style, character appearance, and the scene first, within ~70 words.

    SDXL's CLIP text encoder only reads the first ~77 tokens, so anything
    after long prose is ignored and the checkpoint falls back to its default
    subject. Model prompts are kept as written unless they are too long or
    omit the visual style; fallback prompts (raw story text) are rebuilt as
    style, appearances, then the scene without dialogue.
    """
    style = (getattr(story, "style", "") or "").strip()
    prefix = style_prompt_prefix(style)
    prompt = " ".join((positive_prompt or "").split())

    if not from_model:
        scene = strip_dialogue(getattr(target_message, "content", "") or "")
        selected_characters = scene_cast_characters(
            characters,
            target_message,
            recent_messages,
            player_character_ids=player_character_ids,
        )
        prompt = _fallback_prompt(prefix, selected_characters, scene, characters)
    elif prefix and not _mentions_style(prompt, style, prefix):
        prompt = f"{prefix}, {prompt}" if prompt else prefix

    people = scene_person_count(
        getattr(target_message, "content", "") or "",
        prompt,
        characters,
        player_character_ids=player_character_ids,
    )
    if people >= 2 and not _WIDE_FRAMING.search(prompt):
        prompt = _strip_closeup_framing(prompt)
        shot = "wide shot" if people >= 4 else "medium wide shot"
        prompt_headcount = _prompt_headcount(prompt)
        if prompt_headcount >= 2:
            prompt = _add_framing_after_headcount(prompt, shot)
        else:
            prompt = _insert_after_style(
                prompt,
                style,
                prefix,
                f"{_person_count_label(people)} people, {shot}",
            )
    word_limit = (
        MAX_FLUX_SCENE_PROMPT_WORDS
        if (engine or "sdxl").strip().lower() == "flux"
        else MAX_SCENE_PROMPT_WORDS
    )
    return limit_prompt_words(prompt, limit=word_limit)
