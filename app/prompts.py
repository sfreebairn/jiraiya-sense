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
        "You write prompts for one still image generated by an SDXL image model. "
        'Reply with ONLY a JSON object with string keys "positive_prompt" and '
        '"negative_prompt". '
        "positive_prompt must be a comma-separated list of short, concrete English "
        "visual tags and descriptive phrases, at most 60 words, in this order: "
        "visual style, the visible subjects and their physical appearance (face, "
        "hair, build, clothing), their pose or action, the exact setting or "
        "environment, lighting, and camera angle or framing. "
        "Depict the moment in the target scene. Include every character who is "
        "visible in the target scene and describe them with their appearance "
        "descriptions. Only describe what can be seen. "
        "When two or more people appear, put the exact headcount and a wide "
        "framing immediately after the visual style, such as 'two people, "
        "medium wide shot' or 'three people, wide shot'. Keep everyone clearly "
        "visible; never use a close-up or portrait of only one person. Briefly "
        "describe each person's distinct appearance and relative position. "
        "When people in the target scene are not in the Cast, use Story Memory, "
        "Story setup, and recent story context for their appearance details. Do "
        "not invent a different look or replace them with Cast members who are "
        "not in the scene. Only describe Cast appearances for Cast members "
        "present in the target scene. "
        "Do not write dialogue, quotes, narration, names only, thoughts, or story text. "
        "negative_prompt is a comma-separated list of things to avoid."
    )
    details = ["Visual style: " + (story.style.strip() or "unspecified")]
    setup_prompt = getattr(story, "setup_prompt", "") or ""
    if setup_prompt.strip():
        details.append("Story setup:\n" + setup_prompt.strip())
    if story.story_memory.strip():
        details.append("Story memory:\n" + story.story_memory.strip())
    scene_characters = scene_cast_characters(characters, target_message, recent_messages)
    character_lines = [
        f"- {character.name}: {character.appearance.strip()}"
        for character in scene_characters
        if getattr(character, "appearance", "").strip()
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


def _mentioned_characters(characters, text: str) -> list:
    mentioned = []
    for character in characters:
        name = getattr(character, "name", "") or ""
        if isinstance(name, str) and name.strip() and re.search(
            rf"(?<!\w){re.escape(name.strip())}(?!\w)", text, re.IGNORECASE
        ):
            mentioned.append(character)
    return mentioned


def scene_cast_characters(characters, target_message, recent_messages=()) -> list:
    """Select cast members relevant to the target message and recent context."""
    cast = list(characters or ())
    target_text = getattr(target_message, "content", "") or ""
    mentioned = _mentioned_characters(cast, target_text)
    if mentioned:
        return mentioned
    if len(cast) == 1:
        return cast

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
            return names
    return []


def _person_count_label(count: int) -> str:
    for word, value in _NUMBER_WORDS.items():
        if value == count:
            return word
    return str(count)


def scene_person_count(scene: str, prompt: str = "", characters=()) -> int:
    """Estimate the number of people explicitly present in a target scene."""
    scene_text = scene or ""
    combined_text = f"{scene_text} {prompt or ''}"
    count = _explicit_person_count(combined_text)

    named_characters = len(_mentioned_characters(characters or (), scene_text))
    count = max(count, named_characters)
    if named_characters and re.search(r"\b(?:you|your)\b", scene_text, re.IGNORECASE):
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


def finalize_scene_prompt(
    positive_prompt: str,
    story,
    characters,
    target_message,
    *,
    from_model: bool,
    recent_messages=(),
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
            characters, target_message, recent_messages
        )
        prompt = _fallback_prompt(prefix, selected_characters, scene, characters)
    elif prefix and not _mentions_style(prompt, style, prefix):
        prompt = f"{prefix}, {prompt}" if prompt else prefix

    people = scene_person_count(
        getattr(target_message, "content", "") or "",
        prompt,
        characters,
    )
    if people >= 2 and not _WIDE_FRAMING.search(prompt):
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
    return limit_prompt_words(prompt)
