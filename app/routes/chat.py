"""Health, model listing, direct chat, story messages, streaming, and rollback."""

from __future__ import annotations

import json
from dataclasses import asdict

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from app import __version__
from app.images.vram import release_comfyui_memory_before_chat
from app.llm.ollama import OllamaConnectionError, OllamaError
from app.prompts import build_story_messages, resolve_reply_length_options
from app.routes.common import message_json, resolve_model, story_json
from app.schemas import (
    ChatRequest,
    RollbackRequest,
    StoryMessageRequest,
    UpdateMessageRequest,
)
from app.storage import MessageNotFoundError, StoryNotFoundError
from app.story_bible import ACT_CHECK_INTERVAL, maybe_advance_story_act

APP_NAME = "Jiraiya Sense"

router = APIRouter()


@router.get("/api/health")
def health(http_request: Request) -> dict[str, str]:
    return {"status": "ok", "app": APP_NAME, "version": __version__}


@router.get("/api/models")
def models(http_request: Request) -> dict:
    try:
        model_names = http_request.app.state.ollama_client.list_models()
        return {
            "models": model_names,
            "default_model": http_request.app.state.settings.ollama_model,
        }
    except OllamaConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/api/chat")
def chat(http_request: Request, request: ChatRequest) -> dict:
    used_model = resolve_model(
        request.model,
        http_request.app.state.settings.ollama_model,
    )

    if not used_model:
        raise HTTPException(
            status_code=400,
            detail="No model specified. Set 'model' in the request or OLLAMA_MODEL.",
        )

    messages = [
        {"role": message.role, "content": message.content}
        for message in request.messages
    ]
    release_comfyui_memory_before_chat(http_request.app.state)

    try:
        reply = http_request.app.state.ollama_client.chat(
            model=used_model,
            messages=messages,
            options=request.options,
        )
        return {"model": used_model, "reply": reply}
    except OllamaConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/api/stories/{story_id}/messages", status_code=201)
def send_story_message(http_request: Request, story_id: int, request: StoryMessageRequest) -> dict:
    store = http_request.app.state.story_store
    try:
        story = store.get_story(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not request.content.strip():
        raise HTTPException(status_code=400, detail="content must not be blank")

    used_model = resolve_model(
        request.model,
        story.model,
        http_request.app.state.settings.ollama_model,
    )
    if not used_model:
        raise HTTPException(
            status_code=400,
            detail="No model specified. Set a model for the story or OLLAMA_MODEL.",
        )

    ollama_messages = build_story_messages(
        store,
        story,
        request.content,
        reply_length=request.reply_length,
    )
    chat_options = resolve_reply_length_options(request.options, request.reply_length)
    release_comfyui_memory_before_chat(http_request.app.state)

    try:
        reply = http_request.app.state.ollama_client.chat(
            model=used_model,
            messages=ollama_messages,
            options=chat_options,
        )
    except OllamaConnectionError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    if not reply.strip():
        raise HTTPException(status_code=502, detail="Ollama returned a blank reply")

    user_message = store.append_message(story_id, "user", request.content)
    assistant_message = store.append_message(story_id, "assistant", reply)
    updated_story = store.get_story(story_id)
    assistant_count = sum(
        1 for message in store.list_messages(story_id) if message.role == "assistant"
    )
    if assistant_count > 0 and assistant_count % ACT_CHECK_INTERVAL == 0:
        updated_story = maybe_advance_story_act(
            store,
            updated_story,
            http_request.app.state.ollama_client,
            used_model,
        )
    return {
        "story": story_json(updated_story),
        "model": used_model,
        "user_message": message_json(user_message),
        "assistant_message": message_json(assistant_message),
    }


@router.post("/api/stories/{story_id}/messages/stream")
def stream_story_message(http_request: Request, story_id: int, request: StoryMessageRequest):
    store = http_request.app.state.story_store
    try:
        story = store.get_story(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not request.content.strip():
        raise HTTPException(status_code=400, detail="content must not be blank")

    used_model = resolve_model(
        request.model,
        story.model,
        http_request.app.state.settings.ollama_model,
    )
    if not used_model:
        raise HTTPException(
            status_code=400,
            detail="No model specified. Set a model for the story or OLLAMA_MODEL.",
        )

    ollama_messages = build_story_messages(
        store,
        story,
        request.content,
        reply_length=request.reply_length,
    )
    chat_options = resolve_reply_length_options(request.options, request.reply_length)
    release_comfyui_memory_before_chat(http_request.app.state)

    def sse_event(name: str, data: dict) -> str:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    def generate():
        chunks: list[str] = []
        try:
            for chunk in http_request.app.state.ollama_client.chat_stream(
                model=used_model,
                messages=ollama_messages,
                options=chat_options,
            ):
                if chunk:
                    chunks.append(chunk)
                    yield sse_event("delta", {"content": chunk})
        except OllamaError as exc:
            yield sse_event("error", {"detail": str(exc)})
            return

        reply = "".join(chunks)
        if not reply.strip():
            yield sse_event(
                "error",
                {"detail": "Ollama returned an empty reply."},
            )
            return

        user_message = store.append_message(story_id, "user", request.content)
        assistant_message = store.append_message(story_id, "assistant", reply)
        updated_story = store.get_story(story_id)
        assistant_count = sum(
            1 for message in store.list_messages(story_id) if message.role == "assistant"
        )
        if assistant_count > 0 and assistant_count % ACT_CHECK_INTERVAL == 0:
            updated_story = maybe_advance_story_act(
                store,
                updated_story,
                http_request.app.state.ollama_client,
                used_model,
            )
        yield sse_event(
            "done",
            {
                "story": story_json(updated_story),
                "model": used_model,
                "user_message": message_json(user_message),
                "assistant_message": message_json(assistant_message),
            },
        )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.patch("/api/stories/{story_id}/messages/{message_id}")
def update_story_message(
    http_request: Request,
    story_id: int,
    message_id: int,
    request: UpdateMessageRequest,
) -> dict:
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="content must not be blank")
    store = http_request.app.state.story_store
    try:
        updated_message = store.update_message(story_id, message_id, request.content)
        updated_story = store.get_story(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MessageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "story": story_json(updated_story),
        "message": message_json(updated_message),
    }


@router.post("/api/stories/{story_id}/messages/{message_id}/edit/stream")
def edit_and_resubmit_story_message(
    http_request: Request,
    story_id: int,
    message_id: int,
    request: StoryMessageRequest,
):
    store = http_request.app.state.story_store
    try:
        story = store.get_story(story_id)
        messages = store.list_messages(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    target = next((message for message in messages if message.id == message_id), None)
    if target is None:
        raise HTTPException(
            status_code=404,
            detail=f"Message {message_id} not found in story {story_id}",
        )
    if target.role != "user":
        raise HTTPException(
            status_code=400,
            detail="Only user messages can be rolled back and resubmitted.",
        )
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="content must not be blank")

    used_model = resolve_model(
        request.model,
        story.model,
        http_request.app.state.settings.ollama_model,
    )
    if not used_model:
        raise HTTPException(
            status_code=400,
            detail="No model specified. Set a model for the story or OLLAMA_MODEL.",
        )

    ollama_messages = build_story_messages(
        store,
        story,
        request.content,
        before_message_id=message_id,
        reply_length=request.reply_length,
    )
    chat_options = resolve_reply_length_options(request.options, request.reply_length)
    release_comfyui_memory_before_chat(http_request.app.state)

    def sse_event(name: str, data: dict) -> str:
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    def generate():
        chunks: list[str] = []
        try:
            for chunk in http_request.app.state.ollama_client.chat_stream(
                model=used_model,
                messages=ollama_messages,
                options=chat_options,
            ):
                if chunk:
                    chunks.append(chunk)
                    yield sse_event("delta", {"content": chunk})
        except OllamaError as exc:
            yield sse_event("error", {"detail": str(exc)})
            return

        reply = "".join(chunks)
        if not reply.strip():
            yield sse_event(
                "error",
                {"detail": "Ollama returned an empty reply."},
            )
            return

        try:
            user_message, assistant_message = store.edit_message_and_append_reply(
                story_id,
                message_id,
                request.content,
                reply,
            )
            updated_story = store.get_story(story_id)
            updated_messages = store.list_messages(story_id)
        except (StoryNotFoundError, MessageNotFoundError) as exc:
            yield sse_event("error", {"detail": str(exc)})
            return

        yield sse_event(
            "done",
            {
                "story": story_json(updated_story),
                "model": used_model,
                "user_message": message_json(user_message),
                "assistant_message": message_json(assistant_message),
                "messages": [message_json(m) for m in updated_messages],
            },
        )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/api/stories/{story_id}/rollback")
def rollback_story(http_request: Request, story_id: int, request: RollbackRequest) -> dict:
    store = http_request.app.state.story_store
    try:
        store.rollback_to_message(story_id, request.message_id)
        story = store.get_story(story_id)
        messages = store.list_messages(story_id)
    except StoryNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except MessageNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "story": story_json(story),
        "messages": [message_json(message) for message in messages],
    }
