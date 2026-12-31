"""OpenAI-compatible proxy: personal data is replaced on the way out and put back on the way in."""

import json
import os
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from pii.mask import Masker, StreamRestorer

UPSTREAM = os.getenv("UPSTREAM_URL", "http://localhost:11434/v1").rstrip("/")
UPSTREAM_KEY = os.getenv("UPSTREAM_KEY", "")
METHOD = os.getenv("NAMES", "both")
NOTE = "Labels like [PERSON_1] or [PHONE_2] stand for hidden personal data. Copy them exactly as they are."
# everything else is dropped: a field we do not know may carry personal data
ALLOWED = {
    "model", "messages", "tools", "tool_choice", "parallel_tool_calls", "response_format", "temperature", "top_p", "seed",
    "max_tokens", "max_completion_tokens", "stop", "stream", "stream_options", "reasoning_effort",
}  # fmt: skip


def hide_content(content, masker: Masker):
    if content is None or isinstance(content, str):
        return masker.mask(content) if content else content
    if isinstance(content, list) and all(isinstance(p, dict) and p.get("type") == "text" for p in content):
        return [{"type": "text", "text": masker.mask(p.get("text", ""))} for p in content]
    raise HTTPException(422, "only text can be checked, images and files are not forwarded")


def hide(body: dict, masker: Masker) -> dict:
    out = {k: v for k, v in body.items() if k in ALLOWED}
    messages = []
    for m in body.get("messages") or []:
        clean = {"role": m.get("role"), "content": hide_content(m.get("content"), masker)}
        if m.get("tool_call_id"):
            clean["tool_call_id"] = m["tool_call_id"]
        if m.get("tool_calls"):
            clean["tool_calls"] = [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["function"]["name"], "arguments": masker.mask(c["function"].get("arguments") or "")}}
                for c in m["tool_calls"]
            ]  # fmt: skip
        messages.append(clean)
    if masker.values:
        messages.insert(0, {"role": "system", "content": NOTE})
    return {**out, "messages": messages}


def json_safe(masker: Masker, arguments: str) -> str:
    """Tool arguments are JSON inside a string, so a restored value must not break the quoting."""
    try:
        data = json.loads(arguments)
    except ValueError:
        return masker.restore(arguments)

    def walk(x):
        if isinstance(x, str):
            return masker.restore(x)
        if isinstance(x, list):
            return [walk(i) for i in x]
        return {k: walk(v) for k, v in x.items()} if isinstance(x, dict) else x

    return json.dumps(walk(data), ensure_ascii=False)


def reveal(data: dict, masker: Masker) -> dict:
    for choice in data.get("choices") or []:
        message = choice.get("message") or {}
        if isinstance(message.get("content"), str):
            message["content"] = masker.restore(message["content"])
        for call in message.get("tool_calls") or []:
            call["function"]["arguments"] = json_safe(masker, call["function"].get("arguments") or "")
    return data


async def reveal_stream(lines, masker: Masker):
    """Text goes out as it comes. Tool arguments are held until complete, half of a JSON is of no use anyway."""
    texts, calls = {}, {}
    async for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        data = json.loads(payload)
        for choice in data.get("choices") or []:
            i, delta = choice.get("index", 0), choice.setdefault("delta", {})
            text = texts.setdefault(i, StreamRestorer(masker))
            if isinstance(delta.get("content"), str):
                delta["content"] = text.feed(delta["content"])
            for part in delta.pop("tool_calls", None) or []:
                call = calls.setdefault(i, {}).setdefault(part.get("index", 0), {"id": "", "name": "", "arguments": ""})
                call["id"] = part.get("id") or call["id"]
                function = part.get("function") or {}
                call["name"] = function.get("name") or call["name"]
                call["arguments"] += function.get("arguments") or ""
            if choice.get("finish_reason"):
                if tail := text.finish():
                    delta["content"] = (delta.get("content") or "") + tail
                if calls.get(i):
                    delta["tool_calls"] = [
                        {"index": n, "id": c["id"], "type": "function",
                         "function": {"name": c["name"], "arguments": json_safe(masker, c["arguments"])}}
                        for n, c in sorted(calls.pop(i).items())
                    ]  # fmt: skip
        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


def create_app(transport: httpx.AsyncBaseTransport | None = None, method: str = METHOD) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        headers = {"Authorization": f"Bearer {UPSTREAM_KEY}"} if UPSTREAM_KEY else {}
        async with httpx.AsyncClient(headers=headers, timeout=300, transport=transport) as app.state.http:
            yield

    app = FastAPI(title="ru-pii-gateway", lifespan=lifespan)

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        masker = Masker(method)
        try:
            body = await run_in_threadpool(hide, await request.json(), masker)
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            raise HTTPException(422, "request is not in the chat completions format") from e
        http = request.app.state.http
        try:
            response = await http.send(http.build_request("POST", f"{UPSTREAM}/chat/completions", json=body), stream=True)
        except httpx.HTTPError as e:
            raise HTTPException(502, "model server is not available") from e
        if body.get("stream") and response.status_code == 200:

            async def events():
                try:
                    async for event in reveal_stream(response.aiter_lines(), masker):
                        yield event
                finally:
                    await response.aclose()

            return StreamingResponse(events(), media_type="text/event-stream")
        await response.aread()
        await response.aclose()
        try:
            data = response.json()
        except ValueError as e:
            raise HTTPException(502, "model server sent something other than JSON") from e
        return JSONResponse(reveal(data, masker) if response.status_code == 200 else data, response.status_code)

    return app


app = create_app()
