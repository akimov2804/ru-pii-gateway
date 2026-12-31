import json

import httpx
import pytest
from fastapi.testclient import TestClient

from pii.gateway import create_app

QUESTION = "Клиент Сергей Иванов, тел. 89031234567, просит возврат"


class Upstream(httpx.AsyncBaseTransport):
    def __init__(self, reply):
        self.reply, self.seen = reply, None

    async def handle_async_request(self, request):
        self.seen = json.loads(await request.aread())
        return self.reply


def answer(**message):
    return httpx.Response(200, json={"choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})


def post(reply, **body):
    upstream = Upstream(reply)
    with TestClient(create_app(upstream)) as client:
        r = client.post("/v1/chat/completions", json={"model": "m", "messages": [{"role": "user", "content": QUESTION}], **body})
    return r, upstream.seen


def test_nothing_personal_leaves():
    r, seen = post(answer(content="Позвоните [PERSON_1]: [PHONE_1]"), user="ivanov@mail.ru", metadata={"name": "Сергей Иванов"})
    sent = json.dumps(seen, ensure_ascii=False)
    assert "Иванов" not in sent and "9031234567" not in sent and "mail.ru" not in sent
    assert r.json()["choices"][0]["message"]["content"] == "Позвоните Сергей Иванов: 89031234567"


def test_labels_are_stable_between_turns():
    history = [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": "Сергей Иванов ждёт"},
        {"role": "user", "content": "Напиши Сергею Иванову"},
    ]
    _, seen = post(answer(content="ok"), messages=history)
    assert [m["content"].count("[PERSON_1]") for m in seen["messages"][1:]] == [1, 1, 1]


def test_tool_calls():
    call = {"id": "1", "type": "function", "function": {"name": "find", "arguments": '{"name": "[PERSON_1]", "limit": 2}'}}
    r, _ = post(answer(content=None, tool_calls=[call]))
    assert json.loads(r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"name": "Сергей Иванов", "limit": 2}


def test_images_are_refused():
    r, seen = post(answer(content="ok"), messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])
    assert r.status_code == 422 and seen is None


def test_stream():
    pieces = [
        {"content": "Для [PER"},
        {"content": "SON_1] готово"},
        {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "call", "arguments": '{"to": "[PHO'}}]},
        {"tool_calls": [{"index": 0, "function": {"arguments": 'NE_1]"}'}}]},
    ]
    events = [{"choices": [{"index": 0, "delta": d}]} for d in pieces] + [{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
    raw = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    r, _ = post(httpx.Response(200, content=raw), stream=True)
    got = [json.loads(x[6:]) for x in r.text.split("\n\n") if x.startswith("data: {")]
    deltas = [e["choices"][0]["delta"] for e in got]
    assert "".join(d.get("content") or "" for d in deltas) == "Для Сергей Иванов готово"
    assert json.loads(deltas[-1]["tool_calls"][0]["function"]["arguments"]) == {"to": "89031234567"}
    assert r.text.endswith("data: [DONE]\n\n")


@pytest.mark.parametrize("body", [{"messages": "text"}, {"messages": [1]}])
def test_bad_request(body):
    assert post(answer(content="ok"), **body)[0].status_code == 422


def test_model_error_is_passed_on():
    assert post(httpx.Response(429, json={"error": "limit"}))[0].status_code == 429
