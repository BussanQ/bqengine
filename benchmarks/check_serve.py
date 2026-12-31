"""Smoke test an idle local bqengine serve instance with a chat model."""

import argparse
import http.client
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
MESSAGES = "/v1/messages"


def check(port, key, check_lanes=False):
    @contextmanager
    def request(path, body=None, status=200, auth=True):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        headers = {"Content-Type": "application/json"}
        if key and auth:
            if path == MESSAGES:
                headers["x-api-key"] = key
            else:
                headers["Authorization"] = f"Bearer {key}"
        try:
            if body is None:
                conn.request("GET", path, headers=headers)
            else:
                conn.request("POST", path, json.dumps(body), headers)
            with conn.getresponse() as response:
                assert response.status == status, (path, response.status, status)
                yield response
        finally:
            conn.close()

    def fetch(*args, **kwargs):
        with request(*args, **kwargs) as response:
            assert response.getheader("Content-Type").startswith("application/json")
            return json.load(response)

    info = fetch("/v1/models")["data"][0]
    model = info["id"]
    health = fetch("/health")
    assert health["model"] == model
    assert info["context_length"] == info["max_model_len"] == health["context"] > 0
    prompt = "Reply with one word: hello."
    chat = dict(model=model, messages=[dict(role="user", content=prompt)],
                temperature=0, max_tokens=32)
    responses = dict(model=model, input=prompt, temperature=0, max_output_tokens=32)
    if key:
        assert fetch(MESSAGES, chat, 401, auth=False)["type"] == "error"
        assert "error" in fetch("/health", status=401, auth=False)
    assert "error" in fetch(CHAT, dict(chat, model=model + "-missing"), 404)
    assert "error" in fetch(CHAT, dict(chat, max_tokens=0, stream=True), 400)
    assert fetch(MESSAGES, {"messages": chat["messages"]}, 400)["type"] == "error"

    def generate(path):
        body = responses if path == RESPONSES else chat
        reply = fetch(path, body)
        assert reply["model"] == model and reply["usage"]
        body = dict(body, stream=True)
        if path == CHAT:
            body["stream_options"] = {"include_usage": True}
        with request(path, body) as response:
            assert response.getheader("Content-Type").startswith("text/event-stream")
            frames = response.read().decode().replace("\r\n", "\n").split("\n\n")
        frames = [f for f in frames if f and not f.startswith(":")]
        if path == CHAT:
            assert frames.pop() == "data: [DONE]"
        events = []
        for frame in frames:
            lines = frame.splitlines()
            assert lines[-1].startswith("data: ")
            event = json.loads(lines[-1][6:])
            assert "error" not in event
            if path != CHAT:
                assert lines[0] == "event: " + event["type"]
            events.append(event)
        if path == CHAT:
            assert reply["object"] == "chat.completion"
            assert events[0]["choices"][0]["delta"]["role"] == "assistant"
            assert any(c["delta"].get("content") or c["delta"].get("reasoning_content")
                       for e in events for c in e["choices"])
            assert events[-2]["choices"][0]["finish_reason"]
            assert events[-1]["choices"] == [] and events[-1]["usage"]["completion_tokens"]
        elif path == RESPONSES:
            assert reply["object"] == "response"
            assert events[0]["type"] == "response.created"
            assert all(e["sequence_number"] == i for i, e in enumerate(events))
            assert any(e["type"].endswith(".delta") for e in events)
            assert events[-1]["type"] in ("response.completed", "response.incomplete")
            assert events[-1]["response"]["usage"]["output_tokens"]
        else:
            assert reply["type"] == "message"
            assert events[0]["type"] == "message_start"
            assert any(e["type"] == "content_block_delta" for e in events)
            assert events[-2]["type"] == "message_delta"
            assert events[-1]["type"] == "message_stop"
        print(path, "JSON + SSE OK")

    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(generate, [CHAT, RESPONSES, MESSAGES]))

    if check_lanes:
        # Keep requests alive until every lane has actually started. Merely
        # receiving SSE headers does not imply admission to the GPU batch.
        lanes = health["lanes"]
        with ExitStack() as stack:
            for i in range(lanes):
                body = dict(chat, stream=True, ignore_eos=True, cache_salt=f"lane-{i}")
                del body["max_tokens"]
                stack.enter_context(request(CHAT, body))
            for _ in range(100):
                state = fetch("/health")
                if state["active"] == lanes:
                    break
                time.sleep(0.05)
            else:
                raise AssertionError(("not all lanes admitted", state))
        for _ in range(100):
            state = fetch("/health")
            if not state["active"] and not state["queued"]:
                break
            time.sleep(0.05)
        else:
            raise AssertionError("lane check did not drain")
        print(f"{lanes} simultaneous requests without max_tokens OK")

    # An oversized explicit limit should be clamped to remaining context.
    before = fetch("/health")["cancelled"]
    with request(CHAT, dict(chat, stream=True, max_tokens=health["context"] + 1, ignore_eos=True)) as response:
        assert any(line.startswith(b"data: ") for line in response)
        assert fetch("/health")["active"] > 0
    for _ in range(100):
        state = fetch("/health")
        if state["cancelled"] > before and not state["active"] and not state["queued"]:
            break
        time.sleep(0.1)
    else:
        raise AssertionError("disconnected request was not cancelled")
    assert fetch(CHAT, chat)["choices"]
    print("Disconnect cancellation and subsequent request OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--check-lanes", action="store_true",
                        help="check simultaneous admission on an idle server with room for all lanes")
    args = parser.parse_args()
    check(args.port, os.environ.get("BQENGINE_API_KEY"), args.check_lanes)
