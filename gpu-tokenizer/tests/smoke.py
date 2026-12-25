"""Synthetic loopback smoke test for a running image."""

import base64
import io
import json

from PIL import Image
from staging import StagingServer, server_arguments


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def stream_choices(response):
    response.raise_for_status()

    for line in response.iter_lines():
        if line == b"data: [DONE]":
            return

        if line.startswith(b"data: "):
            yield from json.loads(line[6:])["choices"]

    raise RuntimeError("Interrupted stream")


def check_tool(name, arguments):
    require(name == "check", "Unexpected tool selection")
    require(json.loads(arguments) == {"ok": True}, "Unexpected tool arguments")


def check_streamed_tool(response):
    name = []
    arguments = []
    finish = None

    for choice in stream_choices(response):
        finish = choice.get("finish_reason") or finish

        for call in choice["delta"].get("tool_calls") or ():
            require(call["index"] == 0, "Expected a single tool call")
            function = call.get("function") or {}
            name.append(function.get("name") or "")
            arguments.append(function.get("arguments") or "")

    require(finish == "tool_calls", "Missing tool call finish reason")
    check_tool("".join(name), "".join(arguments))


def check_structured_output(server):
    options = {"temperature": 0, "max_tokens": 128}
    messages = [{"role": "user", "content": 'Return a JSON object containing "ok": true.'}]

    with server.chat(
        messages=messages, response_format={"type": "json_object"}, **options
    ) as response:
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        require(isinstance(json.loads(content), dict), "Expected a JSON object")

    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    function = {"name": "check", "description": "Record the status", "parameters": schema}
    tools = [{"type": "function", "function": function}]
    messages = [{"role": "user", "content": "Call the check function with ok set to true."}]

    request = dict(messages=messages, tools=tools, tool_choice="auto", **options)

    with server.chat(**request) as response:
        response.raise_for_status()
        calls = response.json()["choices"][0]["message"]["tool_calls"]
        require(len(calls) == 1, "Expected a single tool call")
        call = calls[0]["function"]
        check_tool(call["name"], call["arguments"])

    with server.chat(stream=True, **request) as response:
        check_streamed_tool(response)

    strict = [{"type": "function", "function": {**function, "strict": True}}]
    forced = {"type": "function", "function": {"name": "check"}}
    response_format = {"type": "json_schema", "json_schema": {"name": "status", "schema": schema}}

    for unsupported in (
        {"response_format": response_format},
        {"structured_outputs": {"regex": "abc"}, "stream": True},
        {"logprobs": True, "stream": True},
        {"use_beam_search": True, "stream": True},
        {"response_format": {"type": "json_object"}, "stop": ["}"], "stream": True},
        {"response_format": {"type": "json_object"}, "stop_token_ids": [1], "stream": True},
        {"tools": tools, "tool_choice": forced},
        {"tools": strict, "tool_choice": "auto"},
        {"tools": strict, "tool_choice": forced},
    ):
        with server.chat(messages=messages, **unsupported, **options) as response:
            require(response.status_code == 400, "Unsupported grammar accepted")


def check_inputs(server):
    with server.post("/v1/completions", prompt="x", stream=True, logprobs=1) as response:
        require(response.status_code == 400, "Unsupported streaming logprobs accepted")

    with server.post(
        "/inference/v1/generate",
        token_ids=server.forced_ids,
        stream=True,
        sampling_params={"structured_outputs": {"regex": "abc"}},
    ) as response:
        require(response.status_code == 400, "Unsupported token stream constraint accepted")

    for prompt in (server.forced_ids, [server.forced_ids, server.forced_ids]):
        for stream in (False, True):
            with server.post(
                "/v1/completions", prompt=prompt, echo=True, stream=stream
            ) as response:
                require(response.status_code == 400, "Supplied token IDs echoed")

    with server.post("/detokenize", tokens=server.forced_ids) as response:
        require(response.status_code == 400, "GPU-mode detokenization guard missing")

    for text in ("cafe\u0301 你好 👋🏾", "a\x00b\r\n", "Hello world. " * 6000):
        with server.post("/tokenize", prompt=text) as response:
            response.raise_for_status()
            require(response.json()["tokens"] == server.reference(text), "Input IDs differ")


def check_stream(server):
    with server.repeat("Repeat a.", 32, stream=True) as response:
        parts = []
        finish = None

        for choice in stream_choices(response):
            parts.append(choice["delta"].get("content") or "")
            finish = choice.get("finish_reason") or finish

        require("".join(parts) == "a" * 32 and finish == "length", "Output mismatch")


def check_image(server):
    image = io.BytesIO()
    Image.new("RGB", (224, 224), "blue").save(image, format="PNG")
    data = base64.b64encode(image.getvalue()).decode("ascii")
    content = [
        {"type": "text", "text": "Repeat a."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
    ]

    with server.repeat(content, 16) as response:
        response.raise_for_status()
        require(
            response.json()["choices"][0]["message"]["content"] == "a" * 16,
            "Image request output mismatch",
        )


def main():
    server = StagingServer(server_arguments().parse_args())
    server.check_health()
    check_inputs(server)
    check_stream(server)
    check_image(server)
    check_structured_output(server)
    print("GPU tokenizer smoke test passed")


if __name__ == "__main__":
    main()
