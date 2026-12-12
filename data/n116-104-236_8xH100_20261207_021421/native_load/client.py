"""Concurrent bounded native tool-use checks; not Harbor / Terminal-Bench episodes."""
import asyncio
import json
import sys
from pathlib import Path

import aiohttp


async def complete(client, session_id, messages, tools=None):
    body = {
        "model": "Qwen/Qwen4-35B-A3B-FP8",
        "messages": messages,
        "temperature": 0.6,
        "top_p": 0.95,
        "max_tokens": 8192,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body.update(tools=tools, tool_choice="auto")
    chunks, calls, content, reasoning = [], {}, "", ""
    async with client.post(
        "http://127.0.0.1:18800/v1/chat/completions",
        json=body,
        headers={"x-session-id": session_id},
    ) as response:
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}: {await response.text()}")
        async for raw in response.content:
            if not raw.startswith(b"data:"):
                continue
            data = raw[5:].strip()
            if data == b"[DONE]":
                continue
            event = json.loads(data)
            chunks.append(event)
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                content += delta.get("content") or ""
                reasoning += delta.get("reasoning") or delta.get("reasoning_content") or ""
                for tool in delta.get("tool_calls", []):
                    target = calls.setdefault(tool["index"], {
                        "id": "", "type": "function",
                        "function": {"name": "", "arguments": ""},
                    })
                    target["id"] += tool.get("id") or ""
                    for key in ("name", "arguments"):
                        target["function"][key] += tool.get("function", {}).get(key) or ""
    message = {"role": "assistant", "content": content or None}
    if reasoning:
        message["reasoning"] = reasoning
    if calls:
        message["tool_calls"] = [calls[key] for key in sorted(calls)]
    return message, chunks


async def task(client, sid, command, argv, expected, output):
    messages = [{"role": "user", "content": (
        f"Use the bash tool to execute this exact command: {command}\n"
        "You must call the tool first. After receiving its output, reply with only "
        "the observed output. Do not call any other commands."
    )}]
    tools = [{"type": "function", "function": {
        "name": "bash", "description": "Execute the single allowed native smoke command.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string", "enum": [command]}},
            "required": ["command"], "additionalProperties": False},
    }}]
    record = {"session_id": sid, "scope": "native smoke, not Terminal-Bench", "command": command}
    try:
        first, events = await complete(client, sid, messages, tools)
        record.update(first_response=first, first_stream_events=events)
        calls = first.get("tool_calls", [])
        assert len(calls) == 1, f"Expected one tool call, got {len(calls)}"
        call = calls[0]
        assert call["function"]["name"] == "bash"
        assert json.loads(call["function"]["arguments"]) == {"command": command}
        # Execute trusted argv from this file, never generated shell text.
        proc = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), 10)
        assert proc.returncode == 0 and stdout.decode().strip() == expected
        record["tool_result"] = {"exit_code": proc.returncode, "stdout": stdout.decode(), "stderr": stderr.decode()}
        messages += [first, {"role": "tool", "tool_call_id": call["id"], "content": stdout.decode()}]
        final, events = await complete(client, sid, messages)
        record.update(final_response=final, final_stream_events=events)
        assert expected in (final.get("content") or ""), "Expected output missing from final answer"
        record["status"] = "passed"
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    (output / f"{sid}.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k in ("session_id", "status", "error")}), flush=True)
    return record["status"] == "passed"


async def main():
    output = Path(sys.argv[1])
    output.mkdir(exist_ok=True, parents=True)
    concurrency = int(sys.argv[2])
    assert concurrency in (16, 32)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as client:
        results = await asyncio.gather(*[
            task(client, f"native_c{concurrency}_{i:02d}",
                 "python3 -c 'print(6 * 7)'", [sys.executable, "-c", "print(6 * 7)"], "42", output)
            for i in range(concurrency)
        ])
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
