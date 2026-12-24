"""Trusted 1P1D routing for greedy, fixed-budget token-ID requests."""

import json
from collections.abc import AsyncIterator

import httpx

DEFAULT_MODEL = "inkling"


async def _data_lines(stream: httpx.Response) -> AsyncIterator[str]:
    # The wire uses LF or CRLF. Text splitlines also splits on U+0085,
    # U+2028 and U+2029, which are legal inside a JSON string.
    pending = b""
    async for chunk in stream.aiter_bytes():
        pieces = (pending + chunk).split(b"\n")
        pending = pieces.pop()
        for part in pieces:
            yield part.removesuffix(b"\r").decode("utf-8")
    if pending:
        yield pending.removesuffix(b"\r").decode("utf-8")


async def generate(
    client: httpx.AsyncClient,
    prefill: str,
    decode: str | None,
    prompt: list[int],
    count: int,
    *,
    model: str = DEFAULT_MODEL,
) -> AsyncIterator[list[int]]:
    """Yield received token groups. Never accept or return client-supplied routing data."""
    if not prompt or count < 1:
        raise ValueError("expected a nonempty prompt and a positive token budget")
    if not model.strip():
        raise ValueError("expected a served model name")
    body = dict(
        model=model,
        prompt=prompt,
        max_tokens=count,
        temperature=0,
        ignore_eos=True,
        return_token_ids=True,
    )
    endpoint = prefill
    if decode and count > 1:
        result = await client.post(
            prefill + "/v1/completions",
            json={**body, "max_tokens": 1, "kv_transfer_params": {"do_remote_decode": True}},
        )
        result.raise_for_status()
        payload = result.json()
        first = payload["choices"][0]["token_ids"]
        params = payload.get("kv_transfer_params")
        if (
            len(first) != 1
            or not params
            or params.get("do_remote_prefill") is not True
            or params.get("remote_num_tokens") != len(prompt)
        ):
            raise RuntimeError("incomplete producer response")
        # Forward exactly once, unchanged. A retry must start with a fresh prefill.
        body.update(prompt=prompt + first, max_tokens=count - 1, kv_transfer_params=params)
        endpoint = decode
        yield first

    async with client.stream(
        "POST", endpoint + "/v1/completions", json={**body, "stream": True}
    ) as result:
        result.raise_for_status()
        async for line in _data_lines(result):
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                return
            payload = json.loads(line[6:])
            if "error" in payload:
                raise RuntimeError("generation failed")
            for choice in payload["choices"]:
                if ids := choice.get("token_ids"):
                    yield ids
        raise RuntimeError("incomplete completion stream")
