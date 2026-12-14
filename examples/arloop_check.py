"""Greedy ARLoop API checks. Run against a dedicated, locally served model."""

import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

CASES = {
    "primary": ("The capital of France is", 32),
    "alternate": ("The largest planet in our solar system is", 8),
    "long": ("The book is on the table. " * 23 + "The capital of France is", 4),
}


def require(ok: bool, message: str) -> None:
    if not ok:
        raise RuntimeError(message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=18341)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Local Transformers reference JSON")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    base = f"http://127.0.0.1:{args.port}"

    def send(name, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        request = Request(base + path, data, {"Content-Type": "application/json"})
        with urlopen(request, timeout=240) as response:
            payload = response.read()
            result = json.loads(payload) if payload else None
            record = {"status": response.status, "request": body, "response": result}
            (args.output / f"{name}.json").write_text(json.dumps(record, indent=2))
            require(response.status == 200, f"{name} returned {response.status}")
            return result

    def complete(name, prompt, count):
        result = send(
            name,
            "/v1/completions",
            {
                "model": args.model,
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": count,
                "return_token_ids": True,
            },
        )
        require(result["model"] == args.model, "Wrong model served")
        choices = sorted(result["choices"], key=lambda choice: choice["index"])
        expected = len(prompt) if isinstance(prompt, list) else 1
        require(
            [choice["index"] for choice in choices] == list(range(expected)),
            f"{name} returned unexpected choice indices",
        )
        for choice in choices:
            require(
                choice["finish_reason"] == "length" and len(choice["token_ids"]) == count,
                f"{name} did not produce {count} tokens",
            )
        return choices

    send("health", "/health")
    models = send("models", "/v1/models")
    require(args.model in {m["id"] for m in models["data"]}, "Model is missing")
    singles = {name: complete(name, *case)[0] for name, case in CASES.items()}
    first = singles["primary"]["token_ids"]
    other = singles["alternate"]["token_ids"]
    require(len(singles["long"]["prompt_token_ids"]) > 128, "Expected a longer prompt")
    (repeat,) = complete("repeat", *CASES["primary"])
    prompts = [CASES[name][0] for name in ("alternate", "primary")]
    mixed = complete("mixed", prompts, len(other))
    send("after", "/health")
    require(first[: len(other)] != other, "Prompts produced identical prefixes")
    require(first == repeat["token_ids"], "Greedy repeat diverged after another request")
    require(
        [c["token_ids"] for c in mixed] == [other, first[: len(other)]],
        "Batched tokens differ from separate requests",
    )
    if args.reference:
        reference = json.loads(args.reference.read_text())
        for name, (prompt, count) in CASES.items():
            ref = reference[name]
            require(ref["prompt"] == prompt, f"{name}: reference prompt mismatch")
            require(
                [singles[name]["prompt_token_ids"]] == ref["input_ids"],
                f"{name}: input token IDs differ",
            )
            ids = singles[name]["token_ids"]
            for index, (token, expected) in enumerate(zip(ids, ref["generated_ids"], strict=True)):
                require(
                    token == expected, f"{name} token {index}: got {token}, expected {expected}"
                )
            print(f"{name}: {count}/{count} greedy token IDs match Transformers")
    print(f"{args.model}: health, model list, greedy repeat and batched requests passed")


if __name__ == "__main__":
    main()
