"""Query a running `ragforge serve` instance with the standard library.

    ragforge serve --config demo/ragforge.yaml          # in another terminal
    python examples/http_client.py "Who leads Team Vega?"

Set RAGFORGE_API_TOKEN if the server requires a bearer token.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("RAGFORGE_URL", "http://127.0.0.1:8000")


def ask(question: str) -> dict[str, object]:
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("RAGFORGE_API_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(
        f"{BASE_URL}/v1/query",
        data=json.dumps({"question": question}).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=130) as response:
            body: dict[str, object] = json.load(response)
            return body
    except urllib.error.HTTPError as exc:
        error: dict[str, object] = json.load(exc)
        return error


def main() -> int:
    question = " ".join(sys.argv[1:]) or "How often is a full backup of the Ledger database taken?"
    body = ask(question)
    if "error" in body:
        print(f"request failed: {body['error']}")
        return 1
    print(f"{body['status']}: {body['answer']}")
    for citation in body["citations"]:  # type: ignore[attr-defined]
        print(f"  {citation['label']} -> {citation['source']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
