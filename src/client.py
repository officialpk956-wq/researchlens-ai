import json
from urllib.request import Request, urlopen

from pydantic import ValidationError

from src.config import BASE, MODEL, key


class Client:
    calls = 0

    def ask(self, schema, instruction, data):
        if MODEL != "openrouter/free" and not MODEL.endswith(":free"):
            raise ValueError("Only free OpenRouter models allowed")
        messages = [
            dict(
                role="system",
                content=instruction
                + " Return only JSON matching "
                + json.dumps(schema.model_json_schema()),
            ),
            dict(role="user", content=json.dumps(data)),
        ]
        for _ in range(2):
            req = Request(
                BASE + "/chat/completions",
                json.dumps(dict(model=MODEL, messages=messages)).encode(),
                {"Authorization": "Bearer " + key(), "Content-Type": "application/json"},
            )
            self.calls += 1
            with urlopen(req, timeout=60) as response:
                raw = json.load(response)["choices"][0]["message"]["content"] or ""
            try:
                cleaned = raw.strip().removeprefix("```json").removesuffix("```").strip()
                return schema.model_validate_json(cleaned)
            except ValidationError:
                messages.extend(
                    [
                        dict(role="assistant", content=raw),
                        dict(
                            role="user",
                            content="Repair the JSON to match the schema exactly.",
                        ),
                    ]
                )
        raise ValueError("Invalid model output after repair")
