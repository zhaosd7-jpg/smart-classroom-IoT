from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from openai import OpenAI

from backend.models import AtomicEvent, ComplexEvent, Observation, ServiceComposition

LOGGER = logging.getLogger(__name__)


def load_service_catalog(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    if not text:
        raise ValueError("Model returned empty content.")

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and start < end:
        return text[start : end + 1]
    return text


def parse_service_composition(raw: str, goal: str) -> ServiceComposition:
    try:
        payload = json.loads(_extract_json_text(raw))
    except json.JSONDecodeError as exc:
        LOGGER.error("Model response could not be parsed as JSON: %r", raw)
        raise ValueError("Model response is not valid JSON") from exc
    except ValueError:
        raise

    return ServiceComposition(
        goal=goal,
        selected_services=payload["selected_services"],
        workflow_steps=payload["workflow_steps"],
        reason=payload["reason"],
    )


class LLMServiceComposer:
    def __init__(
        self,
        model: str,
        service_catalog: list[dict[str, str]],
        client: OpenAI | None = None,
    ) -> None:
        self.model = model
        self.service_catalog = service_catalog
        self.client = client or OpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.environ.get("OPENAI_BASE_URL"),
        )

    @staticmethod
    def _extract_message_content(message: object) -> str:
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content

        refusal = getattr(message, "refusal", None)
        if refusal:
            raise ValueError(f"Model refused the request: {refusal}")

        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            raise ValueError("Model returned tool calls instead of JSON content.")

        message_dump = getattr(message, "model_dump_json", None)
        if callable(message_dump):
            LOGGER.error("Model returned no content. Raw message: %s", message_dump(exclude_none=True))
        else:
            LOGGER.error("Model returned no content. Raw message object: %r", message)
        raise ValueError("Model returned empty content.")

    def compose(
        self,
        goal: str,
        observations: list[Observation],
        atomic_events: list[AtomicEvent],
        complex_events: list[ComplexEvent],
    ) -> ServiceComposition:
        prompt = {
            "goal": goal,
            "observations": [observation.model_dump(mode="json") for observation in observations],
            "atomic_events": [event.model_dump() for event in atomic_events],
            "complex_events": [event.model_dump() for event in complex_events],
            "service_catalog": self.service_catalog,
            "instructions": [
                "Select only services from the service_catalog.",
                "Return only one JSON object.",
                "Do not use markdown code fences.",
                "Return JSON with keys: selected_services, workflow_steps, reason.",
            ],
        }
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an IoT service composition assistant. "
                        "Output only a single JSON object with keys "
                        "selected_services, workflow_steps, and reason."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=True)},
            ],
        )
        content = self._extract_message_content(response.choices[0].message)
        return parse_service_composition(content, goal)
