from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


class PromptStore:
    def __init__(self, base_dir: Path | None = None) -> None:
        self.base_dir = base_dir or Path(__file__).resolve().parent.parent / "generated_prompts"

    def save_prompt(self, task_id: str, topic: str, prompt: str) -> Path:
        self.base_dir.mkdir(parents=True, exist_ok=True)

        record = {
            "task_id": task_id,
            "topic": topic,
            "prompt": prompt,
            "saved_at": datetime.now(timezone.utc).isoformat(),
        }

        path = self._build_path(task_id)
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return path

    def load_prompt(self, task_id: str) -> str | None:
        path = self._build_path(task_id)
        if not path.exists():
            return None

        payload = json.loads(path.read_text(encoding="utf-8"))
        prompt = payload.get("prompt")

        if not isinstance(prompt, str) or not prompt.strip():
            return None

        return prompt.strip()

    def _build_path(self, task_id: str) -> Path:
        safe_task_id = "".join(
            character if character.isalnum() or character in {"-", "_"} else "_"
            for character in task_id
        )
        return self.base_dir / f"{safe_task_id}.json"
