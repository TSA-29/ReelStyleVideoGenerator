from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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

    def save_series(self, series_id: str, record: dict[str, Any]) -> Path:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            **record,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        path = self._build_series_path(series_id)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def load_series(self, series_id: str) -> dict[str, Any] | None:
        path = self._build_series_path(series_id)
        if not path.exists():
            return None

        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Series record is not a JSON object")

        return payload

    def save_episode(self, series_id: str, episode_number: int, record: dict[str, Any]) -> Path:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            **record,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        path = self._build_episode_path(series_id, episode_number)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def load_episode(self, series_id: str, episode_number: int) -> dict[str, Any] | None:
        path = self._build_episode_path(series_id, episode_number)
        if not path.exists():
            return None

        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Episode record is not a JSON object")

        return payload

    def save_segment(
        self,
        series_id: str,
        episode_number: int,
        segment_number: int,
        record: dict[str, Any],
    ) -> Path:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            **record,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        path = self._build_segment_path(series_id, episode_number, segment_number)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def load_segment(
        self,
        series_id: str,
        episode_number: int,
        segment_number: int,
    ) -> dict[str, Any] | None:
        path = self._build_segment_path(series_id, episode_number, segment_number)
        if not path.exists():
            return None

        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Segment record is not a JSON object")

        return payload

    def list_segments(self, series_id: str, episode_number: int | None = None) -> list[dict[str, Any]]:
        safe_series_id = self._sanitize_id(series_id)
        if not self.base_dir.exists():
            return []

        if episode_number is None:
            pattern = f"series_{safe_series_id}_episode_*_segment_*.json"
        else:
            pattern = f"series_{safe_series_id}_episode_{episode_number}_segment_*.json"

        segments = []
        for path in sorted(self.base_dir.glob(pattern)):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                segments.append(payload)

        return sorted(
            segments,
            key=lambda segment: (
                int(segment.get("episode_number") or 0),
                int(segment.get("segment_number") or 0),
            ),
        )

    def list_episodes(self, series_id: str) -> list[dict[str, Any]]:
        safe_series_id = self._sanitize_id(series_id)
        if not self.base_dir.exists():
            return []

        episodes = []
        for path in sorted(self.base_dir.glob(f"series_{safe_series_id}_episode_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                episodes.append(payload)

        return sorted(
            episodes,
            key=lambda episode: int(episode.get("episode_number") or 0),
        )

    def _build_path(self, task_id: str) -> Path:
        return self.base_dir / f"{self._sanitize_id(task_id)}.json"

    def _build_series_path(self, series_id: str) -> Path:
        return self.base_dir / f"series_{self._sanitize_id(series_id)}.json"

    def _build_episode_path(self, series_id: str, episode_number: int) -> Path:
        return self.base_dir / (
            f"series_{self._sanitize_id(series_id)}_episode_{episode_number}.json"
        )

    def _build_segment_path(
        self,
        series_id: str,
        episode_number: int,
        segment_number: int,
    ) -> Path:
        return self.base_dir / (
            f"series_{self._sanitize_id(series_id)}_episode_{episode_number}"
            f"_segment_{segment_number}.json"
        )

    def _sanitize_id(self, value: str) -> str:
        return "".join(
            character if character.isalnum() or character in {"-", "_"} else "_"
            for character in value
        )
