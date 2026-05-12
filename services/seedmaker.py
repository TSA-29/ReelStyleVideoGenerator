import asyncio
import os
from typing import Any
from urllib.parse import urljoin, urlparse

import requests


class SeedMakerService:
    BASE_URL = "https://seedmaker.internal.tianlang.ai/api/v1"
    MODEL_ID = "ep-20260327143137-pwdn2"

    def __init__(self) -> None:
        self.api_key = os.getenv("SEEDMAKER_API_KEY")
        if not self.api_key:
            raise RuntimeError("SEEDMAKER_API_KEY is not set")

    @property
    def headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    @property
    def asset_base_url(self) -> str:
        parsed = urlparse(self.BASE_URL)
        return f"{parsed.scheme}://{parsed.netloc}"

    def resolve_asset_url(self, value: str) -> str:
        if not value.strip():
            raise ValueError("SeedMaker asset URL is empty")

        return urljoin(f"{self.asset_base_url}/", value)

    async def create_video_task(self, prompt_text: str) -> str:
        payload = {
            "generationType": "video",
            "mode": "text_to_video",
            "model": self.MODEL_ID,
            "prompt": prompt_text,
            "content": [{"type": "text", "text": prompt_text}],
            "duration": 15,
            "ratio": "9:16",
        }

        response_json = await asyncio.to_thread(self._post_json, "/tasks", payload)

        task_id = response_json.get("data", {}).get("id")
        if not task_id:
            raise ValueError("SeedMaker response did not include data.id")

        return task_id

    async def poll_task_status(self, task_id: str) -> dict[str, Any]:
        response_json = await asyncio.to_thread(self._get_json, f"/tasks/{task_id}")

        data = response_json.get("data")
        if data is None:
            raise ValueError("SeedMaker response did not include data")

        return data

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        response = requests.post(
            f"{self.BASE_URL}{path}",
            headers=self.headers,
            json=payload,
            timeout=60,
        )
        response.raise_for_status()
        return response.json()

    def _get_json(self, path: str) -> dict[str, Any]:
        response = requests.get(
            f"{self.BASE_URL}{path}",
            headers=self.headers,
            timeout=60,
        )
        response.raise_for_status()
        return response.json()
