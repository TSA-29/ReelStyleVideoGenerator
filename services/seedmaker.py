import asyncio
import logging
import os
from typing import Any
from urllib.parse import urljoin, urlparse

import requests


ALLOWED_CONTENT_TYPES = {"text", "image_url", "audio_url", "video_url", "draft_task"}
POST_TASK_TIMEOUT_SECONDS = (10, 120)
GET_TASK_TIMEOUT_SECONDS = (10, 60)
VIDEO_DOWNLOAD_TIMEOUT_SECONDS = (10, 120)
MAX_RETRY_ATTEMPTS = 3
INITIAL_RETRY_BACKOFF_SECONDS = 2

logger = logging.getLogger(__name__)


class SeedMakerError(RuntimeError):
    """Base exception for SeedMaker failures that callers can classify."""


class SeedMakerBadRequestError(SeedMakerError):
    pass


class SeedMakerAuthError(SeedMakerError):
    pass


class SeedMakerHTTPError(SeedMakerError):
    pass


class SeedMakerRetryableError(SeedMakerError):
    pass


class SeedMakerSubmitTimeout(SeedMakerRetryableError):
    pass


class SeedMakerPollingTimeout(SeedMakerRetryableError):
    pass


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

    async def create_video_task(
        self,
        prompt_text: str,
        reference_video_url: str | None = None,
    ) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        mode = "text_to_video"

        if reference_video_url and reference_video_url.strip():
            content.append(
                {
                    "type": "video_url",
                    "video_url": {
                        "url": reference_video_url.strip(),
                    },
                    "role": "reference_video",
                }
            )
            mode = os.getenv("SEEDMAKER_VIDEO_REFERENCE_MODE", mode).strip() or mode

        payload = {
            "generationType": "video",
            "mode": mode,
            "model": self.MODEL_ID,
            "prompt": prompt_text,
            "content": content,
            "duration": 15,
            "ratio": "9:16",
        }

        self._validate_content_payload(content)
        logger.info(
            "Submitting SeedMaker video task mode=%s has_reference_video=%s",
            mode,
            bool(reference_video_url and reference_video_url.strip()),
        )
        response_json = await asyncio.to_thread(self._post_json, "/tasks", payload)

        task_id = response_json.get("data", {}).get("id")
        if not task_id:
            raise ValueError("SeedMaker response did not include data.id")
        if not isinstance(task_id, str):
            raise ValueError("SeedMaker response data.id was not a string")

        logger.info("SeedMaker task created task_id=%s", task_id)
        return task_id

    async def poll_task_status(self, task_id: str) -> dict[str, Any]:
        response_json = await asyncio.to_thread(self._get_json, f"/tasks/{task_id}")

        data = response_json.get("data")
        if data is None:
            raise ValueError("SeedMaker response did not include data")

        return data

    async def probe_video_duration_seconds(self, video_url: str) -> float:
        return await asyncio.to_thread(self._probe_video_duration_seconds, video_url)

    def _probe_video_duration_seconds(self, video_url: str) -> float:
        if not video_url.strip():
            raise ValueError("Video URL is empty")

        try:
            response = requests.get(video_url.strip(), timeout=VIDEO_DOWNLOAD_TIMEOUT_SECONDS)
        except requests.exceptions.RequestException as exc:
            raise SeedMakerRetryableError(f"Failed to download video for duration check: {exc}") from exc

        if response.status_code >= 400:
            raise SeedMakerRetryableError(
                "Failed to download video for duration check with HTTP "
                f"{response.status_code}: {response.text[:1000]}"
            )

        duration_seconds = self._mp4_duration_seconds(response.content)
        if duration_seconds is None:
            raise ValueError("Could not read MP4 duration metadata")
        return duration_seconds

    def _mp4_duration_seconds(self, data: bytes) -> float | None:
        for atom_type, content_start, atom_end in self._iter_mp4_atoms(data, 0, len(data)):
            if atom_type != b"moov":
                continue
            duration = self._duration_from_moov_atom(data, content_start, atom_end)
            if duration is not None:
                return duration
        return None

    def _duration_from_moov_atom(
        self,
        data: bytes,
        content_start: int,
        atom_end: int,
    ) -> float | None:
        for atom_type, mvhd_start, mvhd_end in self._iter_mp4_atoms(data, content_start, atom_end):
            if atom_type != b"mvhd":
                continue
            return self._duration_from_mvhd_atom(data, mvhd_start, mvhd_end)
        return None

    def _duration_from_mvhd_atom(self, data: bytes, content_start: int, atom_end: int) -> float | None:
        if content_start + 4 > atom_end:
            return None

        version = data[content_start]
        if version == 0:
            timescale_start = content_start + 12
            duration_start = content_start + 16
            duration_end = duration_start + 4
        elif version == 1:
            timescale_start = content_start + 20
            duration_start = content_start + 24
            duration_end = duration_start + 8
        else:
            return None

        if duration_end > atom_end:
            return None

        timescale = int.from_bytes(data[timescale_start:timescale_start + 4], "big")
        duration = int.from_bytes(data[duration_start:duration_end], "big")
        if timescale <= 0:
            return None
        return duration / timescale

    def _iter_mp4_atoms(
        self,
        data: bytes,
        start: int,
        end: int,
    ) -> list[tuple[bytes, int, int]]:
        atoms = []
        position = start
        while position + 8 <= end:
            size = int.from_bytes(data[position:position + 4], "big")
            atom_type = data[position + 4:position + 8]
            header_size = 8

            if size == 1:
                if position + 16 > end:
                    break
                size = int.from_bytes(data[position + 8:position + 16], "big")
                header_size = 16
            elif size == 0:
                size = end - position

            atom_end = position + size
            content_start = position + header_size
            if size < header_size or atom_end > end or content_start > atom_end:
                break

            atoms.append((atom_type, content_start, atom_end))
            position = atom_end
        return atoms

    def _validate_content_payload(self, content: list[dict[str, Any]]) -> None:
        for index, item in enumerate(content):
            content_type = item.get("type")
            if content_type not in ALLOWED_CONTENT_TYPES:
                raise ValueError(
                    "Invalid SeedMaker content type at "
                    f"content[{index}]: {content_type!r}. "
                    f"Allowed types are: {', '.join(sorted(ALLOWED_CONTENT_TYPES))}."
                )

            if content_type == "video_url":
                role = item.get("role")
                if role != "reference_video":
                    raise ValueError(
                        f"Invalid SeedMaker content[{index}]: video_url role must be reference_video"
                    )

                video_url = item.get("video_url")
                if not isinstance(video_url, dict):
                    raise ValueError(
                        f"Invalid SeedMaker content[{index}]: video_url must be an object"
                    )

                url = video_url.get("url")
                if not isinstance(url, str) or not url.strip():
                    raise ValueError(
                        f"Invalid SeedMaker content[{index}]: video_url.url is required"
                    )

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self._retry_request(
                method="post",
                path=path,
                payload=payload,
                timeout=POST_TASK_TIMEOUT_SECONDS,
            )
        except SeedMakerSubmitTimeout:
            raise
        except SeedMakerRetryableError as exc:
            raise SeedMakerRetryableError(
                f"Failed to submit SeedMaker task after retries: {exc}"
            ) from exc
        return response.json()

    def _get_json(self, path: str) -> dict[str, Any]:
        try:
            response = requests.get(
                f"{self.BASE_URL}{path}",
                headers=self.headers,
                timeout=GET_TASK_TIMEOUT_SECONDS,
            )
        except requests.exceptions.ReadTimeout as exc:
            raise SeedMakerPollingTimeout("Timed out while polling SeedMaker task status") from exc
        except requests.exceptions.ConnectTimeout as exc:
            raise SeedMakerPollingTimeout("Timed out connecting to SeedMaker while polling") from exc
        except requests.exceptions.RequestException as exc:
            raise SeedMakerRetryableError(f"Failed to poll SeedMaker task status: {exc}") from exc

        self._raise_for_non_retryable_response(response)
        if response.status_code == 429 or response.status_code >= 500:
            response = self._retry_request(
                method="get",
                path=path,
                payload=None,
                timeout=GET_TASK_TIMEOUT_SECONDS,
            )
        return response.json()

    def _retry_request(
        self,
        *,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
        timeout: tuple[int, int],
    ) -> requests.Response:
        backoff_seconds = INITIAL_RETRY_BACKOFF_SECONDS
        last_error: Exception | None = None
        url = f"{self.BASE_URL}{path}"

        for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
            try:
                if attempt > 1:
                    logger.info(
                        "Retrying SeedMaker %s %s attempt=%s",
                        method.upper(),
                        path,
                        attempt,
                    )

                response = requests.request(
                    method,
                    url,
                    headers=self.headers,
                    json=payload,
                    timeout=timeout,
                )
                self._raise_for_non_retryable_response(response)
                if response.status_code != 429 and response.status_code < 500:
                    return response

                last_error = SeedMakerRetryableError(
                    "SeedMaker returned retryable HTTP "
                    f"{response.status_code}: {response.text[:1000]}"
                )
            except requests.exceptions.ReadTimeout as exc:
                if method == "post":
                    raise SeedMakerSubmitTimeout(
                        "SeedMaker task submission timed out while waiting for a response. "
                        "The video may still have been accepted upstream, but no task_id was returned."
                    ) from exc
                last_error = SeedMakerPollingTimeout(
                    "Timed out while polling SeedMaker task status"
                )
            except requests.exceptions.ConnectTimeout as exc:
                last_error = SeedMakerRetryableError("Timed out connecting to SeedMaker")
                last_error.__cause__ = exc
            except requests.exceptions.RequestException as exc:
                last_error = SeedMakerRetryableError(f"SeedMaker request failed: {exc}")

            if attempt < MAX_RETRY_ATTEMPTS:
                import time

                time.sleep(backoff_seconds)
                backoff_seconds *= 2

        if last_error is not None:
            raise last_error

        raise SeedMakerRetryableError("SeedMaker request failed after retries")

    def _raise_for_non_retryable_response(self, response: requests.Response) -> None:
        if response.status_code == 400:
            raise SeedMakerBadRequestError(
                "SeedMaker rejected request parameters with HTTP 400. "
                f"Response: {response.text[:1000]}"
            )

        if response.status_code in {401, 403}:
            raise SeedMakerAuthError(
                "SeedMaker rejected the API key or permissions with HTTP "
                f"{response.status_code}. Response: {response.text[:1000]}"
            )

        if 400 <= response.status_code < 500 and response.status_code != 429:
            raise SeedMakerHTTPError(
                "SeedMaker rejected the request with HTTP "
                f"{response.status_code}. Response: {response.text[:1000]}"
            )

        if response.status_code != 429 and response.status_code < 500:
            response.raise_for_status()
