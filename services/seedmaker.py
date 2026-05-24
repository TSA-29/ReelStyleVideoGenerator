import asyncio
import logging
import os
from typing import Any
from urllib.parse import urljoin, urlparse

import requests


ALLOWED_CONTENT_TYPES = {"text", "image_url", "audio_url", "video_url", "draft_task"}
POST_TASK_TIMEOUT_SECONDS = (10, 120)
GET_TASK_TIMEOUT_SECONDS = (10, 60)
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
            response = requests.post(
                f"{self.BASE_URL}{path}",
                headers=self.headers,
                json=payload,
                timeout=POST_TASK_TIMEOUT_SECONDS,
            )
        except requests.exceptions.ReadTimeout as exc:
            raise SeedMakerSubmitTimeout(
                "SeedMaker task submission timed out while waiting for a response. "
                "The video may still have been accepted upstream, but no task_id was returned."
            ) from exc
        except requests.exceptions.ConnectTimeout as exc:
            raise SeedMakerRetryableError("Timed out connecting to SeedMaker") from exc
        except requests.exceptions.RequestException as exc:
            raise SeedMakerRetryableError(f"Failed to submit SeedMaker task: {exc}") from exc

        self._raise_for_non_retryable_response(response)
        if response.status_code == 429 or response.status_code >= 500:
            response = self._retry_request(
                method="post",
                path=path,
                payload=payload,
                timeout=POST_TASK_TIMEOUT_SECONDS,
            )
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
