from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from services.gemini import GeminiService
from services.prompt_store import PromptStore
from services.seedmaker import (
    SeedMakerAuthError,
    SeedMakerBadRequestError,
    SeedMakerError,
    SeedMakerRetryableError,
    SeedMakerService,
    SeedMakerSubmitTimeout,
)


logger = logging.getLogger(__name__)

TERMINAL_SUCCESS_STATUSES = {"succeeded", "success", "completed", "complete"}
TERMINAL_FAILURE_STATUSES = {"failed", "failure", "error", "cancelled", "canceled"}
MAX_EPISODE_COUNT = 5
DEFAULT_GEMINI_PLANNING_TIMEOUT_SECONDS = 120
DEFAULT_VIDEO_GENERATION_TIMEOUT_SECONDS = 20 * 60


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_series_id() -> str:
    return uuid.uuid4().hex


class SeriesRunner:
    def __init__(
        self,
        *,
        gemini: GeminiService,
        seedmaker: SeedMakerService,
        prompt_store: PromptStore,
        poll_interval_seconds: int = 15,
        planning_timeout_seconds: int = DEFAULT_GEMINI_PLANNING_TIMEOUT_SECONDS,
        video_generation_timeout_seconds: int = DEFAULT_VIDEO_GENERATION_TIMEOUT_SECONDS,
    ) -> None:
        self.gemini = gemini
        self.seedmaker = seedmaker
        self.prompt_store = prompt_store
        self.poll_interval_seconds = poll_interval_seconds
        self.planning_timeout_seconds = planning_timeout_seconds
        self.video_generation_timeout_seconds = video_generation_timeout_seconds

    async def create_series(
        self,
        topic: str,
        episode_count: int,
        *,
        style_intensity: str | None = None,
        audience_level: str | None = None,
        language: str = "Chinese",
        mode: str = "educational_microdrama",
    ) -> dict[str, Any]:
        if episode_count < 1 or episode_count > MAX_EPISODE_COUNT:
            raise ValueError(f"episode_count must be between 1 and {MAX_EPISODE_COUNT}")

        series_id = new_series_id()
        now = utc_now()
        record = {
            "series_id": series_id,
            "topic": topic,
            "episode_count": episode_count,
            "style_intensity": style_intensity,
            "audience_level": audience_level,
            "language": language,
            "mode": mode,
            "status": "queued",
            "status_detail": "Queued for series planning.",
            "current_episode": None,
            "series_plan": None,
            "continuity_state": {
                "series_continuity": "",
                "episode_history": [],
                "latest_notes": "",
                "latest_continuity_passport": None,
                "continuity_rules": [],
            },
            "error_message": None,
            "created_at": now,
        }
        self.prompt_store.save_series(series_id, record)
        return record

    async def run_series(self, series_id: str) -> None:
        try:
            logger.info("Series background task started for series_id=%s", series_id)
            series = self.prompt_store.load_series(series_id)
            if series is None:
                raise ValueError(f"Series {series_id} does not exist")

            series["status"] = "planning"
            series["status_detail"] = "Building the series arc and continuity bible."
            series["error_message"] = None
            self.prompt_store.save_series(series_id, series)
            logger.info("Series status set to planning for series_id=%s", series_id)

            episode_count = int(series["episode_count"])
            logger.info(
                "Calling LLM generate_series_plan for series_id=%s topic=%r episode_count=%s",
                series_id,
                series.get("topic"),
                episode_count,
            )
            series_plan = await asyncio.wait_for(
                self.gemini.generate_series_plan(
                    topic=self._require_string(series.get("topic"), "topic"),
                    episode_count=episode_count,
                    audience_level=self._string_or_none(series.get("audience_level")),
                    style_intensity=self._string_or_none(series.get("style_intensity")),
                    language=self._string_or_none(series.get("language")) or "Chinese",
                ),
                timeout=self.planning_timeout_seconds,
            )
            logger.info("LLM series plan response received for series_id=%s", series_id)

            continuity_state = {
                "series_continuity": self._build_series_continuity_summary(series_plan),
                "episode_history": [],
                "latest_notes": "",
                "latest_continuity_passport": None,
                "continuity_rules": series_plan.get("continuity_rules", []),
            }
            series["series_plan"] = series_plan
            series["continuity_state"] = continuity_state
            series["current_episode"] = 1
            series["status_detail"] = "Series plan ready. Starting Episode 1."
            self.prompt_store.save_series(series_id, series)
            logger.info("Series plan saved for series_id=%s", series_id)

            episode_plans = self._episode_plans_by_number(series_plan)

            previous_script = None
            previous_video_url = None

            for episode_number in range(1, episode_count + 1):
                existing_episode = self.prompt_store.load_episode(series_id, episode_number)
                if existing_episode and existing_episode.get("status") in {
                    "completed",
                    "succeeded",
                }:
                    previous_script = self._script_from_episode(existing_episode)
                    previous_video_url = self._string_or_none(existing_episode.get("video_url"))
                    continue

                series["status"] = "generating_episode"
                series["status_detail"] = f"Scripting Episode {episode_number} with continuity input."
                series["current_episode"] = episode_number
                series["continuity_state"] = continuity_state
                self.prompt_store.save_series(series_id, series)

                if episode_number == 1:
                    logger.info("Episode 1 prompt generation started for series_id=%s", series_id)

                episode = await self._generate_and_start_episode(
                    series_id=series_id,
                    series_plan=series_plan,
                    episode_plan=episode_plans[episode_number],
                    episode_number=episode_number,
                    continuity_state=continuity_state,
                    previous_script=previous_script,
                    previous_video_url=previous_video_url,
                )

                series["status"] = "polling_episode"
                series["status_detail"] = (
                    f"Episode {episode_number} submitted to SeedMaker. "
                    "Polling for generated video."
                )
                series["continuity_state"] = continuity_state
                self.prompt_store.save_series(series_id, series)

                episode = await self._wait_for_episode_video(series_id, episode)

                previous_script = self._script_from_episode(episode)
                previous_video_url = self._string_or_none(episode.get("video_url"))
                continuity_state = self._advance_continuity(
                    continuity_state=continuity_state,
                    episode=episode,
                )
                series["continuity_state"] = continuity_state
                series["status_detail"] = (
                    f"Episode {episode_number} complete. "
                    f"{'Preparing the next handoff.' if episode_number < episode_count else 'Finalizing series.'}"
                )
                series["error_message"] = None
                self.prompt_store.save_series(series_id, series)

            series["status"] = "completed"
            series["status_detail"] = "All episodes completed."
            series["current_episode"] = episode_count
            series["continuity_state"] = continuity_state
            series["error_message"] = None
            self.prompt_store.save_series(series_id, series)
        except Exception as exc:
            logger.exception("Series generation failed for series_id=%s", series_id)
            self._mark_series_failed(series_id, self._format_exception(exc))

    async def _generate_and_start_episode(
        self,
        *,
        series_id: str,
        series_plan: dict[str, Any],
        episode_plan: dict[str, Any],
        episode_number: int,
        continuity_state: dict[str, Any],
        previous_script: str | None,
        previous_video_url: str | None,
    ) -> dict[str, Any]:
        episode = {
            "series_id": series_id,
            "episode_number": episode_number,
            "status": "generating_prompt",
            "episode_plan": episode_plan,
            "script": None,
            "prompt": None,
            "task_id": None,
            "previous_episode_script": previous_script,
            "reference_video_url": previous_video_url,
            "chain_input": {
                "previous_episode_number": episode_number - 1 if episode_number > 1 else None,
                "previous_episode_script_used": bool(previous_script),
                "previous_video_reference_used": bool(previous_video_url),
                "previous_video_url": previous_video_url,
            },
            "video_url": None,
            "error_message": None,
            "created_at": utc_now(),
        }
        self.prompt_store.save_episode(series_id, episode_number, episode)

        script_payload = await self.gemini.generate_episode_prompt(
            series_plan=series_plan,
            episode_number=episode_number,
            continuity_state=continuity_state,
            previous_episode_script=previous_script,
            previous_video_url=previous_video_url,
        )
        seedmaker_prompt = self._require_string(
            script_payload.get("seedmaker_prompt"),
            "seedmaker_prompt",
        )
        try:
            task_id = await self.seedmaker.create_video_task(
                seedmaker_prompt,
                reference_video_url=previous_video_url,
            )
        except SeedMakerSubmitTimeout as exc:
            episode["status"] = "submit_timeout"
            episode["script"] = script_payload
            episode["prompt"] = seedmaker_prompt
            episode["error_message"] = str(exc)
            self.prompt_store.save_episode(series_id, episode_number, episode)
            logger.warning(
                "SeedMaker task submission timed out for series_id=%s episode=%s",
                series_id,
                episode_number,
            )
            raise RuntimeError(
                f"Episode {episode_number} SeedMaker submission timed out"
            ) from exc
        except (SeedMakerBadRequestError, SeedMakerAuthError) as exc:
            episode["status"] = "failed"
            episode["script"] = script_payload
            episode["prompt"] = seedmaker_prompt
            episode["error_message"] = str(exc)
            self.prompt_store.save_episode(series_id, episode_number, episode)
            logger.error(
                "SeedMaker task submission failed for series_id=%s episode=%s: %s",
                series_id,
                episode_number,
                exc,
            )
            raise RuntimeError(f"Episode {episode_number} SeedMaker submission failed") from exc
        except SeedMakerRetryableError as exc:
            episode["status"] = "submit_retry_exhausted"
            episode["script"] = script_payload
            episode["prompt"] = seedmaker_prompt
            episode["error_message"] = str(exc)
            self.prompt_store.save_episode(series_id, episode_number, episode)
            logger.error(
                "SeedMaker task submission exhausted retries for series_id=%s episode=%s: %s",
                series_id,
                episode_number,
                exc,
            )
            raise RuntimeError(
                f"Episode {episode_number} SeedMaker submission failed after retries"
            ) from exc
        except SeedMakerError as exc:
            episode["status"] = "failed"
            episode["script"] = script_payload
            episode["prompt"] = seedmaker_prompt
            episode["error_message"] = str(exc)
            self.prompt_store.save_episode(series_id, episode_number, episode)
            logger.error(
                "SeedMaker task submission failed for series_id=%s episode=%s: %s",
                series_id,
                episode_number,
                exc,
            )
            raise RuntimeError(f"Episode {episode_number} SeedMaker submission failed") from exc

        episode["status"] = "processing"
        episode["script"] = script_payload
        episode["prompt"] = seedmaker_prompt
        episode["original_quality_score"] = script_payload.get("original_quality_score")
        episode["final_quality_score"] = script_payload.get("final_quality_score")
        episode["quality_check"] = script_payload.get("quality_check")
        episode["task_id"] = task_id
        episode["submitted_at"] = utc_now()
        self.prompt_store.save_episode(series_id, episode_number, episode)
        logger.info(
            "Episode submitted to SeedMaker series_id=%s episode=%s task_id=%s",
            series_id,
            episode_number,
            task_id,
        )
        return episode

    async def _wait_for_episode_video(
        self,
        series_id: str,
        episode: dict[str, Any],
    ) -> dict[str, Any]:
        task_id = self._require_string(episode.get("task_id"), "task_id")
        episode_number = int(episode["episode_number"])
        started_at = asyncio.get_running_loop().time()

        while True:
            elapsed_seconds = asyncio.get_running_loop().time() - started_at
            if elapsed_seconds >= self.video_generation_timeout_seconds:
                episode["status"] = "generation_timeout"
                episode["error_message"] = (
                    "SeedMaker generation timed out after "
                    f"{self.video_generation_timeout_seconds // 60} minutes"
                )
                self.prompt_store.save_episode(series_id, episode_number, episode)
                logger.error(
                    "Episode generation timed out series_id=%s episode=%s task_id=%s",
                    series_id,
                    episode_number,
                    task_id,
                )
                raise RuntimeError(
                    f"Episode {episode_number} timed out while waiting for SeedMaker video"
                )

            try:
                task_data = await self.seedmaker.poll_task_status(task_id)
            except SeedMakerRetryableError as exc:
                episode["status"] = "processing"
                episode["error_message"] = str(exc)
                episode["last_poll_error"] = str(exc)
                episode["last_polled_at"] = utc_now()
                self.prompt_store.save_episode(series_id, episode_number, episode)
                logger.warning(
                    "SeedMaker polling failed retryably series_id=%s episode=%s task_id=%s error=%s",
                    series_id,
                    episode_number,
                    task_id,
                    exc,
                )
                await asyncio.sleep(self.poll_interval_seconds)
                continue

            status = self._normalize_status(task_data)
            logger.info(
                "SeedMaker polling update series_id=%s episode=%s task_id=%s status=%s",
                series_id,
                episode_number,
                task_id,
                status,
            )

            if status in TERMINAL_SUCCESS_STATUSES:
                video_url = self._extract_video_url(task_data)
                if not video_url:
                    episode["status"] = "failed"
                    episode["error_message"] = "SeedMaker task completed without a video URL"
                    self.prompt_store.save_episode(series_id, episode_number, episode)
                    raise RuntimeError(
                        f"Episode {episode_number} failed: {episode['error_message']}"
                    )

                episode["status"] = "completed"
                episode["video_url"] = video_url
                episode["error_message"] = None
                episode["completed_at"] = utc_now()
                self.prompt_store.save_episode(series_id, episode_number, episode)
                logger.info(
                    "Episode video URL received series_id=%s episode=%s task_id=%s",
                    series_id,
                    episode_number,
                    task_id,
                )
                return episode

            if status in TERMINAL_FAILURE_STATUSES:
                error_message = self._string_or_none(
                    task_data.get("errorMessage") or task_data.get("error_message")
                )
                episode["status"] = "failed"
                episode["error_message"] = error_message or "SeedMaker task failed"
                self.prompt_store.save_episode(series_id, episode_number, episode)
                logger.error(
                    "SeedMaker episode failed series_id=%s episode=%s task_id=%s error=%s",
                    series_id,
                    episode_number,
                    task_id,
                    episode["error_message"],
                )
                raise RuntimeError(
                    f"Episode {episode_number} failed: {episode['error_message']}"
                )

            episode["status"] = "processing"
            episode["last_seedmaker_status"] = status
            episode["last_polled_at"] = utc_now()
            self.prompt_store.save_episode(series_id, episode_number, episode)
            await asyncio.sleep(self.poll_interval_seconds)

    def _mark_series_failed(self, series_id: str, error_message: str) -> None:
        series = self.prompt_store.load_series(series_id)
        if series is None:
            return

        series["status"] = "failed"
        series["status_detail"] = error_message
        series["error_message"] = error_message
        series["error"] = error_message
        self.prompt_store.save_series(series_id, series)

    def _format_exception(self, exc: Exception) -> str:
        message = str(exc).strip()
        if message:
            return message

        return exc.__class__.__name__

    def _advance_continuity(
        self,
        *,
        continuity_state: dict[str, Any],
        episode: dict[str, Any],
    ) -> dict[str, Any]:
        script = self._require_dict(episode.get("script"), "script")
        history = continuity_state.get("episode_history")
        if not isinstance(history, list):
            history = []

        history.append(
            {
                "episode_number": episode.get("episode_number"),
                "summary": script.get("script_summary") or script.get("episode_summary"),
                "continuity_notes": script.get("continuity_notes"),
                "continuity_passport": script.get("continuity_passport"),
                "educational_reveal": script.get("educational_reveal"),
                "scene_script": script.get("scene_script"),
                "video_url": episode.get("video_url"),
            }
        )
        continuity_state["episode_history"] = history
        continuity_state["latest_notes"] = script.get("continuity_notes", "")
        if isinstance(script.get("continuity_passport"), dict):
            continuity_state["latest_continuity_passport"] = script["continuity_passport"]
        return continuity_state

    def _build_series_continuity_summary(self, series_plan: dict[str, Any]) -> str:
        pieces = [
            self._string_or_none(series_plan.get("main_character_or_visual_anchor")),
            self._string_or_none(series_plan.get("recurring_visual_motif")),
            self._string_or_none(series_plan.get("visual_bible")),
        ]
        return " | ".join(piece for piece in pieces if piece)

    def _episode_plans_by_number(self, series_plan: dict[str, Any]) -> dict[int, dict[str, Any]]:
        episode_plans = series_plan.get("episode_plans")
        if not isinstance(episode_plans, list):
            episode_plans = series_plan.get("episodes")
        if not isinstance(episode_plans, list):
            raise ValueError("Series plan is missing episodes")

        mapped = {}
        for episode_plan in episode_plans:
            if not isinstance(episode_plan, dict):
                raise ValueError("Episode plan is not an object")
            episode_number = int(episode_plan.get("episode_number") or 0)
            mapped[episode_number] = episode_plan

        episode_count = int(series_plan.get("episode_count") or len(episode_plans))
        missing_episode_numbers = [
            episode_number
            for episode_number in range(1, episode_count + 1)
            if episode_number not in mapped
        ]
        if missing_episode_numbers:
            raise ValueError(
                "Series plan is missing episode plans for "
                + ", ".join(str(number) for number in missing_episode_numbers)
            )

        return mapped

    def _extract_video_url(self, task_data: dict[str, Any]) -> str | None:
        signed_video_url = self._string_or_none(task_data.get("videoUrl"))
        if signed_video_url:
            return signed_video_url

        persisted_video_url = self._string_or_none(task_data.get("persistedVideoUrl"))
        if persisted_video_url:
            return self.seedmaker.resolve_asset_url(persisted_video_url)

        return None

    def _normalize_status(self, task_data: dict[str, Any]) -> str:
        raw_status = task_data.get("status") or task_data.get("state")
        if not isinstance(raw_status, str):
            return "processing"

        return raw_status.strip().lower()

    def _script_from_episode(self, episode: dict[str, Any]) -> str | None:
        script = episode.get("script")
        if not isinstance(script, dict):
            return None

        scene_script = script.get("scene_script")
        continuity_notes = self._string_or_none(script.get("continuity_notes"))
        continuity_passport = script.get("continuity_passport")
        seedmaker_prompt = self._string_or_none(script.get("seedmaker_prompt"))

        if isinstance(scene_script, dict):
            passport_text = (
                json.dumps(continuity_passport, ensure_ascii=False)
                if isinstance(continuity_passport, dict)
                else "not available"
            )
            return (
                f"Scene script JSON:\n{json.dumps(scene_script, ensure_ascii=False)}\n\n"
                f"Continuity notes: {continuity_notes or 'not available'}\n\n"
                f"Continuity passport JSON: {passport_text}\n\n"
                f"SeedMaker prompt: {seedmaker_prompt or 'not available'}"
            )

        return seedmaker_prompt

    def _require_dict(self, value: Any, name: str) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError(f"{name} is not a JSON object")

        return value

    def _require_string(self, value: Any, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} is missing")

        return value.strip()

    def _string_or_none(self, value: Any) -> str | None:
        if isinstance(value, str) and value.strip():
            return value.strip()

        return None
