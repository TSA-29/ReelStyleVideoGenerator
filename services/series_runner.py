from __future__ import annotations

import asyncio
import json
import logging
import os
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
VALID_EPISODE_DURATIONS_SECONDS = {15, 30, 45, 60}
MAX_TOTAL_SEGMENTS = 20
MAX_SEEDMAKER_SEGMENT_DURATION_SECONDS = 15.0
DEFAULT_GEMINI_PLANNING_TIMEOUT_SECONDS = 360
DEFAULT_SEGMENT_PROMPT_TIMEOUT_SECONDS = 360
DEFAULT_VIDEO_GENERATION_TIMEOUT_SECONDS = 24 * 60 * 60


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_series_id() -> str:
    return uuid.uuid4().hex


def positive_float_from_env(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default

    try:
        value = float(raw_value)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using %s", name, raw_value, default)
        return default

    if value <= 0:
        logger.warning("Ignoring non-positive %s=%r; using %s", name, raw_value, default)
        return default

    return value


class SeriesRunner:
    def __init__(
        self,
        *,
        gemini: GeminiService,
        seedmaker: SeedMakerService,
        prompt_store: PromptStore,
        poll_interval_seconds: int = 15,
        planning_timeout_seconds: float | None = None,
        segment_prompt_timeout_seconds: float | None = None,
        video_generation_timeout_seconds: float | None = None,
    ) -> None:
        self.gemini = gemini
        self.seedmaker = seedmaker
        self.prompt_store = prompt_store
        self.poll_interval_seconds = poll_interval_seconds
        self.planning_timeout_seconds = (
            planning_timeout_seconds
            if planning_timeout_seconds is not None
            else positive_float_from_env(
                "SERIES_PLANNING_TIMEOUT_SECONDS",
                DEFAULT_GEMINI_PLANNING_TIMEOUT_SECONDS,
            )
        )
        self.segment_prompt_timeout_seconds = (
            segment_prompt_timeout_seconds
            if segment_prompt_timeout_seconds is not None
            else positive_float_from_env(
                "SERIES_SEGMENT_PROMPT_TIMEOUT_SECONDS",
                DEFAULT_SEGMENT_PROMPT_TIMEOUT_SECONDS,
            )
        )
        self.video_generation_timeout_seconds = (
            video_generation_timeout_seconds
            if video_generation_timeout_seconds is not None
            else positive_float_from_env(
                "SERIES_VIDEO_GENERATION_TIMEOUT_SECONDS",
                DEFAULT_VIDEO_GENERATION_TIMEOUT_SECONDS,
            )
        )

    async def create_series(
        self,
        topic: str,
        episode_count: int,
        *,
        episode_duration_seconds: int = 15,
        optional_style_direction: str = "",
        visual_mode: str = "auto",
        style_intensity: str | None = None,
        audience_level: str | None = None,
        language: str = "Chinese",
        mode: str = "educational_microdrama",
    ) -> dict[str, Any]:
        if episode_count < 1 or episode_count > MAX_EPISODE_COUNT:
            raise ValueError(f"episode_count must be between 1 and {MAX_EPISODE_COUNT}")
        if episode_duration_seconds not in VALID_EPISODE_DURATIONS_SECONDS:
            raise ValueError("episode_duration_seconds must be one of 15, 30, 45, or 60")

        segments_per_episode = episode_duration_seconds // 15
        total_segments = episode_count * segments_per_episode
        if total_segments > MAX_TOTAL_SEGMENTS:
            raise ValueError(f"total_segments must not exceed {MAX_TOTAL_SEGMENTS}")

        series_id = new_series_id()
        now = utc_now()
        record = {
            "series_id": series_id,
            "topic": topic,
            "episode_count": episode_count,
            "episode_duration_seconds": episode_duration_seconds,
            "segments_per_episode": segments_per_episode,
            "total_segments": total_segments,
            "completed_segments": 0,
            "completed_episodes": 0,
            "total_episodes": episode_count,
            "optional_style_direction": optional_style_direction or "",
            "visual_mode": visual_mode or "auto",
            "style_intensity": style_intensity or "balanced",
            "audience_level": audience_level or "beginner",
            "language": language,
            "mode": mode,
            "status": "queued",
            "status_detail": "Queued for series planning.",
            "current_episode": None,
            "current_segment": None,
            "current_global_segment": None,
            "series_plan": None,
            "episodes": self._build_queued_episodes(
                series_id=series_id,
                episode_count=episode_count,
                episode_duration_seconds=episode_duration_seconds,
                segments_per_episode=segments_per_episode,
            ),
            "continuity_state": {
                "series_continuity": "",
                "episode_history": [],
                "segment_history": [],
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
            series = self._load_series_or_raise(series_id)

            episode_count = int(series["episode_count"])
            episode_duration_seconds = int(series.get("episode_duration_seconds") or 15)
            segments_per_episode = int(series.get("segments_per_episode") or 1)
            total_segments = int(series.get("total_segments") or episode_count * segments_per_episode)

            series["status"] = "planning"
            series["status_detail"] = "Building the series arc, segment map, and continuity bible."
            series["error_message"] = None
            self._save_series(series)

            series_plan = await asyncio.wait_for(
                self.gemini.generate_series_plan(
                    topic=self._require_string(series.get("topic"), "topic"),
                    episode_count=episode_count,
                    episode_duration_seconds=episode_duration_seconds,
                    segments_per_episode=segments_per_episode,
                    optional_style_direction=self._string_or_none(
                        series.get("optional_style_direction")
                    )
                    or "",
                    visual_mode=self._string_or_none(series.get("visual_mode")) or "auto",
                    audience_level=self._string_or_none(series.get("audience_level")),
                    style_intensity=self._string_or_none(series.get("style_intensity")),
                    language=self._string_or_none(series.get("language")) or "Chinese",
                ),
                timeout=self.planning_timeout_seconds,
            )

            continuity_state = {
                "series_continuity": self._build_series_continuity_summary(series_plan),
                "episode_history": [],
                "segment_history": [],
                "latest_notes": "",
                "latest_continuity_passport": None,
                "continuity_rules": series_plan.get("continuity_rules", []),
            }
            episodes = self._build_episodes_from_plan(
                series_id=series_id,
                series_plan=series_plan,
                episode_count=episode_count,
                episode_duration_seconds=episode_duration_seconds,
                segments_per_episode=segments_per_episode,
            )
            series["series_plan"] = series_plan
            series["episodes"] = episodes
            series["continuity_state"] = continuity_state
            series["current_episode"] = 1
            series["current_segment"] = 1
            series["current_global_segment"] = 1
            series["status_detail"] = "Series plan ready. Starting Episode 1 Segment 1."
            self._recount_progress(series)
            self._save_series(series)

            previous_segment_script = None
            previous_video_url = None

            for episode_index, episode in enumerate(series["episodes"]):
                episode_number = int(episode["episode_number"])
                episode["status"] = "planning"
                self.prompt_store.save_episode(series_id, episode_number, episode)
                self._save_series(series)

                for segment in episode["segments"]:
                    segment = await self._generate_and_complete_segment(
                        series=series,
                        series_plan=series_plan,
                        episode=episode,
                        segment=segment,
                        continuity_state=continuity_state,
                        previous_segment_script=previous_segment_script,
                        previous_video_url=previous_video_url,
                    )

                    previous_segment_script = self._script_from_segment(segment)
                    previous_video_url = self._string_or_none(segment.get("output_video_url"))
                    continuity_state = self._advance_continuity(
                        continuity_state=continuity_state,
                        episode=episode,
                        segment=segment,
                    )
                    series["continuity_state"] = continuity_state
                    self._recount_progress(series)
                    self._save_series(series)

                episode["status"] = self._episode_status_from_segments(episode)
                if episode["status"] == "completed":
                    episode["completed_at"] = utc_now()
                series["status_detail"] = (
                    f"Episode {episode_number} complete. "
                    f"{'Preparing the next episode.' if episode_index + 1 < len(series['episodes']) else 'Finalizing series.'}"
                )
                self.prompt_store.save_episode(series_id, episode_number, episode)
                self._recount_progress(series)
                self._save_series(series)

            series["status"] = "completed"
            series["status_detail"] = "All episodes and segments completed."
            series["current_episode"] = episode_count
            series["current_segment"] = segments_per_episode
            series["current_global_segment"] = total_segments
            series["continuity_state"] = continuity_state
            series["error_message"] = None
            self._recount_progress(series)
            self._save_series(series)
        except asyncio.TimeoutError:
            timeout_message = (
                "Series planning timed out after "
                f"{self.planning_timeout_seconds:g} seconds. "
                "Increase SERIES_PLANNING_TIMEOUT_SECONDS or try a smaller series."
            )
            logger.exception(
                "Series planning timed out for series_id=%s after %s seconds",
                series_id,
                self.planning_timeout_seconds,
            )
            self._mark_series_failed(series_id, timeout_message)
        except Exception as exc:
            logger.exception("Series generation failed for series_id=%s", series_id)
            self._mark_series_failed(series_id, self._format_exception(exc))

    async def _generate_and_complete_segment(
        self,
        *,
        series: dict[str, Any],
        series_plan: dict[str, Any],
        episode: dict[str, Any],
        segment: dict[str, Any],
        continuity_state: dict[str, Any],
        previous_segment_script: str | None,
        previous_video_url: str | None,
    ) -> dict[str, Any]:
        series_id = self._require_string(series.get("series_id"), "series_id")
        episode_number = int(segment["episode_number"])
        segment_number = int(segment["segment_number"])
        global_segment_number = int(segment["global_segment_number"])

        series["status"] = "generating_prompt"
        series["status_detail"] = (
            f"Scripting Episode {episode_number} Segment {segment_number} "
            f"({global_segment_number}/{series['total_segments']})."
        )
        series["current_episode"] = episode_number
        series["current_segment"] = segment_number
        series["current_global_segment"] = global_segment_number
        episode["status"] = "generating_prompt"
        segment["status"] = "generating_prompt"
        segment["previous_segment_script"] = previous_segment_script
        segment["previous_video_url"] = previous_video_url
        segment["updated_at"] = utc_now()
        self._persist_segment_state(series, episode, segment)

        try:
            script_payload = await asyncio.wait_for(
                self.gemini.generate_segment_prompt(
                    series_plan=series_plan,
                    episode_plan=episode.get("episode_plan") or {},
                    segment_plan=segment.get("segment_plan") or {},
                    episode_number=episode_number,
                    segment_number=segment_number,
                    global_segment_number=global_segment_number,
                    segment_count_in_episode=int(series.get("segments_per_episode") or 1),
                    continuity_state=continuity_state,
                    previous_segment_script=previous_segment_script,
                    previous_segment_video_url=previous_video_url,
                ),
                timeout=self.segment_prompt_timeout_seconds,
            )
        except asyncio.TimeoutError as exc:
            timeout_message = (
                f"Episode {episode_number} Segment {segment_number} prompt generation timed out "
                f"after {self.segment_prompt_timeout_seconds:g} seconds. "
                "Increase SERIES_SEGMENT_PROMPT_TIMEOUT_SECONDS or try a smaller series."
            )
            self._mark_segment_failed(series, episode, segment, "prompt_timeout", timeout_message)
            raise RuntimeError(timeout_message) from exc
        seedmaker_prompt = self._require_string(
            script_payload.get("seedmaker_prompt"),
            "seedmaker_prompt",
        )
        segment["scene_script"] = script_payload
        segment["seedmaker_prompt"] = seedmaker_prompt
        segment["quality_check"] = script_payload.get("quality_check")
        segment["continuity_passport"] = script_payload.get("continuity_passport")

        try:
            segment["status"] = "submitted"
            self._persist_segment_state(series, episode, segment)
            task_id = await self.seedmaker.create_video_task(
                seedmaker_prompt,
                reference_video_url=previous_video_url,
            )
        except SeedMakerSubmitTimeout as exc:
            self._mark_segment_failed(series, episode, segment, "submit_timeout", str(exc))
            raise RuntimeError(
                f"Episode {episode_number} Segment {segment_number} SeedMaker submission timed out"
            ) from exc
        except (SeedMakerBadRequestError, SeedMakerAuthError) as exc:
            self._mark_segment_failed(series, episode, segment, "failed", str(exc))
            raise RuntimeError(
                f"Episode {episode_number} Segment {segment_number} SeedMaker submission failed"
            ) from exc
        except SeedMakerRetryableError as exc:
            self._mark_segment_failed(series, episode, segment, "submit_retry_exhausted", str(exc))
            raise RuntimeError(
                f"Episode {episode_number} Segment {segment_number} SeedMaker submission failed after retries"
            ) from exc
        except SeedMakerError as exc:
            self._mark_segment_failed(series, episode, segment, "failed", str(exc))
            raise RuntimeError(
                f"Episode {episode_number} Segment {segment_number} SeedMaker submission failed"
            ) from exc

        segment["seedmaker_task_id"] = task_id
        segment["status"] = "processing"
        segment["submitted_at"] = utc_now()
        series["status"] = "processing"
        series["status_detail"] = (
            f"Episode {episode_number} Segment {segment_number} submitted to SeedMaker. "
            "Polling for generated video."
        )
        self._persist_segment_state(series, episode, segment)
        return await self._wait_for_segment_video(series, episode, segment)

    async def _wait_for_segment_video(
        self,
        series: dict[str, Any],
        episode: dict[str, Any],
        segment: dict[str, Any],
    ) -> dict[str, Any]:
        task_id = self._require_string(segment.get("seedmaker_task_id"), "seedmaker_task_id")
        episode_number = int(segment["episode_number"])
        segment_number = int(segment["segment_number"])
        started_at = asyncio.get_running_loop().time()

        while True:
            elapsed_seconds = asyncio.get_running_loop().time() - started_at
            if elapsed_seconds >= self.video_generation_timeout_seconds:
                self._mark_segment_failed(
                    series,
                    episode,
                    segment,
                    "generation_timeout",
                    "SeedMaker generation timed out after "
                    f"{self.video_generation_timeout_seconds // 60} minutes",
                )
                raise RuntimeError(
                    f"Episode {episode_number} Segment {segment_number} timed out while waiting for SeedMaker video"
                )

            try:
                task_data = await self.seedmaker.poll_task_status(task_id)
            except SeedMakerRetryableError as exc:
                segment["status"] = "processing"
                segment["error"] = None
                segment["last_poll_error"] = str(exc)
                segment["last_polled_at"] = utc_now()
                self._persist_segment_state(series, episode, segment)
                await asyncio.sleep(self.poll_interval_seconds)
                continue

            status = self._normalize_status(task_data)
            logger.info(
                "SeedMaker polling update series_id=%s episode=%s segment=%s task_id=%s status=%s",
                series.get("series_id"),
                episode_number,
                segment_number,
                task_id,
                status,
            )

            if status in TERMINAL_SUCCESS_STATUSES:
                video_url = self._extract_video_url(task_data)
                if not video_url:
                    self._mark_segment_failed(
                        series,
                        episode,
                        segment,
                        "failed",
                        "SeedMaker task completed without a video URL",
                    )
                    raise RuntimeError(
                        f"Episode {episode_number} Segment {segment_number} failed: missing video URL"
                    )

                duration_seconds, duration_check_status, duration_error = (
                    await self._measure_video_duration_seconds(task_data, video_url)
                )
                if duration_seconds is None:
                    error_message = (
                        "Could not prove generated video duration is within the strict "
                        f"{MAX_SEEDMAKER_SEGMENT_DURATION_SECONDS:.5f}s limit"
                    )
                    if duration_error:
                        error_message = f"{error_message}: {duration_error}"
                    segment["duration_check_status"] = "failed"
                    segment["duration_error"] = error_message
                    segment["rejected_video_url"] = video_url
                    segment["output_video_url"] = None
                    segment["video_url"] = None
                    self._mark_segment_failed(
                        series,
                        episode,
                        segment,
                        "duration_check_failed",
                        error_message,
                    )
                    raise RuntimeError(
                        f"Episode {episode_number} Segment {segment_number} failed: {error_message}"
                    )

                segment["output_duration_seconds"] = duration_seconds
                if duration_seconds > MAX_SEEDMAKER_SEGMENT_DURATION_SECONDS:
                    error_message = (
                        f"invalid output duration ({duration_seconds:.5f}s), exceeds "
                        f"{MAX_SEEDMAKER_SEGMENT_DURATION_SECONDS:.5f}s"
                    )
                    segment["duration_check_status"] = "failed"
                    segment["duration_error"] = error_message
                    segment["rejected_video_url"] = video_url
                    segment["output_video_url"] = None
                    segment["video_url"] = None
                    self._mark_segment_failed(
                        series,
                        episode,
                        segment,
                        "duration_exceeded",
                        error_message,
                    )
                    raise RuntimeError(
                        f"Episode {episode_number} Segment {segment_number} failed: {error_message}"
                    )

                segment["status"] = "completed"
                segment["output_video_url"] = video_url
                segment["video_url"] = video_url
                segment["duration_check_status"] = duration_check_status
                segment["duration_error"] = None
                segment["rejected_video_url"] = None
                segment["error"] = None
                segment["completed_at"] = utc_now()
                self._persist_segment_state(series, episode, segment)
                return segment

            if status in TERMINAL_FAILURE_STATUSES:
                error_message = self._string_or_none(
                    task_data.get("errorMessage") or task_data.get("error_message")
                )
                self._mark_segment_failed(
                    series,
                    episode,
                    segment,
                    "failed",
                    error_message or "SeedMaker task failed",
                )
                raise RuntimeError(
                    f"Episode {episode_number} Segment {segment_number} failed: {segment['error']}"
                )

            segment["status"] = "processing"
            segment["last_seedmaker_status"] = status
            segment["last_polled_at"] = utc_now()
            self._persist_segment_state(series, episode, segment)
            await asyncio.sleep(self.poll_interval_seconds)

    def _build_queued_episodes(
        self,
        *,
        series_id: str,
        episode_count: int,
        episode_duration_seconds: int,
        segments_per_episode: int,
    ) -> list[dict[str, Any]]:
        episodes = []
        for episode_number in range(1, episode_count + 1):
            segments = []
            for segment_number in range(1, segments_per_episode + 1):
                global_segment_number = (episode_number - 1) * segments_per_episode + segment_number
                segments.append(
                    {
                        "series_id": series_id,
                        "episode_number": episode_number,
                        "segment_number": segment_number,
                        "global_segment_number": global_segment_number,
                        "status": "queued",
                        "segment_plan": {
                            "episode_number": episode_number,
                            "segment_number": segment_number,
                            "global_segment_number": global_segment_number,
                            "time_range_in_episode": self._segment_time_range(segment_number),
                        },
                        "scene_script": None,
                        "seedmaker_prompt": None,
                        "seedmaker_task_id": None,
                        "previous_video_url": None,
                        "output_video_url": None,
                        "output_duration_seconds": None,
                        "duration_check_status": None,
                        "duration_error": None,
                        "rejected_video_url": None,
                        "continuity_passport": None,
                        "quality_check": None,
                        "error": None,
                    }
                )

            episodes.append(
                {
                    "series_id": series_id,
                    "episode_number": episode_number,
                    "episode_title": f"Episode {episode_number}",
                    "episode_duration_seconds": episode_duration_seconds,
                    "segment_count": segments_per_episode,
                    "status": "queued",
                    "episode_plan": {},
                    "segments": segments,
                    "created_at": utc_now(),
                }
            )
        return episodes

    def _build_episodes_from_plan(
        self,
        *,
        series_id: str,
        series_plan: dict[str, Any],
        episode_count: int,
        episode_duration_seconds: int,
        segments_per_episode: int,
    ) -> list[dict[str, Any]]:
        plan_by_number = self._episode_plans_by_number(series_plan)
        episodes = []
        for episode_number in range(1, episode_count + 1):
            episode_plan = plan_by_number[episode_number]
            planned_segments = episode_plan.get("segments")
            if not isinstance(planned_segments, list):
                planned_segments = []

            segments = []
            for segment_number in range(1, segments_per_episode + 1):
                global_segment_number = (episode_number - 1) * segments_per_episode + segment_number
                segment_plan = self._segment_plan_by_number(
                    planned_segments,
                    episode_number=episode_number,
                    segment_number=segment_number,
                    global_segment_number=global_segment_number,
                )
                segments.append(
                    {
                        "series_id": series_id,
                        "episode_number": episode_number,
                        "segment_number": segment_number,
                        "global_segment_number": global_segment_number,
                        "status": "queued",
                        "segment_plan": segment_plan,
                        "scene_script": None,
                        "seedmaker_prompt": None,
                        "seedmaker_task_id": None,
                        "previous_segment_script": None,
                        "previous_video_url": None,
                        "output_video_url": None,
                        "output_duration_seconds": None,
                        "duration_check_status": None,
                        "duration_error": None,
                        "rejected_video_url": None,
                        "continuity_passport": None,
                        "quality_check": None,
                        "error": None,
                        "created_at": utc_now(),
                    }
                )

            episodes.append(
                {
                    "series_id": series_id,
                    "episode_number": episode_number,
                    "episode_title": episode_plan.get("episode_title") or f"Episode {episode_number}",
                    "episode_duration_seconds": episode_duration_seconds,
                    "segment_count": segments_per_episode,
                    "episode_learning_goal": episode_plan.get("episode_learning_goal")
                    or episode_plan.get("learning_goal")
                    or "",
                    "episode_emotional_goal": episode_plan.get("episode_emotional_goal")
                    or episode_plan.get("emotional_goal")
                    or "",
                    "episode_arc": episode_plan.get("episode_arc")
                    or episode_plan.get("script_summary")
                    or "",
                    "status": "queued",
                    "episode_plan": episode_plan,
                    "segments": segments,
                    "created_at": utc_now(),
                }
            )
        return episodes

    def _segment_plan_by_number(
        self,
        planned_segments: list[Any],
        *,
        episode_number: int,
        segment_number: int,
        global_segment_number: int,
    ) -> dict[str, Any]:
        for raw_segment in planned_segments:
            if not isinstance(raw_segment, dict):
                continue
            if int(raw_segment.get("segment_number") or 0) == segment_number:
                return {
                    **raw_segment,
                    "episode_number": episode_number,
                    "segment_number": segment_number,
                    "global_segment_number": global_segment_number,
                    "time_range_in_episode": raw_segment.get("time_range_in_episode")
                    or self._segment_time_range(segment_number),
                }

        return {
            "episode_number": episode_number,
            "segment_number": segment_number,
            "global_segment_number": global_segment_number,
            "segment_role": "续集段落" if global_segment_number > 1 else "开场段落",
            "time_range_in_episode": self._segment_time_range(segment_number),
            "learning_micro_goal": "承接本集学习目标，完成一个15秒可见知识推进。",
            "dramatic_function": "用冲突、误解、证据和中文金句推进剧情。",
            "opening_state": "承接上一段最终状态。" if global_segment_number > 1 else "建立世界、角色和第一冲突。",
            "ending_state": "留下下一段可继承的视觉状态。",
            "continuity_bridge_to_next_segment": "下一段直接承接最后一帧，不重新开场。",
        }

    def _segment_time_range(self, segment_number: int) -> str:
        start = (segment_number - 1) * 15
        end = segment_number * 15
        return f"{start}-{end}秒"

    def _persist_segment_state(
        self,
        series: dict[str, Any],
        episode: dict[str, Any],
        segment: dict[str, Any],
    ) -> None:
        episode["status"] = self._episode_status_from_segments(episode)
        self._recount_progress(series)
        series_id = self._require_string(series.get("series_id"), "series_id")
        episode_number = int(episode["episode_number"])
        segment_number = int(segment["segment_number"])
        self.prompt_store.save_segment(series_id, episode_number, segment_number, segment)
        self.prompt_store.save_episode(series_id, episode_number, episode)
        self._save_series(series)

    def _mark_segment_failed(
        self,
        series: dict[str, Any],
        episode: dict[str, Any],
        segment: dict[str, Any],
        status: str,
        error_message: str,
    ) -> None:
        segment["status"] = status
        segment["error"] = error_message
        segment["error_message"] = error_message
        episode["error"] = error_message
        episode["error_message"] = error_message
        self._persist_segment_state(series, episode, segment)

    def _mark_series_failed(self, series_id: str, error_message: str) -> None:
        series = self.prompt_store.load_series(series_id)
        if series is None:
            return

        series["status"] = "failed"
        series["status_detail"] = error_message
        series["error_message"] = error_message
        series["error"] = error_message
        self._recount_progress(series)
        self.prompt_store.save_series(series_id, series)

    def _format_exception(self, exc: Exception) -> str:
        message = str(exc).strip()
        return message or exc.__class__.__name__

    def _advance_continuity(
        self,
        *,
        continuity_state: dict[str, Any],
        episode: dict[str, Any],
        segment: dict[str, Any],
    ) -> dict[str, Any]:
        script = segment.get("scene_script")
        if not isinstance(script, dict):
            script = {}

        segment_history = continuity_state.get("segment_history")
        if not isinstance(segment_history, list):
            segment_history = []
        segment_history.append(
            {
                "episode_number": segment.get("episode_number"),
                "segment_number": segment.get("segment_number"),
                "global_segment_number": segment.get("global_segment_number"),
                "summary": script.get("script_summary") or script.get("episode_summary"),
                "continuity_notes": script.get("continuity_notes"),
                "continuity_passport": script.get("continuity_passport"),
                "educational_reveal": script.get("educational_reveal"),
                "scene_script": script.get("scene_script"),
                "video_url": segment.get("output_video_url"),
            }
        )
        continuity_state["segment_history"] = segment_history

        if self._episode_status_from_segments(episode) == "completed":
            episode_history = continuity_state.get("episode_history")
            if not isinstance(episode_history, list):
                episode_history = []
            episode_history.append(
                {
                    "episode_number": episode.get("episode_number"),
                    "episode_title": episode.get("episode_title"),
                    "segment_count": episode.get("segment_count"),
                    "final_video_url": segment.get("output_video_url"),
                    "final_continuity_passport": script.get("continuity_passport"),
                }
            )
            continuity_state["episode_history"] = episode_history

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
        format_strategy = series_plan.get("format_strategy")
        if isinstance(format_strategy, dict):
            pieces.append(self._string_or_none(format_strategy.get("what_to_preserve_across_segments")))
        return " | ".join(piece for piece in pieces if piece)

    def _episode_plans_by_number(self, series_plan: dict[str, Any]) -> dict[int, dict[str, Any]]:
        episode_plans = series_plan.get("episodes")
        if not isinstance(episode_plans, list):
            episode_plans = series_plan.get("episode_plans")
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

    def _episode_status_from_segments(self, episode: dict[str, Any]) -> str:
        segments = episode.get("segments")
        if not isinstance(segments, list) or not segments:
            return episode.get("status") or "queued"
        statuses = [
            segment.get("status")
            for segment in segments
            if isinstance(segment, dict)
        ]
        if statuses and all(status == "completed" for status in statuses):
            return "completed"
        if any(
            status
            in {
                "failed",
                "prompt_timeout",
                "submit_timeout",
                "submit_retry_exhausted",
                "generation_timeout",
                "duration_exceeded",
                "duration_check_failed",
            }
            for status in statuses
        ):
            return "failed"
        active_order = ["processing", "submitted", "generating_prompt", "planning"]
        for status in active_order:
            if status in statuses:
                return status
        return "queued"

    def _recount_progress(self, series: dict[str, Any]) -> None:
        episodes = series.get("episodes")
        if not isinstance(episodes, list):
            return
        completed_segments = 0
        completed_episodes = 0
        for episode in episodes:
            if not isinstance(episode, dict):
                continue
            if self._episode_status_from_segments(episode) == "completed":
                completed_episodes += 1
            segments = episode.get("segments")
            if isinstance(segments, list):
                completed_segments += sum(
                    1
                    for segment in segments
                    if isinstance(segment, dict) and segment.get("status") == "completed"
                )
        series["completed_segments"] = completed_segments
        series["completed_episodes"] = completed_episodes
        series["total_episodes"] = int(series.get("episode_count") or len(episodes))
        if "total_segments" not in series:
            series["total_segments"] = sum(
                len(episode.get("segments") or [])
                for episode in episodes
                if isinstance(episode, dict)
            )

    def _extract_video_url(self, task_data: dict[str, Any]) -> str | None:
        signed_video_url = self._string_or_none(task_data.get("videoUrl"))
        if signed_video_url:
            return signed_video_url
        persisted_video_url = self._string_or_none(task_data.get("persistedVideoUrl"))
        if persisted_video_url:
            return self.seedmaker.resolve_asset_url(persisted_video_url)
        return None

    async def _measure_video_duration_seconds(
        self,
        task_data: dict[str, Any],
        video_url: str,
    ) -> tuple[float | None, str, str | None]:
        metadata_duration = self._extract_video_duration_seconds(task_data)
        if metadata_duration is not None:
            return metadata_duration, "passed_metadata", None

        try:
            probed_duration = await self.seedmaker.probe_video_duration_seconds(video_url)
        except Exception as exc:
            return None, "failed", str(exc)

        return probed_duration, "passed_probe", None

    def _extract_video_duration_seconds(self, value: Any) -> float | None:
        if not isinstance(value, dict):
            return None

        for key, raw_value in value.items():
            normalized_key = key.replace("_", "").replace("-", "").lower()
            if normalized_key in {
                "videoduration",
                "videodurationseconds",
                "outputduration",
                "outputdurationseconds",
                "actualduration",
                "actualdurationseconds",
                "durationseconds",
            }:
                duration = self._coerce_duration_seconds(raw_value)
                if duration is not None:
                    return duration
            if normalized_key in {
                "videodurationms",
                "outputdurationms",
                "actualdurationms",
                "durationms",
            }:
                duration = self._coerce_duration_seconds(raw_value, milliseconds=True)
                if duration is not None:
                    return duration
            if isinstance(raw_value, dict):
                duration = self._extract_video_duration_seconds(raw_value)
                if duration is not None:
                    return duration

        return None

    def _coerce_duration_seconds(self, value: Any, *, milliseconds: bool = False) -> float | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            duration = float(value)
        elif isinstance(value, str):
            normalized = value.strip().lower().removesuffix("seconds").removesuffix("second")
            normalized = normalized.removesuffix("secs").removesuffix("sec").removesuffix("s")
            try:
                duration = float(normalized.strip())
            except ValueError:
                return None
        else:
            return None

        if duration < 0:
            return None
        if milliseconds:
            duration = duration / 1000
        return duration

    def _normalize_status(self, task_data: dict[str, Any]) -> str:
        raw_status = task_data.get("status") or task_data.get("state")
        if not isinstance(raw_status, str):
            return "processing"
        return raw_status.strip().lower()

    def _script_from_segment(self, segment: dict[str, Any]) -> str | None:
        script = segment.get("scene_script")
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

    def _load_series_or_raise(self, series_id: str) -> dict[str, Any]:
        series = self.prompt_store.load_series(series_id)
        if series is None:
            raise ValueError(f"Series {series_id} does not exist")
        return series

    def _save_series(self, series: dict[str, Any]) -> None:
        self.prompt_store.save_series(self._require_string(series.get("series_id"), "series_id"), series)

    def _require_string(self, value: Any, name: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} is missing")
        return value.strip()

    def _string_or_none(self, value: Any) -> str | None:
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None
