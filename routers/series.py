from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Path
from pydantic import BaseModel, Field, root_validator, validator

from services.gemini import GeminiService
from services.prompt_store import PromptStore
from services.seedmaker import SeedMakerService
from services.series_runner import (
    MAX_EPISODE_COUNT,
    MAX_TOTAL_SEGMENTS,
    VALID_EPISODE_DURATIONS_SECONDS,
    SeriesRunner,
)


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/series", tags=["series"])

VisualMode = Literal[
    "auto",
    "realistic_microdrama",
    "animated_comic",
    "anthropomorphic_objects",
    "prop_experiment",
    "screenlife",
    "business_drama",
    "whiteboard_explainer",
    "whiteboard_comic",
]
AudienceLevel = Literal["beginner", "intermediate", "advanced"]
StyleIntensity = Literal["grounded", "balanced", "dramatic"]


class SegmentPlan(BaseModel):
    episode_number: int = Field(..., ge=1, le=MAX_EPISODE_COUNT)
    segment_number: int = Field(..., ge=1, le=4)
    global_segment_number: int = Field(..., ge=1, le=MAX_TOTAL_SEGMENTS)
    segment_role: str = ""
    time_range_in_episode: str = ""
    learning_micro_goal: str = ""
    dramatic_function: str = ""
    opening_state: str = ""
    ending_state: str = ""
    continuity_bridge_to_next_segment: str = ""

    class Config:
        extra = "ignore"


class EpisodePlan(BaseModel):
    episode_number: int = Field(..., ge=1, le=MAX_EPISODE_COUNT)
    episode_title: str = ""
    episode_duration_seconds: int = 15
    segment_count: int = 1
    episode_learning_goal: str = ""
    episode_emotional_goal: str = ""
    episode_arc: str = ""
    learning_goal: str = ""
    emotional_goal: str = ""
    dramatic_conflict: str = ""
    visual_hook: str = ""
    script_summary: str = ""
    ending_beat: str = ""
    continuity_bridge: str = ""
    cliffhanger_or_payoff: str = ""
    segments: list[SegmentPlan] = Field(default_factory=list)

    class Config:
        extra = "ignore"


class SeriesPlan(BaseModel):
    series_title: str = ""
    logline: str = ""
    topic: str = ""
    episode_count: int = Field(..., ge=1, le=MAX_EPISODE_COUNT)
    episode_duration_seconds: int = 15
    segments_per_episode: int = 1
    total_segments: int = 1
    optional_style_direction: str = ""
    visual_mode: str = "auto"
    audience_level: str = ""
    style_intensity: str = ""
    language: str = ""
    format_strategy: dict[str, Any] = Field(default_factory=dict)
    lesson_to_drama_plan: dict[str, Any] = Field(default_factory=dict)
    core_learning_outcome: str = ""
    main_character_or_visual_anchor: str = ""
    world: str = ""
    central_conflict: str = ""
    visual_bible: str = ""
    emotional_arc: str = ""
    recurring_visual_motif: str = ""
    continuity_rules: list[str] = Field(default_factory=list)
    episodes: list[EpisodePlan] = Field(default_factory=list)
    episode_plans: list[EpisodePlan] = Field(default_factory=list)

    class Config:
        extra = "ignore"


class ContinuityState(BaseModel):
    series_continuity: str = ""
    episode_history: list[dict[str, Any]] = Field(default_factory=list)
    segment_history: list[dict[str, Any]] = Field(default_factory=list)
    latest_notes: str = ""
    latest_continuity_passport: Optional[dict[str, Any]] = None
    continuity_rules: list[str] = Field(default_factory=list)

    class Config:
        extra = "ignore"


class SegmentStatus(BaseModel):
    series_id: str = ""
    episode_number: int = Field(..., ge=1, le=MAX_EPISODE_COUNT)
    segment_number: int = Field(..., ge=1, le=4)
    global_segment_number: int = Field(..., ge=1, le=MAX_TOTAL_SEGMENTS)
    status: str = "queued"
    segment_plan: Optional[SegmentPlan] = None
    scene_script: Optional[dict[str, Any]] = None
    seedmaker_prompt: Optional[str] = None
    seedmaker_task_id: Optional[str] = None
    previous_video_url: Optional[str] = None
    output_video_url: Optional[str] = None
    video_url: Optional[str] = None
    output_duration_seconds: Optional[float] = None
    duration_check_status: Optional[str] = None
    duration_error: Optional[str] = None
    rejected_video_url: Optional[str] = None
    continuity_passport: Optional[dict[str, Any]] = None
    continuity_notes: Optional[str] = None
    quality_check: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    completed_at: Optional[str] = None

    class Config:
        extra = "ignore"


class EpisodeStatus(BaseModel):
    episode_number: int = Field(..., ge=1, le=MAX_EPISODE_COUNT)
    episode_title: str = ""
    episode_duration_seconds: int = 15
    segment_count: int = 1
    episode_learning_goal: str = ""
    episode_emotional_goal: str = ""
    episode_arc: str = ""
    status: str = "queued"
    segments: list[SegmentStatus] = Field(default_factory=list)
    episode_plan: Optional[EpisodePlan] = None
    video_url: Optional[str] = None
    error: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    completed_at: Optional[str] = None

    # Backwards-compatible episode-level fields used by older UI/tests.
    scene_script: Optional[dict[str, Any]] = None
    educational_reveal: Optional[str] = None
    continuity_passport: Optional[dict[str, Any]] = None
    seedmaker_prompt: Optional[str] = None
    original_quality_score: Optional[int] = None
    final_quality_score: Optional[int] = None
    quality_check: Optional[dict[str, Any]] = None
    seedmaker_task_id: Optional[str] = None
    previous_episode_script_used: bool = False
    previous_video_reference_used: bool = False
    reference_video_url: Optional[str] = None
    learning_goal: str = ""
    emotional_goal: str = ""
    dramatic_conflict: str = ""
    visual_hook: str = ""
    script_summary: str = ""

    class Config:
        extra = "ignore"


class SeriesGenerateRequest(BaseModel):
    topic: str = Field(..., min_length=1, description="User topic for the video series")
    episode_count: int = Field(default=3, ge=1, le=MAX_EPISODE_COUNT)
    episode_duration_seconds: int = Field(default=15)
    optional_style_direction: Optional[str] = Field(default="")
    visual_mode: VisualMode = Field(default="auto")
    audience_level: AudienceLevel = Field(default="beginner")
    style_intensity: StyleIntensity = Field(default="balanced")
    language: str = Field(default="Chinese", min_length=1)
    mode: str = Field(default="educational_microdrama", min_length=1)

    @validator("topic", "language", "mode")
    def strip_required_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped

    @validator("optional_style_direction", pre=True, always=True)
    def normalize_optional_style_direction(cls, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        raise ValueError("optional_style_direction must be a string or null")

    @validator("episode_duration_seconds")
    def validate_episode_duration(cls, value: int) -> int:
        if value not in VALID_EPISODE_DURATIONS_SECONDS:
            raise ValueError("episode_duration_seconds must be one of 15, 30, 45, or 60")
        return value

    @root_validator(skip_on_failure=True)
    def validate_total_segments(cls, values: dict[str, Any]) -> dict[str, Any]:
        episode_count = int(values.get("episode_count") or 0)
        duration = int(values.get("episode_duration_seconds") or 15)
        if duration in VALID_EPISODE_DURATIONS_SECONDS:
            total_segments = episode_count * (duration // 15)
            if total_segments > MAX_TOTAL_SEGMENTS:
                raise ValueError(f"total_segments must not exceed {MAX_TOTAL_SEGMENTS}")
        return values

    class Config:
        extra = "forbid"


class SeriesGenerateResponse(BaseModel):
    series_id: str
    status: str
    status_detail: str = ""
    episode_count: int
    episode_duration_seconds: int = 15
    segments_per_episode: int = 1
    completed_segments: int = 0
    total_segments: int = 1
    completed_episodes: int = 0
    total_episodes: int = 1
    visual_mode: str = "auto"
    optional_style_direction: str = ""
    series_plan: Optional[SeriesPlan] = None
    episodes: list[EpisodeStatus] = Field(default_factory=list)
    continuity_state: Optional[ContinuityState] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class SeriesStatusResponse(SeriesGenerateResponse):
    topic: str
    current_episode: Optional[int] = None
    current_segment: Optional[int] = None
    current_global_segment: Optional[int] = None
    error: Optional[str] = None


class SeriesEpisodesResponse(BaseModel):
    series_id: str
    episodes: list[EpisodeStatus]


# Backwards-compatible names for local imports that still use the old router types.
SeriesGenerationRequest = SeriesGenerateRequest
SeriesGenerationResponse = SeriesGenerateResponse


@lru_cache
def get_gemini_service() -> GeminiService:
    return GeminiService()


@lru_cache
def get_seedmaker_service() -> SeedMakerService:
    return SeedMakerService()


@lru_cache
def get_prompt_store() -> PromptStore:
    return PromptStore()


@lru_cache
def get_series_runner() -> SeriesRunner:
    return SeriesRunner(
        gemini=get_gemini_service(),
        seedmaker=get_seedmaker_service(),
        prompt_store=get_prompt_store(),
    )


@router.post("/generate", response_model=SeriesGenerateResponse)
async def generate_series(
    request: SeriesGenerateRequest,
    background_tasks: BackgroundTasks,
) -> SeriesGenerateResponse:
    try:
        runner = get_series_runner()
        series = await runner.create_series(
            topic=request.topic,
            episode_count=request.episode_count,
            episode_duration_seconds=request.episode_duration_seconds,
            optional_style_direction=request.optional_style_direction or "",
            visual_mode=request.visual_mode,
            style_intensity=request.style_intensity,
            audience_level=request.audience_level,
            language=request.language,
            mode=request.mode,
        )
        background_tasks.add_task(runner.run_series, series["series_id"])
        logger.info("Series background task scheduled for series_id=%s", series["series_id"])
        return _build_generate_response(series)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Series generation failed for topic=%r", request.topic)
        raise HTTPException(status_code=500, detail="Failed to start series generation") from exc


@router.get("/{series_id}/status", response_model=SeriesStatusResponse)
async def get_series_status(
    series_id: str = Path(..., min_length=1, description="Series identifier"),
) -> SeriesStatusResponse:
    try:
        prompt_store = get_prompt_store()
        series = prompt_store.load_series(series_id)
        if series is None:
            raise HTTPException(status_code=404, detail="Series not found")
        return _build_status_response(series)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to fetch series status for series_id=%s", series_id)
        raise HTTPException(status_code=500, detail="Failed to fetch series status") from exc


@router.get("/{series_id}/episodes", response_model=SeriesEpisodesResponse)
async def get_series_episodes(
    series_id: str = Path(..., min_length=1, description="Series identifier"),
) -> SeriesEpisodesResponse:
    try:
        prompt_store = get_prompt_store()
        series = prompt_store.load_series(series_id)
        if series is None:
            raise HTTPException(status_code=404, detail="Series not found")
        return SeriesEpisodesResponse(series_id=series_id, episodes=_build_episode_statuses(series))
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to fetch series episodes for series_id=%s", series_id)
        raise HTTPException(status_code=500, detail="Failed to fetch series episodes") from exc


def _build_generate_response(series: dict[str, Any]) -> SeriesGenerateResponse:
    return SeriesGenerateResponse(
        series_id=series["series_id"],
        status=series["status"],
        status_detail=series.get("status_detail") or "",
        episode_count=int(series["episode_count"]),
        episode_duration_seconds=int(series.get("episode_duration_seconds") or 15),
        segments_per_episode=int(series.get("segments_per_episode") or 1),
        completed_segments=int(series.get("completed_segments") or 0),
        total_segments=int(series.get("total_segments") or 1),
        completed_episodes=int(series.get("completed_episodes") or 0),
        total_episodes=int(series.get("total_episodes") or series.get("episode_count") or 1),
        visual_mode=series.get("visual_mode") or "auto",
        optional_style_direction=series.get("optional_style_direction") or "",
        series_plan=_build_series_plan(series.get("series_plan")),
        episodes=_build_episode_statuses(series),
        continuity_state=_build_continuity_state(series.get("continuity_state")),
        created_at=series.get("created_at"),
        updated_at=series.get("updated_at"),
    )


def _build_status_response(series: dict[str, Any]) -> SeriesStatusResponse:
    base = _build_generate_response(series)
    base_payload = base.model_dump() if hasattr(base, "model_dump") else base.dict()
    return SeriesStatusResponse(
        **base_payload,
        topic=series["topic"],
        current_episode=series.get("current_episode"),
        current_segment=series.get("current_segment"),
        current_global_segment=series.get("current_global_segment"),
        error=series.get("error_message"),
    )


def _build_series_plan(raw_plan: Any) -> Optional[SeriesPlan]:
    if not isinstance(raw_plan, dict):
        return None

    episodes = raw_plan.get("episodes")
    if not isinstance(episodes, list):
        episodes = raw_plan.get("episode_plans")
    if not isinstance(episodes, list):
        episodes = []

    normalized_episodes = [
        _normalize_episode_plan(plan)
        for plan in episodes
        if isinstance(plan, dict)
    ]
    episode_count = int(raw_plan.get("episode_count") or len(normalized_episodes) or 1)
    episode_duration_seconds = int(raw_plan.get("episode_duration_seconds") or 15)
    segments_per_episode = int(
        raw_plan.get("segments_per_episode") or max(1, episode_duration_seconds // 15)
    )

    normalized = {
        **raw_plan,
        "episode_count": episode_count,
        "episode_duration_seconds": episode_duration_seconds,
        "segments_per_episode": segments_per_episode,
        "total_segments": int(raw_plan.get("total_segments") or episode_count * segments_per_episode),
        "optional_style_direction": raw_plan.get("optional_style_direction") or "",
        "visual_mode": raw_plan.get("visual_mode") or "auto",
        "episodes": normalized_episodes,
        "episode_plans": normalized_episodes,
    }
    return SeriesPlan(**normalized)


def _normalize_episode_plan(raw_plan: dict[str, Any]) -> dict[str, Any]:
    cliffhanger_or_payoff = (
        raw_plan.get("cliffhanger_or_payoff")
        or raw_plan.get("ending_beat")
        or raw_plan.get("continuity_bridge")
        or ""
    )
    segments = raw_plan.get("segments")
    if not isinstance(segments, list):
        segments = []
    normalized_segments = [
        _normalize_segment_plan(segment)
        for segment in segments
        if isinstance(segment, dict)
    ]
    episode_title = raw_plan.get("episode_title") or raw_plan.get("title") or ""
    return {
        **raw_plan,
        "episode_number": raw_plan.get("episode_number"),
        "episode_title": episode_title,
        "episode_duration_seconds": raw_plan.get("episode_duration_seconds") or 15,
        "segment_count": raw_plan.get("segment_count") or len(normalized_segments) or 1,
        "episode_learning_goal": raw_plan.get("episode_learning_goal")
        or raw_plan.get("learning_goal")
        or "",
        "episode_emotional_goal": raw_plan.get("episode_emotional_goal")
        or raw_plan.get("emotional_goal")
        or "",
        "episode_arc": raw_plan.get("episode_arc") or raw_plan.get("script_summary") or "",
        "learning_goal": raw_plan.get("learning_goal") or raw_plan.get("episode_learning_goal") or "",
        "emotional_goal": raw_plan.get("emotional_goal") or raw_plan.get("episode_emotional_goal") or "",
        "dramatic_conflict": raw_plan.get("dramatic_conflict") or raw_plan.get("hook") or "",
        "visual_hook": raw_plan.get("visual_hook") or raw_plan.get("key_visual") or "",
        "script_summary": raw_plan.get("script_summary")
        or raw_plan.get("episode_arc")
        or cliffhanger_or_payoff,
        "ending_beat": raw_plan.get("ending_beat") or cliffhanger_or_payoff,
        "continuity_bridge": raw_plan.get("continuity_bridge") or cliffhanger_or_payoff,
        "cliffhanger_or_payoff": cliffhanger_or_payoff,
        "segments": normalized_segments,
    }


def _normalize_segment_plan(raw_plan: dict[str, Any]) -> dict[str, Any]:
    return {
        "episode_number": raw_plan.get("episode_number"),
        "segment_number": raw_plan.get("segment_number"),
        "global_segment_number": raw_plan.get("global_segment_number"),
        "segment_role": raw_plan.get("segment_role") or "",
        "time_range_in_episode": raw_plan.get("time_range_in_episode") or "",
        "learning_micro_goal": raw_plan.get("learning_micro_goal") or "",
        "dramatic_function": raw_plan.get("dramatic_function") or "",
        "opening_state": raw_plan.get("opening_state") or "",
        "ending_state": raw_plan.get("ending_state") or "",
        "continuity_bridge_to_next_segment": raw_plan.get("continuity_bridge_to_next_segment")
        or "",
    }


def _build_continuity_state(raw_state: Any) -> Optional[ContinuityState]:
    if not isinstance(raw_state, dict):
        return None
    return ContinuityState(**raw_state)


def _build_episode_statuses(series: dict[str, Any]) -> list[EpisodeStatus]:
    raw_episodes = series.get("episodes")
    if isinstance(raw_episodes, list):
        return [
            _build_episode_status(episode)
            for episode in raw_episodes
            if isinstance(episode, dict)
        ]

    # Compatibility path for older generated records.
    series_id = series.get("series_id")
    if not isinstance(series_id, str):
        return []
    prompt_store = get_prompt_store()
    return [_build_legacy_episode_status(episode) for episode in prompt_store.list_episodes(series_id)]


def _build_episode_status(raw_episode: dict[str, Any]) -> EpisodeStatus:
    episode_plan = raw_episode.get("episode_plan")
    if not isinstance(episode_plan, dict):
        episode_plan = {}
    normalized_plan = _normalize_episode_plan(
        {
            **episode_plan,
            "episode_number": raw_episode.get("episode_number"),
            "episode_title": raw_episode.get("episode_title") or episode_plan.get("episode_title"),
            "episode_duration_seconds": raw_episode.get("episode_duration_seconds")
            or episode_plan.get("episode_duration_seconds")
            or 15,
            "segment_count": raw_episode.get("segment_count") or episode_plan.get("segment_count") or 1,
        }
    )

    raw_segments = raw_episode.get("segments")
    if not isinstance(raw_segments, list):
        raw_segments = []
    segments = [
        _build_segment_status(segment)
        for segment in raw_segments
        if isinstance(segment, dict)
    ]
    final_segment = next((segment for segment in reversed(segments) if segment.output_video_url), None)
    latest_script_segment = next(
        (segment for segment in reversed(raw_segments) if isinstance(segment.get("scene_script"), dict)),
        None,
    )
    latest_script = latest_script_segment.get("scene_script") if isinstance(latest_script_segment, dict) else {}
    if not isinstance(latest_script, dict):
        latest_script = {}

    return EpisodeStatus(
        episode_number=int(raw_episode.get("episode_number") or normalized_plan["episode_number"]),
        episode_title=normalized_plan["episode_title"],
        episode_duration_seconds=int(normalized_plan["episode_duration_seconds"]),
        segment_count=int(raw_episode.get("segment_count") or len(segments) or 1),
        episode_learning_goal=normalized_plan["episode_learning_goal"],
        episode_emotional_goal=normalized_plan["episode_emotional_goal"],
        episode_arc=normalized_plan["episode_arc"],
        status=raw_episode.get("status") or "queued",
        segments=segments,
        episode_plan=EpisodePlan(**normalized_plan),
        video_url=final_segment.output_video_url if final_segment else None,
        error=raw_episode.get("error") or raw_episode.get("error_message"),
        created_at=raw_episode.get("created_at"),
        updated_at=raw_episode.get("updated_at"),
        completed_at=raw_episode.get("completed_at"),
        scene_script=latest_script.get("scene_script"),
        educational_reveal=latest_script.get("educational_reveal"),
        continuity_passport=latest_script.get("continuity_passport"),
        seedmaker_prompt=latest_script.get("seedmaker_prompt"),
        original_quality_score=latest_script.get("original_quality_score"),
        final_quality_score=latest_script.get("final_quality_score"),
        quality_check=latest_script.get("quality_check"),
        seedmaker_task_id=latest_script_segment.get("seedmaker_task_id")
        if isinstance(latest_script_segment, dict)
        else None,
        previous_episode_script_used=any(
            bool(segment.previous_video_url or segment.scene_script)
            for segment in segments
            if segment.global_segment_number > 1
        ),
        previous_video_reference_used=any(
            bool(segment.previous_video_url)
            for segment in segments
            if segment.global_segment_number > 1
        ),
        reference_video_url=next(
            (segment.previous_video_url for segment in segments if segment.previous_video_url),
            None,
        ),
        learning_goal=normalized_plan["learning_goal"],
        emotional_goal=normalized_plan["emotional_goal"],
        dramatic_conflict=normalized_plan["dramatic_conflict"],
        visual_hook=normalized_plan["visual_hook"],
        script_summary=latest_script.get("script_summary") or normalized_plan["script_summary"],
    )


def _build_segment_status(raw_segment: dict[str, Any]) -> SegmentStatus:
    script = raw_segment.get("scene_script")
    if not isinstance(script, dict):
        script = {}
    segment_plan = raw_segment.get("segment_plan")
    if isinstance(segment_plan, dict):
        segment_plan_model = SegmentPlan(**_normalize_segment_plan(segment_plan))
    else:
        segment_plan_model = None
    output_video_url = raw_segment.get("output_video_url") or raw_segment.get("video_url")
    return SegmentStatus(
        series_id=raw_segment.get("series_id") or "",
        episode_number=int(raw_segment.get("episode_number") or 1),
        segment_number=int(raw_segment.get("segment_number") or 1),
        global_segment_number=int(raw_segment.get("global_segment_number") or 1),
        status=raw_segment.get("status") or "queued",
        segment_plan=segment_plan_model,
        scene_script=script.get("scene_script") if isinstance(script.get("scene_script"), dict) else script or None,
        seedmaker_prompt=script.get("seedmaker_prompt") or raw_segment.get("seedmaker_prompt"),
        seedmaker_task_id=raw_segment.get("seedmaker_task_id") or raw_segment.get("task_id"),
        previous_video_url=raw_segment.get("previous_video_url"),
        output_video_url=output_video_url,
        video_url=output_video_url,
        output_duration_seconds=raw_segment.get("output_duration_seconds"),
        duration_check_status=raw_segment.get("duration_check_status"),
        duration_error=raw_segment.get("duration_error"),
        rejected_video_url=raw_segment.get("rejected_video_url"),
        continuity_passport=script.get("continuity_passport")
        if isinstance(script.get("continuity_passport"), dict)
        else raw_segment.get("continuity_passport"),
        continuity_notes=script.get("continuity_notes"),
        quality_check=raw_segment.get("quality_check") or script.get("quality_check"),
        error=raw_segment.get("error") or raw_segment.get("error_message"),
        created_at=raw_segment.get("created_at"),
        updated_at=raw_segment.get("updated_at"),
        completed_at=raw_segment.get("completed_at"),
    )


def _build_legacy_episode_status(raw_episode: dict[str, Any]) -> EpisodeStatus:
    episode_number = int(raw_episode.get("episode_number") or 1)
    script = raw_episode.get("script")
    if not isinstance(script, dict):
        script = {}
    segment = _build_segment_status(
        {
            "series_id": raw_episode.get("series_id") or "",
            "episode_number": episode_number,
            "segment_number": 1,
            "global_segment_number": episode_number,
            "status": raw_episode.get("status") or "queued",
            "scene_script": script,
            "seedmaker_task_id": raw_episode.get("task_id"),
            "previous_video_url": raw_episode.get("reference_video_url"),
            "output_video_url": raw_episode.get("video_url"),
            "error": raw_episode.get("error_message"),
        }
    )
    return EpisodeStatus(
        episode_number=episode_number,
        episode_title=script.get("episode_title") or f"Episode {episode_number}",
        episode_duration_seconds=15,
        segment_count=1,
        status=raw_episode.get("status") or "queued",
        segments=[segment],
        video_url=raw_episode.get("video_url"),
        error=raw_episode.get("error_message"),
        scene_script=script.get("scene_script"),
        educational_reveal=script.get("educational_reveal"),
        continuity_passport=script.get("continuity_passport"),
        seedmaker_prompt=script.get("seedmaker_prompt") or raw_episode.get("prompt"),
        quality_check=raw_episode.get("quality_check") or script.get("quality_check"),
        seedmaker_task_id=raw_episode.get("task_id"),
        previous_episode_script_used=bool(raw_episode.get("previous_episode_script")),
        previous_video_reference_used=bool(raw_episode.get("reference_video_url")),
        reference_video_url=raw_episode.get("reference_video_url"),
        created_at=raw_episode.get("created_at"),
        updated_at=raw_episode.get("updated_at"),
        completed_at=raw_episode.get("completed_at"),
        script_summary=script.get("script_summary") or script.get("episode_summary") or "",
    )
