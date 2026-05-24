from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any, Literal, Optional

from fastapi import APIRouter, BackgroundTasks, HTTPException, Path
from pydantic import BaseModel, Field, validator

from services.gemini import GeminiService
from services.prompt_store import PromptStore
from services.seedmaker import SeedMakerService
from services.series_runner import MAX_EPISODE_COUNT, SeriesRunner


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/series", tags=["series"])


class EpisodePlan(BaseModel):
    episode_number: int = Field(..., ge=1, le=MAX_EPISODE_COUNT)
    episode_title: str = Field(..., min_length=1)
    learning_goal: str = Field(..., min_length=1)
    emotional_goal: str = Field(..., min_length=1)
    dramatic_conflict: str = Field(..., min_length=1)
    visual_hook: str = Field(..., min_length=1)
    script_summary: str = Field(..., min_length=1)
    ending_beat: str = ""
    continuity_bridge: str = ""
    cliffhanger_or_payoff: str = ""

    class Config:
        extra = "ignore"


class SeriesPlan(BaseModel):
    series_title: str = Field(..., min_length=1)
    logline: str = Field(..., min_length=1)
    topic: str = Field(..., min_length=1)
    episode_count: int = Field(..., ge=1, le=MAX_EPISODE_COUNT)
    audience_level: str = ""
    style_intensity: str = ""
    language: str = ""
    core_learning_outcome: str = Field(..., min_length=1)
    main_character_or_visual_anchor: str = Field(..., min_length=1)
    world: str = ""
    visual_bible: str = ""
    emotional_arc: str = Field(..., min_length=1)
    recurring_visual_motif: str = Field(..., min_length=1)
    central_conflict: str = ""
    episode_plans: list[EpisodePlan] = Field(
        ...,
        min_items=1,
        max_items=MAX_EPISODE_COUNT,
    )
    episodes: list[EpisodePlan] = Field(default_factory=list, max_items=MAX_EPISODE_COUNT)
    continuity_rules: list[str] = Field(default_factory=list)

    @validator("episode_plans")
    def episode_plan_count_matches_series(
        cls,
        value: list[EpisodePlan],
        values: dict[str, Any],
    ) -> list[EpisodePlan]:
        episode_count = values.get("episode_count")
        if episode_count is not None and len(value) != episode_count:
            raise ValueError("episode_plans must contain exactly episode_count items")
        return value

    class Config:
        extra = "ignore"


class ContinuityState(BaseModel):
    series_continuity: str = ""
    episode_history: list[dict[str, Any]] = Field(default_factory=list)
    latest_notes: str = ""
    latest_continuity_passport: Optional[dict[str, Any]] = None
    continuity_rules: list[str] = Field(default_factory=list)

    class Config:
        extra = "ignore"


class EpisodeStatus(BaseModel):
    episode_number: int = Field(..., ge=1, le=MAX_EPISODE_COUNT)
    episode_title: str = ""
    learning_goal: str = ""
    emotional_goal: str = ""
    dramatic_conflict: str = ""
    visual_hook: str = ""
    script_summary: str = ""
    scene_script: Optional[dict[str, Any]] = None
    educational_reveal: Optional[str] = None
    continuity_passport: Optional[dict[str, Any]] = None
    seedmaker_prompt: Optional[str] = None
    original_quality_score: Optional[int] = None
    final_quality_score: Optional[int] = None
    quality_check: Optional[dict[str, Any]] = None
    seedmaker_task_id: Optional[str] = None
    status: str = "queued"
    video_url: Optional[str] = None
    error: Optional[str] = None
    previous_episode_script_used: bool = False
    previous_video_reference_used: bool = False
    reference_video_url: Optional[str] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None
    completed_at: Optional[str] = None

    class Config:
        extra = "ignore"


class SeriesGenerateRequest(BaseModel):
    topic: str = Field(..., min_length=1, description="User topic for the video series")
    episode_count: int = Field(
        default=3,
        ge=1,
        le=MAX_EPISODE_COUNT,
        description="Number of 15-second episodes to generate",
    )
    style_intensity: Optional[Literal["balanced", "dramatic", "raw"]] = Field(
        default=None,
        description="Narrative and visual intensity preference",
    )
    audience_level: Optional[Literal["beginner", "intermediate"]] = Field(
        default=None,
        description="Target explanation level",
    )
    language: str = Field(default="Chinese", min_length=1)
    mode: str = Field(default="educational_microdrama", min_length=1)

    @validator("topic", "language", "mode")
    def strip_required_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("must not be blank")
        return stripped

    class Config:
        extra = "forbid"


class SeriesGenerateResponse(BaseModel):
    series_id: str
    status: str
    status_detail: str = ""
    episode_count: int
    series_plan: Optional[SeriesPlan] = None
    episodes: list[EpisodeStatus] = Field(default_factory=list)
    continuity_state: Optional[ContinuityState] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class SeriesStatusResponse(BaseModel):
    series_id: str
    topic: str
    episode_count: int
    status: str
    status_detail: str = ""
    current_episode: Optional[int] = None
    error: Optional[str] = None
    series_plan: Optional[SeriesPlan] = None
    continuity_state: Optional[ContinuityState] = None
    episodes: list[EpisodeStatus] = Field(default_factory=list)
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class SeriesEpisodesResponse(BaseModel):
    series_id: str
    episodes: list[EpisodeStatus]


# Backwards-compatible names for any local imports that still use the old router types.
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
            style_intensity=request.style_intensity,
            audience_level=request.audience_level,
            language=request.language,
            mode=request.mode,
        )
        background_tasks.add_task(runner.run_series, series["series_id"])
        logger.info(
            "Series background task scheduled for series_id=%s",
            series["series_id"],
        )

        return SeriesGenerateResponse(
            series_id=series["series_id"],
            status=series["status"],
            status_detail=series.get("status_detail") or "",
            episode_count=series["episode_count"],
            series_plan=_build_series_plan(series.get("series_plan")),
            episodes=_build_episode_statuses(series),
            continuity_state=_build_continuity_state(series.get("continuity_state")),
            created_at=series.get("created_at"),
            updated_at=series.get("updated_at"),
        )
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

        return SeriesStatusResponse(
            series_id=series["series_id"],
            topic=series["topic"],
            episode_count=series["episode_count"],
            status=series["status"],
            status_detail=series.get("status_detail") or "",
            current_episode=series.get("current_episode"),
            error=series.get("error_message"),
            series_plan=_build_series_plan(series.get("series_plan")),
            continuity_state=_build_continuity_state(series.get("continuity_state")),
            episodes=_build_episode_statuses(series),
            created_at=series.get("created_at"),
            updated_at=series.get("updated_at"),
        )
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

        return SeriesEpisodesResponse(
            series_id=series_id,
            episodes=[
                _build_episode_status(episode)
                for episode in prompt_store.list_episodes(series_id)
            ],
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Failed to fetch series episodes for series_id=%s", series_id)
        raise HTTPException(status_code=500, detail="Failed to fetch series episodes") from exc


def _build_series_plan(raw_plan: Any) -> Optional[SeriesPlan]:
    if not isinstance(raw_plan, dict):
        return None

    episode_plans = raw_plan.get("episode_plans")
    if not isinstance(episode_plans, list):
        episode_plans = raw_plan.get("episodes")
    if not isinstance(episode_plans, list):
        episode_plans = []

    normalized_episodes = [
        _normalize_episode_plan(plan)
        for plan in episode_plans
        if isinstance(plan, dict)
    ]

    normalized = {
        "series_title": raw_plan.get("series_title") or raw_plan.get("title") or "",
        "logline": raw_plan.get("logline") or raw_plan.get("premise") or "",
        "topic": raw_plan.get("topic") or "",
        "episode_count": raw_plan.get("episode_count") or len(episode_plans),
        "audience_level": raw_plan.get("audience_level") or "",
        "style_intensity": raw_plan.get("style_intensity") or "",
        "language": raw_plan.get("language") or "",
        "core_learning_outcome": raw_plan.get("core_learning_outcome")
        or raw_plan.get("premise")
        or "",
        "main_character_or_visual_anchor": raw_plan.get("main_character_or_visual_anchor")
        or raw_plan.get("style_bible")
        or "",
        "world": raw_plan.get("world") or "",
        "visual_bible": raw_plan.get("visual_bible") or "",
        "emotional_arc": raw_plan.get("emotional_arc") or raw_plan.get("premise") or "",
        "recurring_visual_motif": raw_plan.get("recurring_visual_motif")
        or raw_plan.get("continuity_seed")
        or "",
        "central_conflict": raw_plan.get("central_conflict") or "",
        "episode_plans": normalized_episodes,
        "episodes": normalized_episodes,
        "continuity_rules": raw_plan.get("continuity_rules") or [],
    }
    return SeriesPlan(**normalized)


def _normalize_episode_plan(raw_plan: dict[str, Any]) -> dict[str, Any]:
    cliffhanger_or_payoff = (
        raw_plan.get("cliffhanger_or_payoff")
        or raw_plan.get("ending_beat")
        or raw_plan.get("continuity_bridge")
        or ""
    )
    return {
        "episode_number": raw_plan.get("episode_number"),
        "episode_title": raw_plan.get("episode_title") or raw_plan.get("title") or "",
        "learning_goal": raw_plan.get("learning_goal") or "",
        "emotional_goal": raw_plan.get("emotional_goal") or raw_plan.get("payoff") or "",
        "dramatic_conflict": raw_plan.get("dramatic_conflict") or raw_plan.get("hook") or "",
        "visual_hook": raw_plan.get("visual_hook") or raw_plan.get("key_visual") or "",
        "script_summary": raw_plan.get("script_summary") or cliffhanger_or_payoff,
        "ending_beat": raw_plan.get("ending_beat") or cliffhanger_or_payoff,
        "continuity_bridge": raw_plan.get("continuity_bridge") or cliffhanger_or_payoff,
        "cliffhanger_or_payoff": cliffhanger_or_payoff,
    }


def _build_continuity_state(raw_state: Any) -> Optional[ContinuityState]:
    if not isinstance(raw_state, dict):
        return None
    return ContinuityState(**raw_state)


def _build_episode_statuses(series: dict[str, Any]) -> list[EpisodeStatus]:
    series_id = series.get("series_id")
    if not isinstance(series_id, str):
        return []

    prompt_store = get_prompt_store()
    episodes = prompt_store.list_episodes(series_id)
    if episodes:
        return [_build_episode_status(episode) for episode in episodes]

    series_plan = _build_series_plan(series.get("series_plan"))
    if series_plan is None:
        return []

    return [
        EpisodeStatus(
            episode_number=plan.episode_number,
            episode_title=plan.episode_title,
            learning_goal=plan.learning_goal,
            emotional_goal=plan.emotional_goal,
            dramatic_conflict=plan.dramatic_conflict,
            visual_hook=plan.visual_hook,
            script_summary=plan.script_summary,
            status="queued",
        )
        for plan in series_plan.episode_plans
    ]


def _build_episode_status(raw_episode: dict[str, Any]) -> EpisodeStatus:
    episode_plan = raw_episode.get("episode_plan")
    if not isinstance(episode_plan, dict):
        episode_plan = {}

    script = raw_episode.get("script")
    if not isinstance(script, dict):
        script = {}

    chain_input = raw_episode.get("chain_input")
    if not isinstance(chain_input, dict):
        chain_input = {}

    normalized_plan = _normalize_episode_plan(episode_plan)
    return EpisodeStatus(
        episode_number=int(
            raw_episode.get("episode_number") or normalized_plan["episode_number"]
        ),
        episode_title=normalized_plan["episode_title"],
        learning_goal=normalized_plan["learning_goal"],
        emotional_goal=normalized_plan["emotional_goal"],
        dramatic_conflict=normalized_plan["dramatic_conflict"],
        visual_hook=normalized_plan["visual_hook"],
        script_summary=script.get("script_summary")
        or script.get("episode_summary")
        or normalized_plan["script_summary"],
        scene_script=(
            script.get("scene_script")
            if isinstance(script.get("scene_script"), dict)
            else None
        ),
        educational_reveal=script.get("educational_reveal"),
        continuity_passport=(
            script.get("continuity_passport")
            if isinstance(script.get("continuity_passport"), dict)
            else None
        ),
        seedmaker_prompt=script.get("seedmaker_prompt") or raw_episode.get("prompt"),
        original_quality_score=raw_episode.get("original_quality_score")
        or script.get("original_quality_score"),
        final_quality_score=raw_episode.get("final_quality_score")
        or script.get("final_quality_score"),
        quality_check=raw_episode.get("quality_check") or script.get("quality_check"),
        seedmaker_task_id=raw_episode.get("task_id"),
        status=raw_episode.get("status") or "queued",
        video_url=raw_episode.get("video_url"),
        error=raw_episode.get("error_message"),
        previous_episode_script_used=bool(
            raw_episode.get("previous_episode_script")
            or chain_input.get("previous_episode_script_used")
        ),
        previous_video_reference_used=bool(
            raw_episode.get("reference_video_url")
            or chain_input.get("previous_video_reference_used")
        ),
        reference_video_url=raw_episode.get("reference_video_url"),
        created_at=raw_episode.get("created_at"),
        updated_at=raw_episode.get("updated_at"),
        completed_at=raw_episode.get("completed_at"),
    )
