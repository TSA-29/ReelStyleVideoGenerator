from __future__ import annotations
from typing import Optional

import logging
from functools import lru_cache

from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, Field

from services.gemini import GeminiService
from services.prompt_store import PromptStore
from services.seedmaker import SeedMakerService


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/videos", tags=["videos"])


class VideoGenerationRequest(BaseModel):
    topic: str = Field(..., min_length=1, description="User topic for the video concept")


class VideoGenerationResponse(BaseModel):
    task_id: str
    status: str
    prompt: Optional[str] = None


class VideoStatusResponse(BaseModel):
    task_id: str
    status: str
    video_url: Optional[str] = None
    error_message: Optional[str] = None
    prompt: Optional[str] = None


@lru_cache
def get_gemini_service() -> GeminiService:
    return GeminiService()


@lru_cache
def get_seedmaker_service() -> SeedMakerService:
    return SeedMakerService()


@lru_cache
def get_prompt_store() -> PromptStore:
    return PromptStore()


@router.post("/generate", response_model=VideoGenerationResponse)
async def generate_video(request: VideoGenerationRequest) -> VideoGenerationResponse:
    try:
        gemini = get_gemini_service()
        seedmaker = get_seedmaker_service()
        prompt_store = get_prompt_store()

        prompt = await gemini.generate_director_script(request.topic)
        task_id = await seedmaker.create_video_task(prompt)

        try:
            prompt_store.save_prompt(task_id=task_id, topic=request.topic, prompt=prompt)
        except Exception:
            logger.exception("Failed to save generated prompt for task_id=%s", task_id)

        return VideoGenerationResponse(task_id=task_id, status="processing", prompt=prompt)
    except Exception as exc:
        logger.exception("Video generation failed for topic=%r", request.topic)
        raise HTTPException(status_code=500, detail="Failed to start video generation") from exc


@router.get("/{task_id}/status", response_model=VideoStatusResponse)
async def get_video_status(
    task_id: str = Path(..., min_length=1, description="SeedMaker task identifier"),
) -> VideoStatusResponse:
    try:
        seedmaker = get_seedmaker_service()
        prompt_store = get_prompt_store()
        task_data = await seedmaker.poll_task_status(task_id)

        raw_status = task_data.get("status") or task_data.get("state")
        if not isinstance(raw_status, str) or not raw_status.strip():
            raise ValueError("SeedMaker task response did not include a valid status")

        status = raw_status.strip().lower()
        video_url = None
        error_message = task_data.get("errorMessage") or task_data.get("error_message")
        upstream_prompt = task_data.get("prompt")
        saved_prompt = prompt_store.load_prompt(task_id)

        if status == "succeeded":
            signed_video_url = task_data.get("videoUrl")
            persisted_video_url = task_data.get("persistedVideoUrl")

            if signed_video_url is not None and not isinstance(signed_video_url, str):
                raise ValueError("SeedMaker task response included an invalid videoUrl")

            if persisted_video_url is not None and not isinstance(persisted_video_url, str):
                raise ValueError("SeedMaker task response included an invalid persistedVideoUrl")

            if isinstance(signed_video_url, str) and signed_video_url.strip():
                video_url = signed_video_url
            elif isinstance(persisted_video_url, str) and persisted_video_url.strip():
                video_url = seedmaker.resolve_asset_url(persisted_video_url)

        if error_message is not None and not isinstance(error_message, str):
            raise ValueError("SeedMaker task response included an invalid errorMessage")

        if upstream_prompt is not None and not isinstance(upstream_prompt, str):
            raise ValueError("SeedMaker task response included an invalid prompt")

        prompt = saved_prompt
        if prompt is None and isinstance(upstream_prompt, str) and upstream_prompt.strip():
            prompt = upstream_prompt.strip()

        return VideoStatusResponse(
            task_id=task_id,
            status=status,
            video_url=video_url,
            error_message=error_message.strip() if isinstance(error_message, str) else None,
            prompt=prompt,
        )
    except Exception as exc:
        logger.exception("Failed to fetch video status for task_id=%s", task_id)
        raise HTTPException(status_code=500, detail="Failed to fetch video status") from exc
