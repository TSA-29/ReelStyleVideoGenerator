from __future__ import annotations

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import requests
from fastapi import BackgroundTasks

from routers.series import get_series_status
from routers.series import generate_series as generate_series_endpoint
from routers.series import SeriesGenerateRequest
from routers.video import (
    VideoGenerationRequest,
    generate_video,
    get_video_status,
)
from services.prompt_store import PromptStore
from services.gemini import GeminiService
from services.seedmaker import (
    SeedMakerRetryableError,
    SeedMakerService,
    SeedMakerSubmitTimeout,
)
from services.series_runner import SeriesRunner


TEST_CASES = [
    ("dopamine loop", 3),
    ("black hole time dilation", 2),
    ("supply and demand", 5),
]


class FakeGeminiService:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def generate_director_script(self, topic: str) -> str:
        self.calls.append({"type": "single_prompt", "topic": topic})
        return f"single video prompt for {topic}"

    async def generate_series_plan(
        self,
        topic: str,
        episode_count: int,
        episode_duration_seconds: int = 15,
        segments_per_episode: int | None = None,
        optional_style_direction: str = "",
        visual_mode: str = "auto",
        audience_level: str | None = None,
        style_intensity: str | None = None,
        language: str = "Chinese",
    ) -> dict[str, object]:
        segments_per_episode = segments_per_episode or episode_duration_seconds // 15
        total_segments = episode_count * segments_per_episode
        self.calls.append(
            {
                "type": "series_plan",
                "topic": topic,
                "episode_count": episode_count,
                "episode_duration_seconds": episode_duration_seconds,
                "segments_per_episode": segments_per_episode,
                "optional_style_direction": optional_style_direction,
                "visual_mode": visual_mode,
            }
        )
        episode_plans = []
        for episode_number in range(1, episode_count + 1):
            segments = []
            for segment_number in range(1, segments_per_episode + 1):
                global_segment_number = (episode_number - 1) * segments_per_episode + segment_number
                segments.append(
                    {
                        "episode_number": episode_number,
                        "segment_number": segment_number,
                        "global_segment_number": global_segment_number,
                        "segment_role": "opening" if global_segment_number == 1 else "continuation",
                        "time_range_in_episode": f"{(segment_number - 1) * 15}-{segment_number * 15}秒",
                        "learning_micro_goal": f"micro goal {global_segment_number}",
                        "dramatic_function": f"dramatic function {global_segment_number}",
                        "opening_state": f"opening state {global_segment_number}",
                        "ending_state": f"ending state {global_segment_number}",
                        "continuity_bridge_to_next_segment": f"bridge {global_segment_number}",
                    }
                )
            episode_plans.append(
                {
                    "episode_number": episode_number,
                    "episode_title": f"{topic} episode {episode_number}",
                    "episode_duration_seconds": episode_duration_seconds,
                    "segment_count": segments_per_episode,
                    "episode_learning_goal": f"learning goal {episode_number}",
                    "episode_emotional_goal": f"emotional goal {episode_number}",
                    "episode_arc": f"planned arc {episode_number}",
                    "learning_goal": f"learning goal {episode_number}",
                    "emotional_goal": f"emotional goal {episode_number}",
                    "dramatic_conflict": f"conflict {episode_number}",
                    "visual_hook": f"visual hook {episode_number}",
                    "script_summary": f"planned summary {episode_number}",
                    "cliffhanger_or_payoff": f"payoff {episode_number}",
                    "segments": segments,
                }
            )
        return {
            "series_title": f"{topic} series",
            "logline": f"A connected lesson about {topic}.",
            "topic": topic,
            "episode_count": episode_count,
            "episode_duration_seconds": episode_duration_seconds,
            "segments_per_episode": segments_per_episode,
            "total_segments": total_segments,
            "optional_style_direction": optional_style_direction,
            "visual_mode": visual_mode,
            "format_strategy": {
                "visual_mode": "animated_comic" if visual_mode == "auto" else visual_mode,
                "why_this_format": "fits the topic",
                "character_or_visual_system": "two map characters",
                "continuity_risk": "character and prop consistency",
                "seedmaker_feasibility": "one action per segment",
                "style_rules": "Chinese prompts",
                "what_to_preserve_across_segments": "same visual system",
            },
            "audience_level": audience_level or "beginner",
            "style_intensity": style_intensity or "balanced",
            "language": language,
            "lesson_to_drama_plan": {
                "core_concept": f"{topic} core idea",
                "wrong_belief": "a visible misconception",
                "visible_test": "a prop test",
                "human_stakes": "a tense human consequence",
                "object_anchor": "a recurring notebook",
                "world": "a realistic workshop",
                "character_pair": "two recurring characters",
                "recurring_visual_motif": "a red marker line",
            },
            "core_learning_outcome": f"Understand {topic}",
            "main_character_or_visual_anchor": "a recurring notebook",
            "world": "a realistic workshop",
            "emotional_arc": "confusion becomes clarity",
            "recurring_visual_motif": "a red marker line",
            "continuity_rules": ["keep the red marker visible"],
            "episode_plans": episode_plans,
            "episodes": episode_plans,
        }

    async def generate_segment_prompt(
        self,
        series_plan: dict[str, object],
        episode_plan: dict[str, object],
        segment_plan: dict[str, object],
        episode_number: int,
        segment_number: int,
        global_segment_number: int,
        segment_count_in_episode: int,
        continuity_state: dict[str, object] | None = None,
        previous_segment_script: str | None = None,
        previous_segment_video_url: str | None = None,
    ) -> dict[str, object]:
        topic = str(series_plan["topic"])
        self.calls.append(
            {
                "type": "segment_prompt",
                "topic": topic,
                "episode_number": episode_number,
                "segment_number": segment_number,
                "global_segment_number": global_segment_number,
                "previous_segment_script": previous_segment_script,
                "previous_segment_video_url": previous_segment_video_url,
            }
        )
        return {
            "episode_number": episode_number,
            "segment_number": segment_number,
            "global_segment_number": global_segment_number,
            "episode_title": f"{topic} episode {episode_number} segment {segment_number}",
            "script_summary": f"{topic} scripted summary segment {global_segment_number}",
            "episode_summary": f"{topic} scripted summary segment {global_segment_number}",
            "continuity_notes": f"carry forward segment {global_segment_number}",
            "continuity_passport": {
                "character_identity": "same two characters",
                "wardrobe": "same clothes",
                "location_lock": "same workshop",
                "lighting_state": "same side light",
                "object_anchor": "red notebook",
                "object_state_end": f"state after segment {global_segment_number}",
                "emotional_state_end": "tension unresolved",
                "last_frame_description": "notebook held in close-up",
                "next_opening_action": "continue from the notebook",
                "unresolved_thread": "the argument continues",
                "do_not_reset": True,
            },
            "seedmaker_prompt": f"{topic} 中文 SeedMaker prompt segment {global_segment_number}",
            "original_quality_score": 9,
            "final_quality_score": 9,
            "quality_check": {"revision_attempted": False},
        }


class FakeSeedMakerService:
    def __init__(
        self,
        fail_on_episode: int | None = None,
        *,
        duration_by_task_id: dict[str, float] | None = None,
    ) -> None:
        self.fail_on_episode = fail_on_episode
        self.duration_by_task_id = duration_by_task_id or {}
        self.created_tasks: list[dict[str, object]] = []

    async def create_video_task(
        self,
        prompt_text: str,
        reference_video_url: str | None = None,
    ) -> str:
        task_id = f"task-{len(self.created_tasks) + 1}"
        self.created_tasks.append(
            {
                "task_id": task_id,
                "prompt": prompt_text,
                "reference_video_url": reference_video_url,
            }
        )
        return task_id

    async def poll_task_status(self, task_id: str) -> dict[str, object]:
        episode_number = int(task_id.rsplit("-", 1)[1])
        if self.fail_on_episode == episode_number:
            return {
                "status": "failed",
                "errorMessage": f"mock SeedMaker failure for episode {episode_number}",
            }
        return {
            "status": "succeeded",
            "videoUrl": f"https://video.example/{task_id}.mp4",
            "videoDurationSeconds": self.duration_by_task_id.get(task_id, 15.0),
            "prompt": f"stored prompt for {task_id}",
        }

    async def probe_video_duration_seconds(self, video_url: str) -> float:
        task_id = video_url.rsplit("/", 1)[-1].removesuffix(".mp4")
        return self.duration_by_task_id.get(task_id, 15.0)

    def resolve_asset_url(self, value: str) -> str:
        return f"https://video.example/{value}"


class MissingDurationSeedMakerService(FakeSeedMakerService):
    async def poll_task_status(self, task_id: str) -> dict[str, object]:
        data = await super().poll_task_status(task_id)
        data.pop("videoDurationSeconds", None)
        return data

    async def probe_video_duration_seconds(self, video_url: str) -> float:
        raise ValueError("mock unreadable video duration")


class SubmitTimeoutSeedMakerService(FakeSeedMakerService):
    async def create_video_task(
        self,
        prompt_text: str,
        reference_video_url: str | None = None,
    ) -> str:
        raise SeedMakerSubmitTimeout("mock submit timeout")


class NeverFinishedSeedMakerService(FakeSeedMakerService):
    async def poll_task_status(self, task_id: str) -> dict[str, object]:
        return {"status": "processing"}


class FlakyPollingSeedMakerService(FakeSeedMakerService):
    def __init__(self) -> None:
        super().__init__()
        self.poll_attempts_by_task_id: dict[str, int] = {}

    async def poll_task_status(self, task_id: str) -> dict[str, object]:
        attempts = self.poll_attempts_by_task_id.get(task_id, 0) + 1
        self.poll_attempts_by_task_id[task_id] = attempts
        if attempts == 1:
            raise SeedMakerRetryableError("mock transient SSL EOF")

        return await super().poll_task_status(task_id)


class SlowPlanningGeminiService(FakeGeminiService):
    async def generate_series_plan(
        self,
        topic: str,
        episode_count: int,
        episode_duration_seconds: int = 15,
        segments_per_episode: int | None = None,
        optional_style_direction: str = "",
        visual_mode: str = "auto",
        audience_level: str | None = None,
        style_intensity: str | None = None,
        language: str = "Chinese",
    ) -> dict[str, object]:
        await asyncio.sleep(1)
        return await super().generate_series_plan(
            topic=topic,
            episode_count=episode_count,
            episode_duration_seconds=episode_duration_seconds,
            segments_per_episode=segments_per_episode,
            optional_style_direction=optional_style_direction,
            visual_mode=visual_mode,
            audience_level=audience_level,
            style_intensity=style_intensity,
            language=language,
        )


class FailingSegmentPromptGeminiService(FakeGeminiService):
    async def generate_segment_prompt(
        self,
        series_plan: dict[str, object],
        episode_plan: dict[str, object],
        segment_plan: dict[str, object],
        episode_number: int,
        segment_number: int,
        global_segment_number: int,
        segment_count_in_episode: int,
        continuity_state: dict[str, object] | None = None,
        previous_segment_script: str | None = None,
        previous_segment_video_url: str | None = None,
    ) -> dict[str, object]:
        raise RuntimeError("mock segment prompt failure")


class SlowSegmentPromptGeminiService(FakeGeminiService):
    async def generate_segment_prompt(
        self,
        series_plan: dict[str, object],
        episode_plan: dict[str, object],
        segment_plan: dict[str, object],
        episode_number: int,
        segment_number: int,
        global_segment_number: int,
        segment_count_in_episode: int,
        continuity_state: dict[str, object] | None = None,
        previous_segment_script: str | None = None,
        previous_segment_video_url: str | None = None,
    ) -> dict[str, object]:
        await asyncio.sleep(1)
        return await super().generate_segment_prompt(
            series_plan=series_plan,
            episode_plan=episode_plan,
            segment_plan=segment_plan,
            episode_number=episode_number,
            segment_number=segment_number,
            global_segment_number=global_segment_number,
            segment_count_in_episode=segment_count_in_episode,
            continuity_state=continuity_state,
            previous_segment_script=previous_segment_script,
            previous_segment_video_url=previous_segment_video_url,
        )


class FakeSeriesRunner:
    def __init__(self) -> None:
        self.started_series_ids: list[str] = []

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
    ) -> dict[str, object]:
        segments_per_episode = episode_duration_seconds // 15
        total_segments = episode_count * segments_per_episode
        return {
            "series_id": "series-for-route-test",
            "topic": topic,
            "episode_count": episode_count,
            "episode_duration_seconds": episode_duration_seconds,
            "segments_per_episode": segments_per_episode,
            "completed_segments": 0,
            "total_segments": total_segments,
            "completed_episodes": 0,
            "total_episodes": episode_count,
            "optional_style_direction": optional_style_direction,
            "visual_mode": visual_mode,
            "style_intensity": style_intensity,
            "audience_level": audience_level,
            "language": language,
            "mode": mode,
            "status": "queued",
            "status_detail": "Queued for series planning.",
            "series_plan": None,
            "episodes": [],
            "continuity_state": None,
            "created_at": "2026-01-01T00:00:00+00:00",
            "updated_at": "2026-01-01T00:00:00+00:00",
        }

    async def run_series(self, series_id: str) -> None:
        self.started_series_ids.append(series_id)


class SeriesFlowTests(unittest.TestCase):
    def test_series_generate_endpoint_schedules_background_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            runner = FakeSeriesRunner()
            background_tasks = BackgroundTasks()

            with (
                patch("routers.series.get_series_runner", return_value=runner),
                patch("routers.series.get_prompt_store", return_value=store),
            ):
                response = asyncio.run(
                    generate_series_endpoint(
                        SeriesGenerateRequest(topic="dopamine loop", episode_count=2),
                        background_tasks,
                    )
                )

            self.assertEqual(response.status, "queued")
            self.assertEqual(len(background_tasks.tasks), 1)
            task = background_tasks.tasks[0]
            self.assertEqual(task.func, runner.run_series)
            self.assertEqual(task.args, ("series-for-route-test",))

    def test_multi_episode_flow_for_requested_topics(self) -> None:
        for topic, episode_count in TEST_CASES:
            with self.subTest(topic=topic, episode_count=episode_count):
                with tempfile.TemporaryDirectory() as tmpdir:
                    store = PromptStore(Path(tmpdir))
                    gemini = FakeGeminiService()
                    seedmaker = FakeSeedMakerService()
                    runner = SeriesRunner(
                        gemini=gemini,
                        seedmaker=seedmaker,
                        prompt_store=store,
                        poll_interval_seconds=0,
                    )

                    series = asyncio.run(
                        runner.create_series(topic=topic, episode_count=episode_count)
                    )
                    self.assertEqual(series["status"], "queued")

                    asyncio.run(runner.run_series(str(series["series_id"])))

                    calls = gemini.calls
                    self.assertEqual(calls[0]["type"], "series_plan")
                    self.assertTrue(
                        all(call["type"] == "segment_prompt" for call in calls[1:])
                    )
                    self.assertEqual(len(seedmaker.created_tasks), episode_count)

                    segment_calls = calls[1:]
                    self.assertIsNone(segment_calls[0]["previous_segment_script"])
                    self.assertIsNone(segment_calls[0]["previous_segment_video_url"])
                    self.assertIsNone(seedmaker.created_tasks[0]["reference_video_url"])

                    for index, segment_call in enumerate(segment_calls[1:], start=2):
                        self.assertIn(
                            f"{topic} 中文 SeedMaker prompt segment {index - 1}",
                            str(segment_call["previous_segment_script"]),
                        )
                        self.assertEqual(
                            segment_call["previous_segment_video_url"],
                            f"https://video.example/task-{index - 1}.mp4",
                        )
                        self.assertEqual(
                            seedmaker.created_tasks[index - 1]["reference_video_url"],
                            f"https://video.example/task-{index - 1}.mp4",
                        )

                    with patch("routers.series.get_prompt_store", return_value=store):
                        status = asyncio.run(get_series_status(str(series["series_id"])))

                    self.assertEqual(status.status, "completed")
                    self.assertEqual(status.current_episode, episode_count)
                    self.assertEqual(status.completed_segments, episode_count)
                    self.assertEqual(status.total_segments, episode_count)
                    self.assertEqual(len(status.episodes), episode_count)
                    self.assertIsNotNone(status.series_plan)
                    self.assertEqual(len(status.episodes[0].segments), 1)
                    self.assertFalse(status.episodes[0].segments[0].previous_video_url)
                    for episode in status.episodes[1:]:
                        self.assertTrue(episode.segments[0].previous_video_url)

                    series_path = Path(tmpdir) / f"series_{series['series_id']}.json"
                    self.assertTrue(series_path.exists())
                    saved_series = json.loads(series_path.read_text(encoding="utf-8"))
                    self.assertEqual(saved_series["series_plan"]["topic"], topic)
                    self.assertEqual(saved_series["completed_segments"], episode_count)

                    for episode_number in range(1, episode_count + 1):
                        episode_path = (
                            Path(tmpdir)
                            / f"series_{series['series_id']}_episode_{episode_number}.json"
                        )
                        self.assertTrue(episode_path.exists())
                        saved_episode = json.loads(
                            episode_path.read_text(encoding="utf-8")
                        )
                        self.assertEqual(saved_episode["status"], "completed")
                        self.assertEqual(saved_episode["segments"][0]["status"], "completed")
                        self.assertIn(
                            "SeedMaker prompt",
                            saved_episode["segments"][0]["seedmaker_prompt"],
                        )

    def test_manual_chinese_segmented_series_example(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            gemini = FakeGeminiService()
            seedmaker = FakeSeedMakerService()
            runner = SeriesRunner(
                gemini=gemini,
                seedmaker=seedmaker,
                prompt_store=store,
                poll_interval_seconds=0,
            )

            series = asyncio.run(
                runner.create_series(
                    topic="为什么海岸线越量越长",
                    episode_count=2,
                    episode_duration_seconds=30,
                    visual_mode="auto",
                    optional_style_direction="信息漫画风，像两个地图角色争吵",
                    audience_level="beginner",
                    style_intensity="balanced",
                )
            )
            asyncio.run(runner.run_series(str(series["series_id"])))

            saved_series = store.load_series(str(series["series_id"]))
            self.assertIsNotNone(saved_series)
            assert saved_series is not None
            self.assertEqual(saved_series["total_segments"], 4)
            self.assertEqual(saved_series["completed_segments"], 4)
            self.assertEqual(len(saved_series["episodes"]), 2)
            self.assertTrue(
                all(len(episode["segments"]) == 2 for episode in saved_series["episodes"])
            )
            self.assertEqual(
                saved_series["series_plan"]["format_strategy"]["visual_mode"],
                "animated_comic",
            )

            segment_calls = [call for call in gemini.calls if call["type"] == "segment_prompt"]
            self.assertEqual(len(segment_calls), 4)
            self.assertIsNone(segment_calls[0]["previous_segment_video_url"])
            self.assertEqual(
                segment_calls[1]["previous_segment_video_url"],
                "https://video.example/task-1.mp4",
            )
            self.assertEqual(
                segment_calls[2]["previous_segment_video_url"],
                "https://video.example/task-2.mp4",
            )

            prompts = [
                segment["seedmaker_prompt"]
                for episode in saved_series["episodes"]
                for segment in episode["segments"]
            ]
            self.assertTrue(all("中文" in prompt for prompt in prompts))
            self.assertTrue(all("live-action" not in prompt.lower() for prompt in prompts))

    def test_exact_15_second_output_completes_and_can_be_referenced(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            gemini = FakeGeminiService()
            seedmaker = FakeSeedMakerService(
                duration_by_task_id={"task-1": 15.0, "task-2": 15.0},
            )
            runner = SeriesRunner(
                gemini=gemini,
                seedmaker=seedmaker,
                prompt_store=store,
                poll_interval_seconds=0,
            )

            series = asyncio.run(
                runner.create_series(topic="dopamine loop", episode_count=2)
            )
            asyncio.run(runner.run_series(str(series["series_id"])))

            saved_series = store.load_series(str(series["series_id"]))
            self.assertIsNotNone(saved_series)
            assert saved_series is not None
            self.assertEqual(saved_series["status"], "completed")
            first_segment = saved_series["episodes"][0]["segments"][0]
            second_segment = saved_series["episodes"][1]["segments"][0]
            self.assertEqual(first_segment["output_duration_seconds"], 15.0)
            self.assertEqual(first_segment["duration_check_status"], "passed_metadata")
            self.assertEqual(
                second_segment["previous_video_url"],
                "https://video.example/task-1.mp4",
            )
            self.assertEqual(
                seedmaker.created_tasks[1]["reference_video_url"],
                "https://video.example/task-1.mp4",
            )

    def test_over_15_second_output_fails_strictly_and_does_not_advance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            seedmaker = FakeSeedMakerService(duration_by_task_id={"task-1": 15.00001})
            runner = SeriesRunner(
                gemini=FakeGeminiService(),
                seedmaker=seedmaker,
                prompt_store=store,
                poll_interval_seconds=0,
            )

            series = asyncio.run(
                runner.create_series(topic="dopamine loop", episode_count=2)
            )
            with patch("services.series_runner.logger.exception"):
                asyncio.run(runner.run_series(str(series["series_id"])))

            saved_series = store.load_series(str(series["series_id"]))
            self.assertIsNotNone(saved_series)
            assert saved_series is not None
            self.assertEqual(saved_series["status"], "failed")
            segment = saved_series["episodes"][0]["segments"][0]
            self.assertEqual(segment["status"], "duration_exceeded")
            self.assertEqual(segment["output_duration_seconds"], 15.00001)
            self.assertEqual(segment["rejected_video_url"], "https://video.example/task-1.mp4")
            self.assertIsNone(segment["output_video_url"])
            self.assertEqual(len(seedmaker.created_tasks), 1)

    def test_missing_duration_fails_strictly(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            runner = SeriesRunner(
                gemini=FakeGeminiService(),
                seedmaker=MissingDurationSeedMakerService(),
                prompt_store=store,
                poll_interval_seconds=0,
            )

            series = asyncio.run(
                runner.create_series(topic="dopamine loop", episode_count=1)
            )
            with patch("services.series_runner.logger.exception"):
                asyncio.run(runner.run_series(str(series["series_id"])))

            saved_series = store.load_series(str(series["series_id"]))
            self.assertIsNotNone(saved_series)
            assert saved_series is not None
            segment = saved_series["episodes"][0]["segments"][0]
            self.assertEqual(saved_series["status"], "failed")
            self.assertEqual(segment["status"], "duration_check_failed")
            self.assertEqual(segment["duration_check_status"], "failed")
            self.assertIn("Could not prove generated video duration", segment["error"])

    def test_single_video_endpoint_still_works(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            gemini = FakeGeminiService()
            seedmaker = FakeSeedMakerService()

            with (
                patch("routers.video.get_gemini_service", return_value=gemini),
                patch("routers.video.get_seedmaker_service", return_value=seedmaker),
                patch("routers.video.get_prompt_store", return_value=store),
            ):
                response = asyncio.run(
                    generate_video(VideoGenerationRequest(topic="dopamine loop"))
                )
                self.assertEqual(response.status, "processing")
                self.assertEqual(response.task_id, "task-1")
                self.assertIn("dopamine loop", response.prompt or "")

                status = asyncio.run(get_video_status(response.task_id))
                self.assertEqual(status.status, "succeeded")
                self.assertEqual(status.video_url, "https://video.example/task-1.mp4")
                self.assertIn("dopamine loop", status.prompt or "")

    def test_series_errors_are_visible_without_uncaught_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            runner = SeriesRunner(
                gemini=FakeGeminiService(),
                seedmaker=FakeSeedMakerService(fail_on_episode=2),
                prompt_store=store,
                poll_interval_seconds=0,
            )

            series = asyncio.run(
                runner.create_series(topic="dopamine loop", episode_count=3)
            )
            with patch("services.series_runner.logger.exception"):
                asyncio.run(runner.run_series(str(series["series_id"])))

            with patch("routers.series.get_prompt_store", return_value=store):
                status = asyncio.run(get_series_status(str(series["series_id"])))

            self.assertEqual(status.status, "failed")
            self.assertIn("episode 2", status.error or "")
            failed_episode = status.episodes[1]
            self.assertEqual(failed_episode.status, "failed")
            self.assertIn("episode 2", failed_episode.error or "")

    def test_series_planning_timeout_marks_series_failed(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            seedmaker = FakeSeedMakerService()
            runner = SeriesRunner(
                gemini=SlowPlanningGeminiService(),
                seedmaker=seedmaker,
                prompt_store=store,
                poll_interval_seconds=0,
                planning_timeout_seconds=0.01,
            )

            series = asyncio.run(
                runner.create_series(topic="dopamine loop", episode_count=2)
            )
            with patch("services.series_runner.logger.exception"):
                asyncio.run(runner.run_series(str(series["series_id"])))

            saved_series = store.load_series(str(series["series_id"]))
            self.assertIsNotNone(saved_series)
            assert saved_series is not None
            self.assertEqual(saved_series["status"], "failed")
            self.assertIn(
                "Series planning timed out after 0.01 seconds",
                saved_series["error_message"],
            )
            self.assertEqual(seedmaker.created_tasks, [])

    def test_series_runner_reads_planning_timeout_from_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            with patch.dict(
                os.environ,
                {"SERIES_PLANNING_TIMEOUT_SECONDS": "42.5"},
                clear=False,
            ):
                runner = SeriesRunner(
                    gemini=FakeGeminiService(),
                    seedmaker=FakeSeedMakerService(),
                    prompt_store=store,
                )

            self.assertEqual(runner.planning_timeout_seconds, 42.5)

    def test_series_runner_reads_segment_prompt_timeout_from_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            with patch.dict(
                os.environ,
                {"SERIES_SEGMENT_PROMPT_TIMEOUT_SECONDS": "12.5"},
                clear=False,
            ):
                runner = SeriesRunner(
                    gemini=FakeGeminiService(),
                    seedmaker=FakeSeedMakerService(),
                    prompt_store=store,
                )

            self.assertEqual(runner.segment_prompt_timeout_seconds, 12.5)

    def test_series_runner_uses_long_default_video_generation_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            with patch.dict(
                os.environ,
                {"SERIES_VIDEO_GENERATION_TIMEOUT_SECONDS": ""},
                clear=False,
            ):
                runner = SeriesRunner(
                    gemini=FakeGeminiService(),
                    seedmaker=FakeSeedMakerService(),
                    prompt_store=store,
                )

            self.assertEqual(runner.video_generation_timeout_seconds, 24 * 60 * 60)

    def test_series_runner_reads_video_generation_timeout_from_environment(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            with patch.dict(
                os.environ,
                {"SERIES_VIDEO_GENERATION_TIMEOUT_SECONDS": "7200"},
                clear=False,
            ):
                runner = SeriesRunner(
                    gemini=FakeGeminiService(),
                    seedmaker=FakeSeedMakerService(),
                    prompt_store=store,
                )

            self.assertEqual(runner.video_generation_timeout_seconds, 7200)

    def test_seedmaker_is_not_called_when_segment_prompt_times_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            seedmaker = FakeSeedMakerService()
            runner = SeriesRunner(
                gemini=SlowSegmentPromptGeminiService(),
                seedmaker=seedmaker,
                prompt_store=store,
                poll_interval_seconds=0,
                segment_prompt_timeout_seconds=0.01,
            )

            series = asyncio.run(
                runner.create_series(topic="dopamine loop", episode_count=2)
            )
            with patch("services.series_runner.logger.exception"):
                asyncio.run(runner.run_series(str(series["series_id"])))

            saved_series = store.load_series(str(series["series_id"]))
            self.assertIsNotNone(saved_series)
            assert saved_series is not None
            self.assertEqual(saved_series["status"], "failed")
            self.assertIn(
                "Episode 1 Segment 1 prompt generation timed out after 0.01 seconds",
                saved_series["error_message"],
            )
            segment = saved_series["episodes"][0]["segments"][0]
            self.assertEqual(segment["status"], "prompt_timeout")
            self.assertIn("prompt generation timed out", segment["error"])
            self.assertEqual(seedmaker.created_tasks, [])

    def test_seedmaker_is_not_called_when_segment_prompt_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            seedmaker = FakeSeedMakerService()
            runner = SeriesRunner(
                gemini=FailingSegmentPromptGeminiService(),
                seedmaker=seedmaker,
                prompt_store=store,
                poll_interval_seconds=0,
            )

            series = asyncio.run(
                runner.create_series(topic="dopamine loop", episode_count=2)
            )
            with patch("services.series_runner.logger.exception"):
                asyncio.run(runner.run_series(str(series["series_id"])))

            saved_series = store.load_series(str(series["series_id"]))
            self.assertIsNotNone(saved_series)
            assert saved_series is not None
            self.assertEqual(saved_series["status"], "failed")
            self.assertIn("mock segment prompt failure", saved_series["error_message"])
            self.assertEqual(seedmaker.created_tasks, [])

    def test_seedmaker_submit_timeout_is_saved_on_episode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            runner = SeriesRunner(
                gemini=FakeGeminiService(),
                seedmaker=SubmitTimeoutSeedMakerService(),
                prompt_store=store,
                poll_interval_seconds=0,
            )

            series = asyncio.run(
                runner.create_series(topic="dopamine loop", episode_count=2)
            )
            with patch("services.series_runner.logger.exception"):
                asyncio.run(runner.run_series(str(series["series_id"])))

            saved_series = store.load_series(str(series["series_id"]))
            self.assertIsNotNone(saved_series)
            assert saved_series is not None
            self.assertEqual(saved_series["status"], "failed")
            self.assertIn("submission timed out", saved_series["error_message"])

            episode_1 = store.load_episode(str(series["series_id"]), 1)
            episode_2 = store.load_episode(str(series["series_id"]), 2)
            self.assertIsNotNone(episode_1)
            assert episode_1 is not None
            self.assertEqual(episode_1["status"], "failed")
            self.assertEqual(episode_1["segments"][0]["status"], "submit_timeout")
            self.assertIsNone(episode_2)

    def test_seedmaker_generation_timeout_stops_series_continuity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            runner = SeriesRunner(
                gemini=FakeGeminiService(),
                seedmaker=NeverFinishedSeedMakerService(),
                prompt_store=store,
                poll_interval_seconds=0,
                video_generation_timeout_seconds=0,
            )

            series = asyncio.run(
                runner.create_series(topic="dopamine loop", episode_count=2)
            )
            with patch("services.series_runner.logger.exception"):
                asyncio.run(runner.run_series(str(series["series_id"])))

            saved_series = store.load_series(str(series["series_id"]))
            self.assertIsNotNone(saved_series)
            assert saved_series is not None
            self.assertEqual(saved_series["status"], "failed")
            self.assertIn("timed out", saved_series["error_message"])

            episode_1 = store.load_episode(str(series["series_id"]), 1)
            episode_2 = store.load_episode(str(series["series_id"]), 2)
            self.assertIsNotNone(episode_1)
            assert episode_1 is not None
            self.assertEqual(episode_1["status"], "failed")
            self.assertEqual(episode_1["segments"][0]["status"], "generation_timeout")
            self.assertIsNone(episode_2)

    def test_seedmaker_retryable_poll_error_does_not_fail_series(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = PromptStore(Path(tmpdir))
            seedmaker = FlakyPollingSeedMakerService()
            runner = SeriesRunner(
                gemini=FakeGeminiService(),
                seedmaker=seedmaker,
                prompt_store=store,
                poll_interval_seconds=0,
            )

            series = asyncio.run(
                runner.create_series(topic="dopamine loop", episode_count=1)
            )

            asyncio.run(runner.run_series(str(series["series_id"])))

            saved_series = store.load_series(str(series["series_id"]))
            self.assertIsNotNone(saved_series)
            assert saved_series is not None
            self.assertEqual(saved_series["status"], "completed")
            self.assertEqual(seedmaker.poll_attempts_by_task_id["task-1"], 2)

            episode_1 = store.load_episode(str(series["series_id"]), 1)
            self.assertIsNotNone(episode_1)
            assert episode_1 is not None
            self.assertEqual(episode_1["status"], "completed")
            self.assertEqual(
                episode_1["segments"][0]["output_video_url"],
                "https://video.example/task-1.mp4",
            )
            self.assertIsNone(episode_1["segments"][0]["error"])
            self.assertEqual(
                episode_1["segments"][0]["last_poll_error"],
                "mock transient SSL EOF",
            )

    def test_seedmaker_reference_video_uses_reference_video_role(self) -> None:
        with patch.dict(os.environ, {"SEEDMAKER_API_KEY": "test-key"}, clear=False):
            seedmaker = SeedMakerService()

        captured_payload: dict[str, object] = {}

        def fake_post_json(path: str, payload: dict[str, object]) -> dict[str, object]:
            captured_payload.update(payload)
            return {"data": {"id": "task-1"}}

        seedmaker._post_json = fake_post_json  # type: ignore[method-assign]

        task_id = asyncio.run(
            seedmaker.create_video_task(
                "make the next episode",
                reference_video_url=" https://video.example/episode-1.mp4 ",
            )
        )

        self.assertEqual(task_id, "task-1")
        self.assertEqual(
            captured_payload["content"],
            [
                {"type": "text", "text": "make the next episode"},
                {
                    "type": "video_url",
                    "video_url": {"url": "https://video.example/episode-1.mp4"},
                    "role": "reference_video",
                },
            ],
        )

    def test_seedmaker_post_retries_transient_ssl_error(self) -> None:
        with patch.dict(os.environ, {"SEEDMAKER_API_KEY": "test-key"}, clear=False):
            seedmaker = SeedMakerService()

        response = requests.Response()
        response.status_code = 200
        response._content = b'{"data":{"id":"task-1"}}'

        with (
            patch(
                "services.seedmaker.requests.request",
                side_effect=[
                    requests.exceptions.SSLError("mock ssl eof"),
                    response,
                ],
            ) as request_mock,
            patch("time.sleep") as sleep_mock,
        ):
            payload = seedmaker._post_json("/tasks", {"prompt": "make a video"})

        self.assertEqual(payload, {"data": {"id": "task-1"}})
        self.assertEqual(request_mock.call_count, 2)
        sleep_mock.assert_called_once_with(2)

    def test_seedmaker_rejects_invalid_content_type_before_api_call(self) -> None:
        with patch.dict(os.environ, {"SEEDMAKER_API_KEY": "test-key"}, clear=False):
            seedmaker = SeedMakerService()

        with self.assertRaisesRegex(ValueError, "Invalid SeedMaker content type"):
            seedmaker._validate_content_payload(
                [
                    {"type": "text", "text": "prompt"},
                    {"type": "video", "url": "https://video.example/episode-1.mp4"},
                ]
            )

    def test_seedmaker_rejects_reference_video_without_reference_video_role(self) -> None:
        with patch.dict(os.environ, {"SEEDMAKER_API_KEY": "test-key"}, clear=False):
            seedmaker = SeedMakerService()

        with self.assertRaisesRegex(ValueError, "video_url role must be reference_video"):
            seedmaker._validate_content_payload(
                [
                    {"type": "text", "text": "prompt"},
                    {
                        "type": "video_url",
                        "video_url": {"url": "https://video.example/episode-1.mp4"},
                    },
                ]
            )

    def test_json_code_fences_are_stripped_before_parse(self) -> None:
        with patch.dict("os.environ", {"LLM_PROVIDER": "siliconflow"}, clear=False):
            service = GeminiService()

        payload = service._parse_json_content(
            '```json\n{"seedmaker_prompt": "ready"}\n```',
            provider_label="SiliconFlow",
        )

        self.assertEqual(payload, {"seedmaker_prompt": "ready"})

    def test_json_object_is_extracted_from_wrapped_model_text(self) -> None:
        with patch.dict("os.environ", {"LLM_PROVIDER": "siliconflow"}, clear=False):
            service = GeminiService()

        payload = service._parse_json_content(
            'Here is the JSON:\n{"seedmaker_prompt": "ready",}\nDone.',
            provider_label="SiliconFlow",
        )

        self.assertEqual(payload, {"seedmaker_prompt": "ready"})

    def test_siliconflow_timeout_and_retries_are_configurable(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "LLM_PROVIDER": "siliconflow",
                "SILICONFLOW_TIMEOUT_SECONDS": "12.5",
                "SILICONFLOW_MAX_RETRIES": "0",
            },
            clear=False,
        ):
            service = GeminiService()

        self.assertEqual(service._siliconflow_timeout_seconds, 12.5)
        self.assertEqual(service._siliconflow_max_retries, 0)

    def test_openai_compatible_provider_reads_environment(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "LLM_PROVIDER": "openai_compatible",
                "LLM_BASE_URL": "https://newapi.deepwisdom.ai/v1",
                "LLM_MODEL": "gpt-5.4",
                "LLM_TIMEOUT_SECONDS": "22.5",
                "LLM_MAX_RETRIES": "0",
            },
            clear=False,
        ):
            service = GeminiService()

        self.assertEqual(service.provider, "openai_compatible")
        self.assertEqual(service._openai_compatible_base_url, "https://newapi.deepwisdom.ai/v1")
        self.assertEqual(service._openai_compatible_model, "gpt-5.4")
        self.assertEqual(service._openai_compatible_timeout_seconds, 22.5)
        self.assertEqual(service._openai_compatible_max_retries, 0)

    def test_single_prompt_defaults_to_chinese_finished_video_content(self) -> None:
        with patch.dict("os.environ", {"LLM_PROVIDER": "siliconflow"}, clear=False):
            service = GeminiService()

        captured_prompts: list[str] = []

        async def fake_generate_json(prompt: str, schema: dict[str, object]) -> dict[str, object]:
            captured_prompts.append(prompt)
            return {"seedmaker_prompt": "中文对白，关键画面文字，口型与中文对白同步"}

        service._generate_json = fake_generate_json  # type: ignore[method-assign]

        prompt = asyncio.run(service.generate_director_script("coastline paradox"))

        self.assertEqual(prompt, "中文对白，关键画面文字，口型与中文对白同步")
        self.assertIn("成片中观众听到和看到的内容也全部用中文", captured_prompts[0])
        self.assertNotIn("中文字幕", captured_prompts[0])
        self.assertNotIn("字幕清晰", captured_prompts[0])
        self.assertNotIn("Audience-facing finished-video content must be English", captured_prompts[0])

    def test_whiteboard_visual_mode_is_supported(self) -> None:
        with patch.dict("os.environ", {"LLM_PROVIDER": "siliconflow"}, clear=False):
            service = GeminiService()

        self.assertEqual(
            service._resolve_visual_mode({"visual_mode": "whiteboard_explainer"}),
            "whiteboard_explainer",
        )
        self.assertEqual(
            service._fallback_visual_mode(
                visual_mode="auto",
                optional_style_direction="like LaminaLabs whiteboard explainer",
            ),
            "whiteboard_explainer",
        )

        template = service._seedmaker_style_template("whiteboard_explainer")
        self.assertIn("白板手绘解释器", template)
        outline = service._seedmaker_production_outline(
            visual_mode="whiteboard_explainer",
            episode_number=1,
            previous_video_url=None,
            continuity_identity_rule=service._visual_mode_continuity_rule("whiteboard_explainer"),
        )
        self.assertIn("【白板视觉系统】", outline)
        self.assertNotIn("【人物/视觉系统】", outline)

        request = SeriesGenerateRequest(
            topic="coastline paradox",
            episode_count=1,
            visual_mode="whiteboard_explainer",
        )
        self.assertEqual(request.visual_mode, "whiteboard_explainer")

    def test_whiteboard_comic_visual_mode_is_supported(self) -> None:
        with patch.dict("os.environ", {"LLM_PROVIDER": "siliconflow"}, clear=False):
            service = GeminiService()

        self.assertEqual(
            service._resolve_visual_mode({"visual_mode": "whiteboard_comic"}),
            "whiteboard_comic",
        )
        self.assertEqual(
            service._fallback_visual_mode(
                visual_mode="auto",
                optional_style_direction="typical YouTube comic whiteboard",
            ),
            "whiteboard_comic",
        )

        template = service._seedmaker_style_template("whiteboard_comic")
        self.assertIn("YouTube漫画白板", template)
        self.assertIn("不使用真人写实镜头", template)
        outline = service._seedmaker_production_outline(
            visual_mode="whiteboard_comic",
            episode_number=1,
            previous_video_url=None,
            continuity_identity_rule=service._visual_mode_continuity_rule("whiteboard_comic"),
        )
        self.assertIn("【漫画白板视觉系统】", outline)
        self.assertIn("2D涂鸦角色", outline)
        self.assertNotIn("【人物/视觉系统】", outline)

        request = SeriesGenerateRequest(
            topic="coastline paradox",
            episode_count=1,
            visual_mode="whiteboard_comic",
        )
        self.assertEqual(request.visual_mode, "whiteboard_comic")

    def test_series_plan_normalizes_single_episode_siliconflow_shape(self) -> None:
        with patch.dict("os.environ", {"LLM_PROVIDER": "siliconflow"}, clear=False):
            service = GeminiService()

        async def fake_generate_json(prompt: str, schema: dict[str, object]) -> dict[str, object]:
            return {
                "series_title": "Scroll Trap",
                "logline": "A student learns why scrolling will not stop.",
                "topic": "Why people can't stop scrolling",
                "core_learning_outcome": "Intermittent rewards keep people checking for the next hit.",
                "main_character_or_visual_anchor": "a phone with a cracked corner",
                "world": "a messy dorm room at midnight",
                "central_conflict": "A friend tries to stop one more swipe.",
                "visual_bible": "Chinese director details and Chinese finished-video copy.",
                "emotional_arc": "denial to recognition",
                "recurring_visual_motif": "thumb hovering over the phone",
                "continuity_rules": ["keep the same phone and dorm light"],
                "episodes": [],
            }

        service._generate_json = fake_generate_json  # type: ignore[method-assign]

        payload = asyncio.run(
            service.generate_series_plan(
                topic="Why people can't stop scrolling",
                episode_count=1,
            )
        )

        self.assertEqual(payload["episode_count"], 1)
        self.assertEqual(len(payload["episodes"]), 1)
        self.assertEqual(len(payload["episode_plans"]), 1)
        self.assertEqual(payload["episodes"][0]["episode_number"], 1)

    def test_episode_prompt_pipeline_uses_chinese_microdrama_shape(self) -> None:
        with patch.dict("os.environ", {"LLM_PROVIDER": "siliconflow"}, clear=False):
            service = GeminiService()

        captured_prompts: list[str] = []

        async def fake_generate_json(prompt: str, schema: dict[str, object]) -> dict[str, object]:
            captured_prompts.append(prompt)
            if "教育内容编剧" in prompt:
                return {
                    "episode_number": 1,
                    "episode_title": "数字撒谎",
                    "scene_script": {
                        "0:00-0:03_Hook": {
                            "visual": "报告被摔在紧张的办公室桌面上。",
                            "action": "角色A把报告推到角色B面前。",
                            "dialogue": "你把热闹当需求了！",
                            "screen_text": "错误指标",
                            "sound": "纸张拍桌声，房间底噪",
                            "emotion": "愤怒和难以置信",
                        },
                        "0:03-0:08_WrongBelief": {
                            "visual": "两人盯着仪表盘。",
                            "action": "角色B指着点击量，急着证明自己没错。",
                            "dialogue": "点击越多，需求不就越大吗？",
                            "screen_text": "点击量",
                            "sound": "键盘轻响，急促呼吸",
                            "emotion": "防御的确定感开始松动",
                        },
                        "0:08-0:12_ReversalEvidence": {
                            "visual": "付费订单列的极近特写。",
                            "action": "角色A用红笔圈出付费订单。",
                            "dialogue": "愿意付钱，才叫需求。",
                            "screen_text": "付费订单",
                            "sound": "环境声突然压低",
                            "emotion": "克制的反转",
                        },
                        "0:12-0:15_GoldenLine": {
                            "visual": "镜头定格在付费订单列。",
                            "action": "角色A看着报告说出金句。",
                            "dialogue": "付费才算数。",
                            "screen_text": "付费才算数",
                            "sound": "轻微落点声",
                            "emotion": "清晰收束",
                        },
                    },
                }
            if "Seedance / SeedMaker 视频 AI 技术提示词工程师" in prompt:
                return {
                    "seedmaker_prompt": (
                        "15秒，9:16竖屏，写实教育微短剧风格，口型与中文对白同步，关键画面文字清晰。\n"
                        "【承接要求】这是第一段，建立人物、场景、道具、错误信念和第一冲突。\n"
                        "【镜头与剧情】0–3秒：报告拍桌。对白：A：“你把热闹当需求了！”\n"
                        "12–15秒：对白：A：“付费才算数。” 画面文字：“付费才算数”"
                    ),
                    "continuity_notes": "角色B被付费订单列噎住，红笔圈住订单列，紧张延续。",
                    "continuity_passport": {
                        "character_identity": "同一办公室里的角色A和角色B",
                        "wardrobe": "角色A白衬衫，角色B黑外套",
                        "location_lock": "同一办公室桌边",
                        "lighting_state": "左侧自然光",
                        "object_anchor": "带红圈的销售报告",
                        "object_state_end": "付费订单列被红笔圈出",
                        "emotional_state_end": "角色B动摇，角色A占上风",
                        "last_frame_description": "镜头定格在被圈出的订单列",
                        "next_opening_action": "角色B拿起报告继续争辩",
                        "unresolved_thread": "点击量和真实需求的争执还没完全结束",
                        "do_not_reset": True,
                    },
                    "cover_copy": {
                        "big_title": "点击撒谎",
                        "small_subtitle": "付费才算数",
                    },
                    "post_caption": "点击不等于需求。",
                    "hashtags": [
                        "#知识短剧",
                        "#教育微短剧",
                        "#经济学",
                        "#抖音短剧",
                        "#Reels",
                        "#Shorts",
                        "#涨知识",
                        "#冷知识",
                    ],
                    "comment_hook": "哪个指标最容易骗你？",
                }
            return {
                "overall_score": 9,
                "criterion_scores": {
                    "verbal_hook_strength": 9,
                    "dialogue_tension": 9,
                    "misconception_confrontation": 9,
                    "power_reversal_payoff": 9,
                    "continuity_with_previous_episode": 9,
                    "seedmaker_conversation_feasibility": 9,
                    "avoidance_of_generic_ai_explainer_style": 9,
                },
                "hard_failures": [],
                "must_revise": False,
                "rationale": "Chinese story-driven scene with a clear golden line.",
            }

        service._generate_json = fake_generate_json  # type: ignore[method-assign]

        payload = asyncio.run(
            service.generate_episode_prompt(
                series_plan={
                    "topic": "supply and demand",
                    "episodes": [
                        {
                            "episode_number": 1,
                            "episode_title": "数字撒谎",
                            "learning_goal": "需求必须体现为愿意付费。",
                            "emotional_goal": "紧张反转",
                            "dramatic_conflict": "团队把注意力误当成需求。",
                            "visual_hook": "报告拍在桌上。",
                            "script_summary": "错误指标被揭穿。",
                            "ending_beat": "付费订单列改变房间气氛。",
                            "continuity_bridge": "承接报告和权力变化。",
                            "cliffhanger_or_payoff": "需求不是热闹。",
                        }
                    ],
                },
                episode_number=1,
            )
        )

        self.assertEqual(
            list(payload["scene_script"].keys()),
            [
                "0:00-0:03_Hook",
                "0:03-0:08_WrongBelief",
                "0:08-0:12_ReversalEvidence",
                "0:12-0:15_GoldenLine",
            ],
        )
        self.assertEqual(
            payload["educational_reveal"],
            "付费才算数。",
        )
        self.assertIn("口型与中文对白同步", payload["seedmaker_prompt"])
        self.assertNotIn("字幕", payload["seedmaker_prompt"])
        self.assertNotIn("English educational microdrama", payload["seedmaker_prompt"])
        self.assertEqual(payload["cover_copy"]["big_title"], "点击撒谎")
        self.assertEqual(len(payload["hashtags"]), 8)
        self.assertIn("中文金句", captured_prompts[0])
        self.assertIn("正向约束", captured_prompts[1])
        self.assertIn("continuity_passport", payload)

    def test_episode_two_prompt_includes_chinese_continuity_instruction(self) -> None:
        with patch.dict("os.environ", {"LLM_PROVIDER": "siliconflow"}, clear=False):
            service = GeminiService()

        captured_prompts: list[str] = []

        async def fake_generate_json(prompt: str, schema: dict[str, object]) -> dict[str, object]:
            captured_prompts.append(prompt)
            if "教育内容编剧" in prompt:
                return {
                    "episode_number": 2,
                    "episode_title": "继续追问",
                    "scene_script": {
                        "0:00-0:03_Hook": {
                            "visual": "同一张桌边，角色B拿起上一段的报告。",
                            "action": "角色B指着红圈反问。",
                            "dialogue": "那点击量一点用都没有？",
                            "screen_text": "点击量",
                            "sound": "纸张摩擦声",
                            "emotion": "不服气",
                        },
                        "0:03-0:08_WrongBelief": {
                            "visual": "红圈和点击量列同框。",
                            "action": "角色B把点击量列推到镜头前。",
                            "dialogue": "人越多，当然越好卖。",
                            "screen_text": "人多",
                            "sound": "手指敲纸声",
                            "emotion": "固执",
                        },
                        "0:08-0:12_ReversalEvidence": {
                            "visual": "角色A把退款列圈出来。",
                            "action": "红笔慢慢落在退款数据上。",
                            "dialogue": "看，退得更多。",
                            "screen_text": "退款列",
                            "sound": "笔尖划纸声",
                            "emotion": "反转压住争辩",
                        },
                        "0:12-0:15_GoldenLine": {
                            "visual": "镜头停在退款列和订单列之间。",
                            "action": "角色A把报告放回桌面。",
                            "dialogue": "热闹会骗人。",
                            "screen_text": "热闹会骗人",
                            "sound": "轻微落点声",
                            "emotion": "留下悬念",
                        },
                    },
                }
            if "Seedance / SeedMaker 视频 AI 技术提示词工程师" in prompt:
                return {
                    "seedmaker_prompt": (
                        "15秒，9:16竖屏，写实教育微短剧风格，口型与中文对白同步，关键画面文字清晰。\n"
                        "【承接要求】承接上一段视频，保持同一人物/视觉角色、同一服装/造型、同一场景/画布逻辑、同一光线/画面规则、同一道具/图形状态、同一情绪发展，不重新开场。上一段视频用于参考人物/视觉角色外观、服装/造型、场景/画布光影、镜头节奏、情绪状态和最后一帧构图。\n"
                        "@上一段视频用于参考人物/视觉角色外观、服装/造型、场景/画布光影、镜头节奏、情绪状态和最后一帧构图，不改变人物/视觉角色身份，不重新开场。"
                    ),
                    "continuity_notes": "承接红圈报告，角色B仍然不服。",
                    "continuity_passport": {
                        "character_identity": "同一角色A和角色B",
                        "wardrobe": "同一服装",
                        "location_lock": "同一桌边",
                        "lighting_state": "同一左侧自然光",
                        "object_anchor": "红圈报告",
                        "object_state_end": "退款列被圈出",
                        "emotional_state_end": "角色B继续动摇",
                        "last_frame_description": "报告上的退款列特写",
                        "next_opening_action": "角色B继续追问",
                        "unresolved_thread": "热闹指标是否可靠",
                        "do_not_reset": True,
                    },
                    "cover_copy": {"big_title": "热闹会骗人", "small_subtitle": "别只看点击"},
                    "post_caption": "第二段继续拆穿错误指标。",
                    "hashtags": ["#知识短剧", "#教育微短剧", "#涨知识", "#经济学"],
                    "comment_hook": "你会看退款吗？",
                }
            return {
                "overall_score": 9,
                "criterion_scores": {
                    "verbal_hook_strength": 9,
                    "dialogue_tension": 9,
                    "misconception_confrontation": 9,
                    "power_reversal_payoff": 9,
                    "continuity_with_previous_episode": 9,
                    "seedmaker_conversation_feasibility": 9,
                    "avoidance_of_generic_ai_explainer_style": 9,
                },
                "hard_failures": [],
                "must_revise": False,
                "rationale": "Episode 2 continues without restart.",
            }

        service._generate_json = fake_generate_json  # type: ignore[method-assign]

        payload = asyncio.run(
            service.generate_episode_prompt(
                series_plan={
                    "topic": "supply and demand",
                    "episode_count": 2,
                    "episodes": [
                        {
                            "episode_number": 2,
                            "episode_title": "继续追问",
                            "learning_goal": "需求还要考虑真实后果。",
                            "emotional_goal": "不服到动摇",
                            "dramatic_conflict": "角色B继续相信点击量。",
                            "visual_hook": "角色B拿起上一段的报告。",
                            "script_summary": "继续同一争执。",
                            "ending_beat": "退款列推翻热闹指标。",
                            "continuity_bridge": "承接红圈报告。",
                            "cliffhanger_or_payoff": "热闹会骗人。",
                        }
                    ],
                },
                episode_number=2,
                previous_episode_script="上一段脚本",
                previous_video_url="https://video.example/episode-1.mp4",
                continuity_state={
                    "latest_continuity_passport": {
                        "object_anchor": "红圈报告",
                        "object_state_end": "订单列被圈出",
                        "do_not_reset": True,
                    }
                },
            )
        )

        continuity_line = "承接上一段视频，保持同一人物/视觉角色、同一服装/造型、同一场景/画布逻辑、同一光线/画面规则、同一道具/图形状态、同一情绪发展，不重新开场"
        self.assertIn(continuity_line, captured_prompts[1])
        self.assertIn("@上一段视频用于参考人物/视觉角色外观", captured_prompts[1])
        self.assertIn(continuity_line, payload["seedmaker_prompt"])
        self.assertNotIn("字幕", payload["seedmaker_prompt"])
        self.assertTrue(payload["continuity_passport"]["do_not_reset"])


if __name__ == "__main__":
    unittest.main()
