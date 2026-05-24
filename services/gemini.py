from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any


logger = logging.getLogger(__name__)


class GeminiService:
    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
        logger.info("LLM provider selected: %s", self.provider)

        if self.provider not in {"gemini", "siliconflow"}:
            raise RuntimeError(f"Unsupported LLM_PROVIDER: {self.provider}")

        self.api_key = os.getenv("GEMINI_API_KEY")
        if self.provider == "gemini" and not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")

        self.model_name = "gemini-3-flash-preview"
        self._genai: Any | None = None
        self._model: Any | None = None
        self._is_configured = False
        self._siliconflow_client: Any | None = None
        self._siliconflow_model = (
            os.getenv("SILICONFLOW_MODEL", "google/gemma-4-31B-it").strip()
            or "google/gemma-4-31B-it"
        )

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model

        if self._genai is None:
            try:
                import google.generativeai as genai
            except ImportError as exc:
                raise RuntimeError("Failed to import google-generativeai SDK") from exc

            self._genai = genai

        if not self._is_configured:
            self._genai.configure(api_key=self.api_key)
            self._is_configured = True

        self._model = self._genai.GenerativeModel(self.model_name)
        return self._model

    async def generate_director_script(self, topic: str) -> str:
        prompt = f"""你是一名中国竖屏微短剧导演 + 教育内容编剧。
你同时是 Seedance / SeedMaker 视频提示词工程师。

只根据用户输入的 topic/title，创作一个 15 秒中文口播、中文字幕的教育微短剧 SeedMaker 生产提示词。

Topic:
{topic}

语言规则：
1. 导演提示、镜头、动作、光线、音效、连续性、正向约束全部用中文。
2. 成片中观众听到和看到的内容也全部用中文：角色对白、口播、字幕、屏幕文字、封面文案、发布文案、评论钩子。
3. 不生成英文对白或英文字幕。Hashtags 可以中文或中英混合，但要适合抖音/TikTok/Reels/Shorts。

Core goal:
不是讲课，不是科普口播，而是让观众通过剧情自然学会一个知识点。每个 topic 必须变成：人的冲突、错误信念、可见后果、能证明知识点的实体道具、反转、一句好记的中文金句。

Creative rules:
- 前 3 秒必须有冲突、指责、恐惧、压力、误解或反常动作。
- 只教一个核心知识点。
- 中文对白短、紧、像真人争执，不像老师讲课。
- 禁用“今天我们来学习……”、课堂解释、讲师旁白、长独白、企业鸡汤、信息图式语言。
- 一个地点，最多两个角色，一个核心道具/视觉隐喻，最多三次镜头变化。
- 动作慢、稳、清楚，适合 AI 视频生成。
- 结尾必须有一句 12 字以内的中文金句，并带一个中文评论钩子。
- 只写正向约束，不写 negative prompt/不要/避免/无/没有 之类负面提示词。

先在内部完成 lesson-to-drama plan：core_concept, wrong_belief, visible_test, human_stakes, object_anchor, world, character_pair, recurring_visual_motif。
然后只输出干净的 Seedance/SeedMaker 生产提示词，不把内部分析暴露成冗长元数据。

SeedMaker prompt 必须使用这个结构：
15秒，9:16竖屏，写实教育微短剧风格，真实手机电影质感，轻微手持镜头，自然光，人物面部稳定，服装一致，动作自然，口型与中文对白同步，中文字幕清晰位于画面下三分之一。

【承接要求】
这是第一段，建立人物、场景、道具、错误信念和第一冲突。

【人物】
角色A：年龄、外貌、服装、情绪、说话方式
角色B：年龄、外貌、服装、情绪、说话方式

【场景】
一个具体真实场景，不换地点。
核心道具：一个可触摸、可变化、可证明知识点的道具。

【镜头与剧情】
0–3秒：冲突钩子。近景/特写。角色A做出反常动作或指责角色B。动作慢、清楚、可见。
对白：A：“一句短中文冲突台词”
字幕：“同一句或更短的中文字幕”
声音：脚步声/呼吸声/物件碰撞声/低频紧张音

3–8秒：错误信念可视化。角色B按照错误理解操作道具，镜头给手部或道具特写。
对白：B：“一句短中文错误信念台词”
字幕：“短中文字幕，点出误解但不要讲课”
声音：道具声音、环境声

8–12秒：反转证据。道具结果变化，证明错误信念不成立。
对白：A：“一句短中文反转台词”
字幕：“短中文反转字幕”
声音：音乐瞬间收紧或停顿

12–15秒：知识金句。人物看着道具或对方，不看镜头讲课。最后画面定格在道具状态。
对白：A：“一句中文金句，最好12字以内”
字幕：“中文金句 + 评论钩子”
声音：轻微落点声，环境声保留

【正向约束】
人物面部稳定，五官清晰，服装一致，发型一致，动作自然，手部结构正常，口型与中文对白同步，中文字幕清晰，画面稳定，光线自然，镜头运动流畅，道具状态连续，情绪递进明确。

最后附：中文封面文案、中文发布文案、8 个适合短视频平台的 hashtags、中文评论钩子。

Output ONLY a JSON object with the key 'seedmaker_prompt' containing one master production string."""

        try:
            payload = await self._generate_json(
                prompt=prompt,
                schema={
                    "type": "object",
                    "properties": {
                        "seedmaker_prompt": {"type": "string"},
                    },
                    "required": ["seedmaker_prompt"],
                },
            )

            if set(payload) != {"seedmaker_prompt"}:
                raise ValueError("LLM response did not match the expected single-key JSON shape")
            seedmaker_prompt = payload["seedmaker_prompt"]

            if not isinstance(seedmaker_prompt, str) or not seedmaker_prompt.strip():
                raise ValueError("LLM response did not include a valid seedmaker_prompt string")

            return seedmaker_prompt.strip()
        except Exception as exc:
            logger.exception(
                "Failed to generate director script with %s for topic=%r",
                self.provider,
                topic,
            )
            if os.getenv("GEMINI_ENABLE_FALLBACK_PROMPT", "").strip().lower() in {
                "1",
                "true",
                "yes",
            }:
                return self._build_fallback_prompt(topic=topic)
            raise RuntimeError(f"{self._provider_label()} failed to generate director script") from exc

    async def generate_series_plan(
        self,
        topic: str,
        episode_count: int,
        audience_level: str | None = None,
        style_intensity: str | None = None,
        language: str = "Chinese",
    ) -> dict[str, Any]:
        audience_level = (audience_level or "beginner").strip() or "beginner"
        style_intensity = (style_intensity or "balanced").strip() or "balanced"
        language = language.strip() or "Chinese"

        prompt = f"""你是一名中国竖屏微短剧导演、教育内容编剧、系列统筹和连续性监督。

Create a cohesive {episode_count}-episode vertical-video educational microdrama series plan for this topic:
{topic}

Target audience:
{audience_level}

Video style preference:
{style_intensity}

Default finished-video language:
中文。保留传入 language 字段只为兼容旧接口；除非以后代码显式实现其他语言配置，本次计划中的对白、字幕、屏幕文字、封面文案、发布文案、评论钩子都必须是中文。

This is Stage 1 of a 3-stage generation process.
Your job is to create the series bible and full story arc BEFORE any scene script, SeedMaker prompt, or video is generated.
Do not write full SeedMaker production prompts here.

Each future episode will be exactly one 15-second SeedMaker video. Longer lessons are created by chaining these 15-second videos; do not change the generation workflow.
The full series should teach one concept through escalating, social-native microdrama beats.
Episode 2 must be designed to use Episode 1's generated script and finished video as continuity input. Episode 3 must use Episode 2, and so on.

Chinese language direction:
- Director-facing SeedMaker details generated later must be Chinese: scene, character appearance, clothing, lighting, camera, action, emotion, sound, pacing, continuity, image quality, and positive constraints.
- Audience-facing finished-video content must also be Chinese: plot beats, character dialogue, captions/subtitles, voiceover lines, screen text, cover copy, post copy, CTA, and comment hook.
- Hashtags can be Chinese or mixed, but must fit Douyin/TikTok/Reels/Shorts style.
- Do not plan English character dialogue or English subtitles in the default flow.
- Chinese micro-short drama pacing is the structure reference: first-3-second hook, strong conflict, wrong belief, short dialogue, visible action, reversal, final knowledge landing.
- This is not a normal explainer. The viewer should learn naturally through story.
- Do not force one fixed theme, story world, or opening style, but once the world is chosen, preserve it across episodes.
- Creatively decide the best realistic world, characters, emotional tension, and visual metaphor based on the topic and audience.
- Use a real character problem, concrete situation, strong tactile visual metaphor, and payoff that teaches exactly one knowledge point per episode.
- The series must feel realistic, tense, cinematic, emotionally believable, social-media native, visually clear, and easy for AI video generation.
- The educational idea should surface through pressure, objects, consequences, examples, and reveals, not through lecture structure.
- Segment 1 / Episode 1 must create the hook and first conflict.
- Segment 2 and later must continue from the previous generated video, preserving characters, clothing, setting, emotional state, object state, and story logic.
- The final segment / episode must deliver the knowledge takeaway, memorable Chinese golden line, and Chinese comment hook.
- Every 15-second episode should preserve a local micro-shape: hook -> wrong belief -> reversal -> golden line, while serving its role in the longer continuation.

Avoid:
- fake motivational dialogue
- classroom explanation
- corporate narration
- "Today we will learn..."
- "In this episode..."
- generic AI drama
- flat characters
- clean plastic lighting
- too many locations or characters
- overexplaining
- infographic-style visual language
- an expert explaining to a beginner
- random voiceover as the main storytelling engine
- English final-video dialogue/subtitles in the default flow

Use:
- tension before explanation
- tactile objects
- imperfect handheld camera
- messy realism
- natural human reactions
- recurring visual motif
- one coherent world that is easy for a text-to-video model
- SeedMaker-feasible continuity: same location, same object anchor, same lighting logic, and minimal cast
- maximum two characters per episode and one primary object or visual metaphor
- Chinese dialogue that sounds human, tense, short, and never like a teacher
- Chinese subtitles and Chinese spoken lines as part of the planned final video
- a memorable Chinese golden line or cliffhanger-payoff at the end of every episode
- a Chinese comment hook for the whole series arc

Required internal lesson-to-drama plan:
For this topic, first identify and use:
- core_concept
- wrong_belief
- visible_test
- human_stakes
- object_anchor
- world
- character_pair
- recurring_visual_motif

Episode rules:
- Episode 1 establishes the hook, wrong belief, and central emotional problem.
- Later episodes continue from the previous generated video and script.
- Every episode teaches one concrete idea, not several.
- Every episode ends with either a reveal, tension beat, cliffhanger, educational payoff, or Chinese golden line.
- The final episode must resolve the educational takeaway, include a memorable Chinese golden line, and tee up a Chinese comment hook.
- Episode plans should be specific enough to generate scripts later, but not full scripts.
- Include a continuity bridge for each episode that tells the next episode what exact final visual state, object state, unresolved thread, and emotional pressure to inherit.

Output ONLY a JSON object with this exact shape:
{{
  "series_title": "short series title",
  "logline": "one sentence educational microdrama premise",
  "topic": "original topic",
  "lesson_to_drama_plan": {{
    "core_concept": "the core concept being dramatized",
    "wrong_belief": "the mistaken belief a character acts on",
    "visible_test": "a visible test or consequence that proves the lesson",
    "human_stakes": "the personal pressure that makes the concept matter",
    "object_anchor": "one touchable object/visual metaphor",
    "world": "one realistic story world",
    "character_pair": "maximum two recurring characters",
    "recurring_visual_motif": "one visual motif repeated across episodes"
  }},
  "core_learning_outcome": "what the viewer understands after the full series",
  "main_character_or_visual_anchor": "the recurring person, object, setting, or visual anchor",
  "world": "specific realistic story world chosen for this topic",
  "central_conflict": "the human pressure or contradiction that keeps the story moving",
  "visual_bible": "concrete SeedMaker continuity details: location, camera texture, light, palette, objects, wardrobe if relevant",
  "emotional_arc": "how tension and understanding escalate across episodes",
  "recurring_visual_motif": "the repeated visual motif that ties episodes together",
  "continuity_rules": [
    "specific visual, character, object, tone, or story rule to preserve"
  ],
  "episodes": [
    {{
      "episode_number": 1,
      "episode_title": "episode title",
      "learning_goal": "what the viewer understands after this episode",
      "emotional_goal": "what the viewer should feel in this episode",
      "dramatic_conflict": "the tension, contradiction, or problem driving the episode",
      "visual_hook": "opening visual retention beat",
      "script_summary": "short summary of the planned 15-second story beat",
      "continuity_bridge": "exact final state and unresolved thread to carry into the next episode",
      "ending_beat": "final reveal, tension beat, cliffhanger, or educational payoff",
      "cliffhanger_or_payoff": "reveal, tension beat, cliffhanger, or educational payoff"
    }}
  ]
}}"""

        try:
            payload = await self._generate_json(
                prompt=prompt,
                schema={
                    "type": "object",
                    "properties": {
                        "series_title": {"type": "string"},
                        "logline": {"type": "string"},
                        "topic": {"type": "string"},
                        "lesson_to_drama_plan": {
                            "type": "object",
                            "properties": {
                                "core_concept": {"type": "string"},
                                "wrong_belief": {"type": "string"},
                                "visible_test": {"type": "string"},
                                "human_stakes": {"type": "string"},
                                "object_anchor": {"type": "string"},
                                "world": {"type": "string"},
                                "character_pair": {"type": "string"},
                                "recurring_visual_motif": {"type": "string"},
                            },
                            "required": [
                                "core_concept",
                                "wrong_belief",
                                "visible_test",
                                "human_stakes",
                                "object_anchor",
                                "world",
                                "character_pair",
                                "recurring_visual_motif",
                            ],
                        },
                        "core_learning_outcome": {"type": "string"},
                        "main_character_or_visual_anchor": {"type": "string"},
                        "world": {"type": "string"},
                        "central_conflict": {"type": "string"},
                        "visual_bible": {"type": "string"},
                        "emotional_arc": {"type": "string"},
                        "recurring_visual_motif": {"type": "string"},
                        "continuity_rules": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "episodes": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "episode_number": {"type": "integer"},
                                    "episode_title": {"type": "string"},
                                    "learning_goal": {"type": "string"},
                                    "emotional_goal": {"type": "string"},
                                    "dramatic_conflict": {"type": "string"},
                                    "visual_hook": {"type": "string"},
                                    "script_summary": {"type": "string"},
                                    "continuity_bridge": {"type": "string"},
                                    "ending_beat": {"type": "string"},
                                    "cliffhanger_or_payoff": {"type": "string"},
                                },
                                "required": [
                                    "episode_number",
                                    "episode_title",
                                    "learning_goal",
                                    "emotional_goal",
                                    "dramatic_conflict",
                                    "visual_hook",
                                    "script_summary",
                                    "continuity_bridge",
                                    "ending_beat",
                                    "cliffhanger_or_payoff",
                                ],
                            },
                        },
                    },
                    "required": [
                        "series_title",
                        "logline",
                        "topic",
                        "lesson_to_drama_plan",
                        "core_learning_outcome",
                        "main_character_or_visual_anchor",
                        "world",
                        "central_conflict",
                        "visual_bible",
                        "emotional_arc",
                        "recurring_visual_motif",
                        "continuity_rules",
                        "episodes",
                    ],
                },
            )

            episodes = self._normalize_generated_series_episodes(
                payload=payload,
                topic=topic,
                episode_count=episode_count,
                audience_level=audience_level,
                style_intensity=style_intensity,
                language=language,
            )
            payload["episode_count"] = episode_count
            payload["audience_level"] = audience_level
            payload["style_intensity"] = style_intensity
            payload["language"] = language
            payload["episode_plans"] = [
                self._normalize_series_episode_plan(episode)
                for episode in episodes
                if isinstance(episode, dict)
            ]
            return payload
        except Exception as exc:
            logger.exception(
                "Failed to generate series plan with %s for topic=%r",
                self.provider,
                topic,
            )
            if self._fallback_enabled():
                return self._build_fallback_series_plan(
                    topic=topic,
                    episode_count=episode_count,
                    audience_level=audience_level,
                    style_intensity=style_intensity,
                    language=language,
                )
            raise RuntimeError(f"{self._provider_label()} failed to generate series plan") from exc

    async def generate_episode_prompt(
        self,
        series_plan: dict[str, Any],
        episode_number: int,
        previous_episode_script: str | None = None,
        previous_video_url: str | None = None,
        continuity_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        topic = self._string_or_default(series_plan.get("topic"), "the topic")
        episode_plan = self._episode_plan_from_series_plan(series_plan, episode_number)
        continuity_state = continuity_state or {}
        previous_context = self._build_previous_context(
            previous_episode_script=previous_episode_script,
            previous_video_url=previous_video_url,
            continuity_state=continuity_state,
        )

        try:
            scene_script = await self._generate_microdrama_scene_script(
                topic=topic,
                series_plan=series_plan,
                episode_plan=episode_plan,
                episode_number=episode_number,
                previous_context=previous_context,
            )
            production_payload = await self._generate_seedance_production_prompt(
                scene_script=scene_script,
                previous_video_url=previous_video_url,
                series_plan=series_plan,
                episode_plan=episode_plan,
                episode_number=episode_number,
            )
            payload = self._compose_episode_prompt_payload(
                scene_script=scene_script,
                production_payload=production_payload,
                episode_number=episode_number,
            )

            original_evaluation = await self._evaluate_episode_prompt(
                series_plan=series_plan,
                episode_plan=episode_plan,
                episode_payload=payload,
                previous_context=previous_context,
                continuity_state=continuity_state,
            )
            final_evaluation = original_evaluation
            revision_attempts = 0

            while self._episode_needs_revision(final_evaluation) and revision_attempts < 2:
                scene_script = await self._revise_microdrama_scene_script(
                    topic=topic,
                    series_plan=series_plan,
                    episode_plan=episode_plan,
                    episode_number=episode_number,
                    current_scene_script=scene_script,
                    evaluation=final_evaluation,
                    previous_context=previous_context,
                )
                production_payload = await self._generate_seedance_production_prompt(
                    scene_script=scene_script,
                    previous_video_url=previous_video_url,
                    series_plan=series_plan,
                    episode_plan=episode_plan,
                    episode_number=episode_number,
                )
                payload = self._compose_episode_prompt_payload(
                    scene_script=scene_script,
                    production_payload=production_payload,
                    episode_number=episode_number,
                )
                final_evaluation = await self._evaluate_episode_prompt(
                    series_plan=series_plan,
                    episode_plan=episode_plan,
                    episode_payload=payload,
                    previous_context=previous_context,
                    continuity_state=continuity_state,
                )
                revision_attempts += 1

            payload["episode_summary"] = payload["script_summary"]
            payload["original_quality_score"] = original_evaluation["overall_score"]
            payload["final_quality_score"] = final_evaluation["overall_score"]
            payload["quality_check"] = {
                "revision_attempted": revision_attempts > 0,
                "revision_attempts": revision_attempts,
                "original_evaluation": original_evaluation,
                "final_evaluation": final_evaluation,
            }
            return payload
        except Exception as exc:
            logger.exception(
                "Failed to generate episode prompt with %s for topic=%r episode=%r",
                self.provider,
                topic,
                episode_number,
            )
            if self._fallback_enabled():
                return self._build_fallback_episode_prompt(
                    series_plan=series_plan,
                    episode_plan=episode_plan,
                    episode_number=episode_number,
                    previous_episode_script=previous_episode_script,
                    previous_video_url=previous_video_url,
                    continuity_state=continuity_state,
                )
            raise RuntimeError(f"{self._provider_label()} failed to generate episode prompt") from exc

    async def generate_episode_script(
        self,
        *,
        topic: str,
        series_plan: dict[str, Any],
        episode_plan: dict[str, Any],
        continuity_state: dict[str, Any],
        previous_episode_script: str | None = None,
        previous_episode_video_url: str | None = None,
    ) -> dict[str, Any]:
        if "topic" not in series_plan:
            series_plan = {**series_plan, "topic": topic}
        episode_number = int(episode_plan.get("episode_number") or 1)
        return await self.generate_episode_prompt(
            series_plan=series_plan,
            episode_number=episode_number,
            previous_episode_script=previous_episode_script,
            previous_video_url=previous_episode_video_url,
            continuity_state=continuity_state,
        )

    async def _generate_microdrama_scene_script(
        self,
        *,
        topic: str,
        series_plan: dict[str, Any],
        episode_plan: dict[str, Any],
        episode_number: int,
        previous_context: str,
    ) -> dict[str, Any]:
        prompt = f"""你是一名中国竖屏微短剧导演 + 教育内容编剧。

你的任务是写一个 15 秒中文教育微短剧场景，用于 TikTok/Reels/Shorts/抖音风格竖屏视频。
知识点必须通过冲突、人物动作、误解、后果、反转和一句中文金句自然落地，不能像讲课。

Original topic:
{topic}

Series plan JSON:
{json.dumps(series_plan, ensure_ascii=False)}

Episode number:
{episode_number}

Previous context:
{previous_context}

Chinese scene-script rules:
1. Audience-facing content must be Chinese: dialogue, conversations, captions/subtitles, spoken lines, screen text, cover-style text, CTA, and comment hooks.
2. Director-facing fields must be Chinese: visual, action, sound, and emotion.
3. Do not write English dialogue. Do not write English subtitles in the default flow.

Creative rules:
1. 0:00-0:03 Hook: Start mid-conflict with a shocking accusation, fear, emotional pressure, counterintuitive action, or wrong belief.
2. 0:03-0:08 Wrong belief: Make the wrong belief visible through short Chinese dialogue and one clear, slow action with the object.
3. 0:08-0:12 Reversal evidence: The prop/object/consequence changes and proves the wrong belief is not enough.
4. 0:12-0:15 Golden line: End with one memorable Chinese golden line, preferably 12 Chinese characters or fewer, plus an implied Chinese comment hook or cliffhanger.
5. Dialogue must be short, natural, oral, and tense. Use pauses if useful, but no long monologues.
6. Every time block must include visual, action, dialogue, caption, sound, and emotion.
7. Use one location, maximum two characters, maximum three shot changes, stable actions, and AI-video-feasible blocking.
8. Captions must be Chinese subtitles or short social-native caption text.
9. Include Chinese voice/dialogue where useful, but do not rely on a random narrator.
10. Use positive constraints only; do not write negative prompts.
11. If this is Episode/Segment 1, create the hook and first conflict. If this is Episode/Segment 2 or later, continue from the previous video and preserve characters, clothing, setting, lighting direction, emotional state, object state, and story logic. If this is the final Episode/Segment in the series, deliver the knowledge takeaway, memorable Chinese golden line, and implied Chinese comment hook.

Output ONLY a JSON object with this shape:
{{
  "episode_number": {episode_number},
  "episode_title": "title",
  "scene_script": {{
    "0:00-0:03_Hook": {{"visual": "...", "action": "...", "dialogue": "...", "caption": "...", "sound": "...", "emotion": "..."}},
    "0:03-0:08_WrongBelief": {{"visual": "...", "action": "...", "dialogue": "...", "caption": "...", "sound": "...", "emotion": "..."}},
    "0:08-0:12_ReversalEvidence": {{"visual": "...", "action": "...", "dialogue": "...", "caption": "...", "sound": "...", "emotion": "..."}},
    "0:12-0:15_GoldenLine": {{"visual": "...", "action": "...", "dialogue": "...", "caption": "...", "sound": "...", "emotion": "..."}}
  }}
}}"""

        payload = await self._generate_json(
            prompt=prompt,
            schema=self._microdrama_scene_script_schema(),
        )
        return self._normalize_scene_script_payload(payload, episode_number)

    async def _generate_seedance_production_prompt(
        self,
        *,
        scene_script: dict[str, Any],
        previous_video_url: str | None,
        series_plan: dict[str, Any],
        episode_plan: dict[str, Any],
        episode_number: int,
    ) -> dict[str, Any]:
        scene_script_json = json.dumps(scene_script, ensure_ascii=False)
        series_plan_json = json.dumps(series_plan, ensure_ascii=False)
        episode_plan_json = json.dumps(episode_plan, ensure_ascii=False)
        episode_count = int(
            series_plan.get("episode_count")
            or len(series_plan.get("episodes") or series_plan.get("episode_plans") or [])
        )
        if episode_count < episode_number:
            episode_count = episode_number
        segment_role = (
            "第1段：建立人物、场景、道具、错误信念和第一冲突。"
            if episode_number == 1
            else (
                "最后一段：承接上一段并完成知识反转、中文金句和中文评论钩子。"
                if episode_number == episode_count
                else "续集段落：承接上一段已生成视频，不重新开场。"
            )
        )
        prompt = f"""你是一名 Seedance / SeedMaker 视频 AI 技术提示词工程师，同时也是短视频发布制作人。

把这个中文教育微短剧脚本转换成简洁、可直接用于 Seedance/SeedMaker 的 AI 视频生产提示词，并生成应用层发布元数据。

Script JSON:
{scene_script_json}

Series plan JSON:
{series_plan_json}

Episode plan JSON:
{episode_plan_json}

Segment number:
{episode_number} of {episode_count}

Segment role:
{segment_role}

Previous video URL:
{previous_video_url or ""}

Production rules:
1. This is one connected 15-second clip in 9:16 vertical format.
2. The video API generates only this 15-second segment. Do not imply the API can generate arbitrary longer durations directly.
3. Preserve character consistency across the clip and, if a previous video URL exists, continue from the previous episode's visible final state.
4. If this is Segment 2 or later, the SeedMaker prompt must explicitly state in Chinese: 承接上一段视频，保持同一人物、同一服装、同一场景逻辑、同一光线方向、同一道具状态、同一情绪发展，不重新开场。
5. If a previous video URL exists, the prompt must explicitly define its purpose in Chinese: @上一段视频用于参考人物外观、服装、场景光影、镜头节奏、情绪状态和最后一帧构图，不改变人物身份，不重新开场。
6. If this is the final segment, the SeedMaker prompt must deliver the knowledge takeaway, memorable Chinese golden line, and Chinese comment hook.
7. Use maximum three shot changes for the full 15 seconds.
8. Make actions slow, steady, readable, and feasible for an AI video model.
9. Emphasize stable facial features, clear expressions, consistent clothing, natural body movement, synchronized lip movement with Chinese dialogue, steady camera, clear Chinese subtitles, and natural lighting.
10. Do not write negative prompts. Use positive constraints only.
11. The video should teach through story, not a lecture, teacher explanation, or generic narrator.

Language rules for the generated `seedmaker_prompt`:
- Chinese for all director-facing details.
- Chinese for all audience-facing dialogue, spoken lines, subtitles/captions, screen text, cover copy, post caption, CTA, and comment hook.
- Hashtags can be Chinese or mixed.
- Do not include English dialogue or English subtitles in the default flow.

The actual `seedmaker_prompt` must be clean and production-relevant. Do not stuff app/social metadata into the video prompt unless it should appear on screen.

Use this Seedance prompt template exactly, adapted to the script:
15秒，9:16竖屏，写实教育微短剧风格，真实手机电影质感，轻微手持镜头，自然光，人物面部稳定，服装一致，动作自然，口型与中文对白同步，中文字幕清晰位于画面下三分之一。

【承接要求】
{("这是第一段，建立人物、场景、道具、错误信念和第一冲突。" if episode_number == 1 else "承接上一段视频，保持同一人物、同一服装、同一场景逻辑、同一光线方向、同一道具状态、同一情绪发展，不重新开场。上一段视频用于参考人物外观、服装、场景光影、镜头节奏、情绪状态和最后一帧构图。")}
{("@上一段视频用于参考人物外观、服装、场景光影、镜头节奏、情绪状态和最后一帧构图，不改变人物身份，不重新开场。" if previous_video_url else "")}

【人物】
角色A：年龄、外貌、服装、情绪、说话方式
角色B：年龄、外貌、服装、情绪、说话方式

【场景】
一个具体真实场景，不换地点
核心道具：一个可触摸、可变化、可证明知识点的道具

【镜头与剧情】
0–3秒：冲突钩子。近景/特写。角色A做出反常动作或指责角色B。动作慢、清楚、可见。
对白：A：“一句短中文冲突台词”
字幕：“同一句或更短的中文字幕”
声音：脚步声/呼吸声/物件碰撞声/低频紧张音

3–8秒：错误信念可视化。角色B按照错误理解操作道具，镜头给手部或道具特写。
对白：B：“一句短中文错误信念台词”
字幕：“短中文字幕，点出误解但不要讲课”
声音：道具声音、环境声

8–12秒：反转证据。道具结果变化，证明错误信念不成立。
对白：A：“一句短中文反转台词”
字幕：“短中文反转字幕”
声音：音乐瞬间收紧或停顿

12–15秒：知识金句。人物看着道具或对方，不看镜头讲课。最后画面定格在道具状态。
对白：A：“一句中文金句，最好12字以内”
字幕：“中文金句 + 评论钩子”
声音：轻微落点声，环境声保留

【正向约束】
人物面部稳定，五官清晰，服装一致，发型一致，动作自然，手部结构正常，口型与中文对白同步，中文字幕清晰，画面稳定，光线自然，镜头运动流畅，道具状态连续，情绪递进明确，不重新开场。

Output ONLY JSON:
{{
  "seedmaker_prompt": "The chronological camera and acting prompt",
  "continuity_notes": "State of the characters, object, setting, emotion, and unresolved thread at the end of the scene",
  "continuity_passport": {{
    "character_identity": "same people identity details",
    "wardrobe": "wardrobe to preserve",
    "location_lock": "single location and spatial logic",
    "lighting_state": "light direction and quality",
    "object_anchor": "core object",
    "object_state_end": "object state at the final frame",
    "emotional_state_end": "character emotion at the final frame",
    "last_frame_description": "exact final composition",
    "next_opening_action": "how the next clip should begin",
    "unresolved_thread": "open dramatic/educational thread",
    "do_not_reset": true
  }},
  "cover_copy": {{"big_title": "short Chinese cover title", "small_subtitle": "short Chinese cover subtitle"}},
  "post_caption": "short Chinese social post caption",
  "hashtags": ["8 Chinese or mixed hashtags"],
  "comment_hook": "one short Chinese question that encourages viewers to comment"
}}"""

        payload = await self._generate_json(
            prompt=prompt,
            schema=self._seedance_production_prompt_schema(),
        )
        normalized_payload = self._normalize_production_prompt_payload(payload)
        normalized_payload["seedmaker_prompt"] = self._ensure_seedance_continuity_instruction(
            seedmaker_prompt=normalized_payload["seedmaker_prompt"],
            episode_number=episode_number,
            previous_video_url=previous_video_url,
        )
        return normalized_payload

    async def _revise_microdrama_scene_script(
        self,
        *,
        topic: str,
        series_plan: dict[str, Any],
        episode_plan: dict[str, Any],
        episode_number: int,
        current_scene_script: dict[str, Any],
        evaluation: dict[str, Any],
        previous_context: str,
    ) -> dict[str, Any]:
        prompt = f"""你是一名中国竖屏微短剧导演 + 教育内容编剧，正在修复一个不合格的中文教育微短剧场景。

Revise the scene script, not the camera prompt. Keep the same episode number and preserve the learning goal, but make the education land through conflict, character action, misunderstanding, consequence, reversal, and a memorable golden line.

Topic:
{topic}

Series Bible:
{json.dumps(series_plan, ensure_ascii=False)}

Episode Plan:
{json.dumps(episode_plan, ensure_ascii=False)}

Previous Episode Continuity:
{previous_context}

Current Scene Script JSON:
{json.dumps(current_scene_script, ensure_ascii=False)}

Quality Evaluation JSON:
{json.dumps(evaluation, ensure_ascii=False)}

Repair rules:
1. Audience-facing content must be Chinese: dialogue, conversations, captions/subtitles, spoken lines, screen text, cover copy, post copy, CTA, and comment hooks.
2. Director-facing fields must be Chinese: visual, action, sound, and emotion.
3. Do not write English dialogue. Do not write English subtitles in the default flow.
4. The Hook (0-3s): Start mid-conflict with a shocking accusation, mistake, emotional pressure, counterintuitive action, or wrong belief.
5. The Wrong Belief (3-8s): Make the wrong belief visible through short Chinese dialogue and a clear, slow action. No textbook explanation.
6. The Reversal Evidence (8-12s): Reveal the actual knowledge point through a prop/object change, consequence, or tiny example.
7. The Golden Line (12-15s): End with one short Chinese golden line plus a Chinese comment hook or cliffhanger.
7. Every time block must include visual, action, dialogue, caption, sound, and emotion.
8. Keep one location, maximum two characters, maximum three shot changes, stable AI-video-feasible actions.
9. Do not use a teacher lecture, generic narrator, long monologue, or English final-video dialogue/subtitles.
10. Use positive constraints only; do not write negative prompts.
11. If this is Episode/Segment 2 or later, continue from previous video continuity. If this is the final Episode/Segment, deliver the knowledge takeaway, memorable Chinese golden line, and implied Chinese comment hook.

Output ONLY JSON:
{{
  "episode_number": {episode_number},
  "episode_title": "title",
  "scene_script": {{
    "0:00-0:03_Hook": {{"visual": "...", "action": "...", "dialogue": "...", "caption": "...", "sound": "...", "emotion": "..."}},
    "0:03-0:08_WrongBelief": {{"visual": "...", "action": "...", "dialogue": "...", "caption": "...", "sound": "...", "emotion": "..."}},
    "0:08-0:12_ReversalEvidence": {{"visual": "...", "action": "...", "dialogue": "...", "caption": "...", "sound": "...", "emotion": "..."}},
    "0:12-0:15_GoldenLine": {{"visual": "...", "action": "...", "dialogue": "...", "caption": "...", "sound": "...", "emotion": "..."}}
  }}
}}"""

        payload = await self._generate_json(
            prompt=prompt,
            schema=self._microdrama_scene_script_schema(),
        )
        return self._normalize_scene_script_payload(payload, episode_number)

    async def _evaluate_episode_prompt(
        self,
        *,
        series_plan: dict[str, Any],
        episode_plan: dict[str, Any],
        episode_payload: dict[str, Any],
        previous_context: str,
        continuity_state: dict[str, Any],
    ) -> dict[str, Any]:
        prompt = f"""You are a strict quality evaluator for a 15-second Chinese-spoken educational microdrama SeedMaker prompt.

Score the episode from 1-10 on each criterion:
1. First-3-second hook strength
2. Short-dialogue tension and naturalness
3. Wrong-belief confrontation
4. Reversal and golden-line payoff
5. Continuity with previous episode
6. SeedMaker video feasibility
7. Avoidance of generic AI explainer style and correct Chinese final-video language

Use the full 1-10 range. Penalize textbook explanation, vague dialogue, a lecture/teacher format, random narrator-driven education, weak first 3 seconds, no clear misconception being challenged, weak reversal, no memorable Chinese golden line, weak continuity, unrealistic human behavior, complex actions, too many shot changes, missing Chinese subtitles/dialogue, location/cast complexity, negative prompts, English audience-facing dialogue/subtitles, or anything that feels like a normal AI explainer.

Hard failure checks:
- The first 3 seconds do not contain conflict, counterintuitive behavior, misunderstanding, accusation, fear, or emotional pressure.
- The build-up does not make the wrong belief visible.
- The scene teaches multiple knowledge points instead of one.
- The payoff does not reveal the educational truth through reversal, consequence, example, or golden line.
- Dialogue sounds like a teacher, textbook, or corporate narrator.
- A long monologue replaces short natural exchange.
- The lesson is delivered as a lecture instead of through story action.
- The scene feels like a lecture or normal explainer.
- No physical object or visible consequence proves the lesson.
- The educational reveal is generic and could fit any topic.
- Character dialogue is not Chinese.
- Subtitles/captions are not Chinese.
- The ending has no Chinese golden line.
- Director-facing scene/camera/appearance/action/sound/continuity/positive constraints are not written in Chinese in the SeedMaker prompt.
- Subtitles/captions, sound, emotion, or visible action are missing from the script.
- The prompt uses negative prompt phrasing instead of positive constraints.
- Actions are too complex for AI video.
- More than two characters are required.
- More than one location is required.
- No clear continuity handoff or continuity_passport exists.
- Segment 2 or later restarts the story instead of continuing from the previous generated video.
- Segment 2 or later is missing this Chinese continuity instruction: 承接上一段视频，保持同一人物、同一服装、同一场景逻辑、同一光线方向、同一道具状态、同一情绪发展，不重新开场。
- The final segment does not deliver the knowledge takeaway, Chinese golden line, and Chinese comment hook.

If any hard failure is true, list it in hard_failures, set must_revise to true, and cap overall_score at 7 even if other criteria are strong.

Series plan JSON:
{json.dumps(series_plan, ensure_ascii=False)}

Episode plan JSON:
{json.dumps(episode_plan, ensure_ascii=False)}

Continuity state JSON:
{json.dumps(continuity_state, ensure_ascii=False)}

Previous context:
{previous_context}

Episode JSON to evaluate:
{json.dumps(episode_payload, ensure_ascii=False)}

Output ONLY a JSON object with this exact shape:
{{
  "overall_score": 1,
  "criterion_scores": {{
    "verbal_hook_strength": 1,
    "dialogue_tension": 1,
    "misconception_confrontation": 1,
    "power_reversal_payoff": 1,
    "continuity_with_previous_episode": 1,
    "seedmaker_conversation_feasibility": 1,
    "avoidance_of_generic_ai_explainer_style": 1
  }},
  "hard_failures": [],
  "must_revise": false,
  "rationale": "brief reason for the score"
}}"""

        payload = await self._generate_json(
            prompt=prompt,
            schema=self._episode_quality_schema(),
        )
        return self._normalize_episode_quality_evaluation(payload)

    async def _revise_episode_prompt(
        self,
        *,
        series_plan: dict[str, Any],
        episode_plan: dict[str, Any],
        episode_payload: dict[str, Any],
        evaluation: dict[str, Any],
        previous_context: str,
        continuity_state: dict[str, Any],
    ) -> dict[str, Any]:
        episode_number = int(episode_payload.get("episode_number") or 0)
        prompt = f"""You are an elite Douyin/TikTok educational microdrama director revising one SeedMaker-ready Chinese educational microdrama episode prompt.

Revise the episode once. Do not create a new episode, do not change the episode number, and do not write prompts for any other episodes.

Improve these specific areas:
- stronger first-3-second conflict hook
- more realistic human feeling
- clearer wrong belief and reversal
- less textbook explanation
- more concrete, slow, visible action
- correct language: Chinese director details and Chinese audience-facing dialogue/subtitles/voice/captions/cover copy/post copy/CTA/comment hook
- less narrator dependence and more visible cause-and-effect
- better continuity with the previous episode
- stronger golden line and comment hook

Preserve the series plan, episode learning goal, 15-second length, 9:16 vertical format, exact 0:00-0:03 / 0:03-0:08 / 0:08-0:12 / 0:12-0:15 timing, and SeedMaker feasibility.
Use positive constraints only. Do not write negative prompts.
Do not write English dialogue or English subtitles in the default flow. If this is Episode/Segment 2 or later, continue from the previous video and preserve characters, clothing, setting, light direction, emotion, object state, and story logic. If this is the final segment, deliver the knowledge takeaway, memorable Chinese golden line, and Chinese comment hook.

Series plan JSON:
{json.dumps(series_plan, ensure_ascii=False)}

Episode plan JSON:
{json.dumps(episode_plan, ensure_ascii=False)}

Continuity state JSON:
{json.dumps(continuity_state, ensure_ascii=False)}

Previous context:
{previous_context}

Original episode JSON:
{json.dumps(episode_payload, ensure_ascii=False)}

Quality evaluation JSON:
{json.dumps(evaluation, ensure_ascii=False)}

Output ONLY a JSON object with this exact shape:
{{
  "episode_number": {episode_number},
  "episode_title": "episode title",
  "script_summary": "what happened and what was taught",
  "continuity_notes": "specific setting, object, visual, narration, and unresolved-thread notes for the next episode",
  "continuity_passport": {{
    "character_identity": "...",
    "wardrobe": "...",
    "location_lock": "...",
    "lighting_state": "...",
    "object_anchor": "...",
    "object_state_end": "...",
    "emotional_state_end": "...",
    "last_frame_description": "...",
    "next_opening_action": "...",
    "unresolved_thread": "...",
    "do_not_reset": true
  }},
  "seedmaker_prompt": "revised master production string",
  "cover_copy": {{"big_title": "short Chinese cover title", "small_subtitle": "short Chinese cover subtitle"}},
  "post_caption": "short Chinese social post caption",
  "hashtags": ["8 Chinese or mixed hashtags"],
  "comment_hook": "one short Chinese comment question"
}}"""

        payload = await self._generate_json(
            prompt=prompt,
            schema=self._episode_prompt_schema(),
        )
        return self._normalize_episode_prompt_payload(payload, episode_number)

    async def _generate_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        if self.provider == "siliconflow":
            return await self._generate_siliconflow_json(prompt)

        return await self._generate_gemini_json(prompt, schema)

    async def _generate_gemini_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        model = self._get_model()
        response = await model.generate_content_async(
            prompt,
            generation_config={
                "response_mime_type": "application/json",
                "response_schema": schema,
            },
        )

        payload = self._parse_json_content(response.text, provider_label="Gemini")
        if not isinstance(payload, dict):
            raise ValueError("Gemini response was not a JSON object")

        return payload

    async def _generate_siliconflow_json(self, prompt: str) -> dict[str, Any]:
        logger.info("SiliconFlow request started")
        response = await self._create_siliconflow_completion(prompt)
        logger.info("SiliconFlow response received")

        content = response.choices[0].message.content
        payload = self._parse_json_content(content, provider_label="SiliconFlow")
        if not isinstance(payload, dict):
            raise ValueError("SiliconFlow response was not a JSON object")

        return payload

    async def _create_siliconflow_completion(self, prompt: str) -> Any:
        client = self._get_siliconflow_client()
        return await asyncio.to_thread(
            client.chat.completions.create,
            model=self._siliconflow_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You output only valid JSON. Do not include markdown, "
                        "code fences, comments, or explanatory text."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )

    def _get_siliconflow_client(self) -> Any:
        if self._siliconflow_client is not None:
            return self._siliconflow_client

        api_key = os.getenv("SILICONFLOW_API_KEY")
        if not api_key:
            raise RuntimeError("SILICONFLOW_API_KEY is not set")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Failed to import OpenAI SDK") from exc

        self._siliconflow_client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.com/v1"),
        )
        return self._siliconflow_client

    def _parse_json_content(self, content: Any, *, provider_label: str) -> Any:
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{provider_label} response content was empty")

        cleaned_content = self._strip_json_code_fence(content)
        try:
            payload = json.loads(cleaned_content)
        except json.JSONDecodeError as exc:
            logger.exception("JSON parse failed for %s response", provider_label)
            raise ValueError(
                f"{provider_label} JSON parse failed: {exc.msg} at line {exc.lineno} column {exc.colno}"
            ) from exc

        logger.info("JSON parsed successfully for %s response", provider_label)
        return payload

    def _strip_json_code_fence(self, content: str) -> str:
        stripped = content.strip()
        if not stripped.startswith("```"):
            return stripped

        lines = stripped.splitlines()
        if not lines:
            return stripped

        first_line = lines[0].strip().lower()
        if first_line not in {"```", "```json"}:
            return stripped

        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()

        return "\n".join(lines[1:]).strip()

    def _provider_label(self) -> str:
        if self.provider == "siliconflow":
            return "SiliconFlow"

        return "Gemini"

    def _episode_prompt_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "episode_number": {"type": "integer"},
                "episode_title": {"type": "string"},
                "script_summary": {"type": "string"},
                "continuity_notes": {"type": "string"},
                "continuity_passport": {"type": "object"},
                "seedmaker_prompt": {"type": "string"},
                "scene_script": {"type": "object"},
                "cover_copy": {"type": "object"},
                "post_caption": {"type": "string"},
                "hashtags": {"type": "array", "items": {"type": "string"}},
                "comment_hook": {"type": "string"},
            },
            "required": [
                "episode_number",
                "episode_title",
                "script_summary",
                "continuity_notes",
                "seedmaker_prompt",
            ],
        }

    def _microdrama_scene_script_schema(self) -> dict[str, Any]:
        beat_schema = {
            "type": "object",
            "properties": {
                "visual": {"type": "string"},
                "action": {"type": "string"},
                "dialogue": {"type": "string"},
                "caption": {"type": "string"},
                "sound": {"type": "string"},
                "emotion": {"type": "string"},
            },
            "required": ["visual", "action", "dialogue", "caption", "sound", "emotion"],
        }
        return {
            "type": "object",
            "properties": {
                "episode_number": {"type": "integer"},
                "episode_title": {"type": "string"},
                "scene_script": {
                    "type": "object",
                    "properties": {
                        "0:00-0:03_Hook": beat_schema,
                        "0:03-0:08_WrongBelief": beat_schema,
                        "0:08-0:12_ReversalEvidence": beat_schema,
                        "0:12-0:15_GoldenLine": beat_schema,
                    },
                    "required": [
                        "0:00-0:03_Hook",
                        "0:03-0:08_WrongBelief",
                        "0:08-0:12_ReversalEvidence",
                        "0:12-0:15_GoldenLine",
                    ],
                },
            },
            "required": [
                "episode_number",
                "episode_title",
                "scene_script",
            ],
        }

    def _seedance_production_prompt_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "seedmaker_prompt": {"type": "string"},
                "continuity_notes": {"type": "string"},
                "continuity_passport": {
                    "type": "object",
                    "properties": {
                        "character_identity": {"type": "string"},
                        "wardrobe": {"type": "string"},
                        "location_lock": {"type": "string"},
                        "lighting_state": {"type": "string"},
                        "object_anchor": {"type": "string"},
                        "object_state_end": {"type": "string"},
                        "emotional_state_end": {"type": "string"},
                        "last_frame_description": {"type": "string"},
                        "next_opening_action": {"type": "string"},
                        "unresolved_thread": {"type": "string"},
                        "do_not_reset": {"type": "boolean"},
                    },
                    "required": [
                        "character_identity",
                        "wardrobe",
                        "location_lock",
                        "lighting_state",
                        "object_anchor",
                        "object_state_end",
                        "emotional_state_end",
                        "last_frame_description",
                        "next_opening_action",
                        "unresolved_thread",
                        "do_not_reset",
                    ],
                },
                "cover_copy": {
                    "type": "object",
                    "properties": {
                        "big_title": {"type": "string"},
                        "small_subtitle": {"type": "string"},
                    },
                    "required": ["big_title", "small_subtitle"],
                },
                "post_caption": {"type": "string"},
                "hashtags": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "comment_hook": {"type": "string"},
            },
            "required": [
                "seedmaker_prompt",
                "continuity_notes",
                "continuity_passport",
                "cover_copy",
                "post_caption",
                "hashtags",
                "comment_hook",
            ],
        }

    def _episode_quality_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "overall_score": {"type": "number"},
                "criterion_scores": {
                    "type": "object",
                    "properties": {
                        "verbal_hook_strength": {"type": "number"},
                        "dialogue_tension": {"type": "number"},
                        "misconception_confrontation": {"type": "number"},
                        "power_reversal_payoff": {"type": "number"},
                        "continuity_with_previous_episode": {"type": "number"},
                        "seedmaker_conversation_feasibility": {"type": "number"},
                        "avoidance_of_generic_ai_explainer_style": {"type": "number"},
                    },
                    "required": [
                        "verbal_hook_strength",
                        "dialogue_tension",
                        "misconception_confrontation",
                        "power_reversal_payoff",
                        "continuity_with_previous_episode",
                        "seedmaker_conversation_feasibility",
                        "avoidance_of_generic_ai_explainer_style",
                    ],
                },
                "hard_failures": {
                    "type": "array",
                    "items": {"type": "string"},
                },
                "must_revise": {"type": "boolean"},
                "rationale": {"type": "string"},
            },
            "required": [
                "overall_score",
                "criterion_scores",
                "hard_failures",
                "must_revise",
                "rationale",
            ],
        }

    def _normalize_episode_prompt_payload(
        self,
        payload: dict[str, Any],
        episode_number: int,
    ) -> dict[str, Any]:
        for key in ("episode_title", "script_summary", "continuity_notes", "seedmaker_prompt"):
            value = payload.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Gemini episode response did not include {key}")
            payload[key] = value.strip()

        if int(payload.get("episode_number") or 0) != episode_number:
            raise ValueError("Gemini episode response did not match the requested episode number")

        cover_copy = payload.get("cover_copy")
        if isinstance(cover_copy, dict):
            for key in ("big_title", "small_subtitle"):
                value = cover_copy.get(key)
                if isinstance(value, str):
                    cover_copy[key] = value.strip()

        for key in ("post_caption", "comment_hook"):
            value = payload.get(key)
            if isinstance(value, str):
                payload[key] = value.strip()

        hashtags = payload.get("hashtags")
        if isinstance(hashtags, list):
            payload["hashtags"] = [
                hashtag.strip()
                for hashtag in hashtags
                if isinstance(hashtag, str) and hashtag.strip()
            ]

        return payload

    def _normalize_scene_script_payload(
        self,
        payload: dict[str, Any],
        episode_number: int,
    ) -> dict[str, Any]:
        if int(payload.get("episode_number") or 0) != episode_number:
            raise ValueError("Gemini scene script did not match the requested episode number")

        for key in ("episode_title",):
            value = payload.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Gemini scene script did not include {key}")
            payload[key] = value.strip()

        scene_script = payload.get("scene_script")
        if not isinstance(scene_script, dict):
            raise ValueError("Gemini scene script did not include scene_script")

        if "0:03-0:08_WrongBelief" not in scene_script and "0:03-0:10_Buildup" in scene_script:
            scene_script["0:03-0:08_WrongBelief"] = scene_script["0:03-0:10_Buildup"]
        if (
            "0:08-0:12_ReversalEvidence" not in scene_script
            and "0:10-0:15_Payoff" in scene_script
        ):
            scene_script["0:08-0:12_ReversalEvidence"] = scene_script["0:10-0:15_Payoff"]
        if "0:12-0:15_GoldenLine" not in scene_script and "0:10-0:15_Payoff" in scene_script:
            scene_script["0:12-0:15_GoldenLine"] = scene_script["0:10-0:15_Payoff"]

        for beat in (
            "0:00-0:03_Hook",
            "0:03-0:08_WrongBelief",
            "0:08-0:12_ReversalEvidence",
            "0:12-0:15_GoldenLine",
        ):
            beat_payload = scene_script.get(beat)
            if not isinstance(beat_payload, dict):
                raise ValueError(f"Gemini scene script did not include {beat}")
            if "action" not in beat_payload and "action_event" in beat_payload:
                beat_payload["action"] = beat_payload["action_event"]
            for key in ("visual", "action", "dialogue", "caption", "sound", "emotion"):
                value = beat_payload.get(key)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Gemini scene script did not include {beat}.{key}")
                beat_payload[key] = value.strip()

        return payload

    def _normalize_production_prompt_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        for key in ("seedmaker_prompt", "continuity_notes", "post_caption", "comment_hook"):
            value = payload.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Gemini production prompt did not include {key}")
            payload[key] = value.strip()

        payload["continuity_passport"] = self._normalize_continuity_passport(
            payload.get("continuity_passport"),
            fallback_notes=payload["continuity_notes"],
        )

        cover_copy = payload.get("cover_copy")
        if not isinstance(cover_copy, dict):
            raise ValueError("Gemini production prompt did not include cover_copy")
        for key in ("big_title", "small_subtitle"):
            value = cover_copy.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Gemini production prompt did not include cover_copy.{key}")
            cover_copy[key] = value.strip()

        hashtags = payload.get("hashtags")
        if not isinstance(hashtags, list):
            raise ValueError("Gemini production prompt did not include hashtags")
        normalized_hashtags = [
            hashtag.strip()
            for hashtag in hashtags
            if isinstance(hashtag, str) and hashtag.strip()
        ]
        if not normalized_hashtags:
            raise ValueError("Gemini production prompt did not include usable hashtags")
        default_hashtags = [
            "#知识短剧",
            "#教育微短剧",
            "#涨知识",
            "#抖音短剧",
            "#TikTok学习",
            "#Reels",
            "#Shorts",
            "#冷知识",
        ]
        for hashtag in default_hashtags:
            if len(normalized_hashtags) >= 8:
                break
            if hashtag not in normalized_hashtags:
                normalized_hashtags.append(hashtag)
        payload["hashtags"] = normalized_hashtags[:8]

        return payload

    def _normalize_continuity_passport(
        self,
        value: Any,
        *,
        fallback_notes: str,
    ) -> dict[str, Any]:
        passport = value if isinstance(value, dict) else {}
        defaults: dict[str, Any] = {
            "character_identity": fallback_notes,
            "wardrobe": fallback_notes,
            "location_lock": fallback_notes,
            "lighting_state": fallback_notes,
            "object_anchor": fallback_notes,
            "object_state_end": fallback_notes,
            "emotional_state_end": fallback_notes,
            "last_frame_description": fallback_notes,
            "next_opening_action": "承接上一段最后一帧的动作继续，不重新开场。",
            "unresolved_thread": fallback_notes,
            "do_not_reset": True,
        }
        normalized: dict[str, Any] = {}
        for key, default in defaults.items():
            if key == "do_not_reset":
                normalized[key] = bool(passport.get(key, default))
                continue
            raw = passport.get(key)
            normalized[key] = raw.strip() if isinstance(raw, str) and raw.strip() else default
        return normalized

    def _ensure_seedance_continuity_instruction(
        self,
        *,
        seedmaker_prompt: str,
        episode_number: int,
        previous_video_url: str | None,
    ) -> str:
        if episode_number <= 1:
            return seedmaker_prompt

        continuity_line = (
            "承接上一段视频，保持同一人物、同一服装、同一场景逻辑、同一光线方向、"
            "同一道具状态、同一情绪发展，不重新开场。"
        )
        reference_line = (
            "@上一段视频用于参考人物外观、服装、场景光影、镜头节奏、情绪状态和最后一帧构图，"
            "不改变人物身份，不重新开场。"
        )
        additions = []
        if continuity_line not in seedmaker_prompt:
            additions.append(continuity_line)
        if previous_video_url and reference_line not in seedmaker_prompt:
            additions.append(reference_line)

        if not additions:
            return seedmaker_prompt

        return "【承接要求】\n" + "\n".join(additions) + "\n\n" + seedmaker_prompt

    def _compose_episode_prompt_payload(
        self,
        *,
        scene_script: dict[str, Any],
        production_payload: dict[str, Any],
        episode_number: int,
    ) -> dict[str, Any]:
        production_notes = self._string_or_default(
            production_payload.get("continuity_notes"),
            "Carry forward the final power dynamic, character emotion, and unresolved conversational pressure.",
        )
        script_beats = scene_script["scene_script"]
        hook_dialogue = self._string_or_default(
            script_beats.get("0:00-0:03_Hook", {}).get("dialogue"),
            "",
        )
        payoff_dialogue = self._string_or_default(
            script_beats.get("0:12-0:15_GoldenLine", {}).get("dialogue")
            or script_beats.get("0:10-0:15_Payoff", {}).get("dialogue"),
            "",
        )
        payload = {
            "episode_number": episode_number,
            "episode_title": scene_script["episode_title"],
            "dramatic_question": hook_dialogue,
            "scene_script": script_beats,
            "educational_reveal": payoff_dialogue,
            "script_summary": self._build_scene_script_summary(scene_script),
            "continuity_notes": production_notes,
            "continuity_passport": production_payload.get("continuity_passport"),
            "seedmaker_prompt": production_payload["seedmaker_prompt"],
            "cover_copy": production_payload.get("cover_copy"),
            "post_caption": production_payload.get("post_caption"),
            "hashtags": production_payload.get("hashtags"),
            "comment_hook": production_payload.get("comment_hook"),
        }
        return self._normalize_episode_prompt_payload(payload, episode_number)

    def _build_scene_script_summary(self, scene_script: dict[str, Any]) -> str:
        beats = scene_script.get("scene_script", {})
        first_beat = beats.get("0:00-0:03_Hook", {}) if isinstance(beats, dict) else {}
        payoff_beat = (
            beats.get("0:12-0:15_GoldenLine", {})
            or beats.get("0:10-0:15_Payoff", {})
            if isinstance(beats, dict)
            else {}
        )
        hook = self._string_or_default(first_beat.get("dialogue"), "")
        payoff = self._string_or_default(payoff_beat.get("dialogue"), "")
        if hook and payoff:
            return f"Hook: {hook} Payoff: {payoff}"
        if payoff:
            return payoff
        if hook:
            return hook
        return self._string_or_default(
            scene_script.get("episode_title"),
            "A tense Chinese microdrama turns a wrong belief into a story-driven educational payoff.",
        )

    def _build_previous_context(
        self,
        *,
        previous_episode_script: str | None,
        previous_video_url: str | None,
        continuity_state: dict[str, Any] | None = None,
    ) -> str:
        continuity_state = continuity_state or {}
        latest_passport = continuity_state.get("latest_continuity_passport")
        if not isinstance(latest_passport, dict):
            history = continuity_state.get("episode_history")
            if isinstance(history, list) and history:
                last_history = history[-1]
                if isinstance(last_history, dict) and isinstance(
                    last_history.get("continuity_passport"),
                    dict,
                ):
                    latest_passport = last_history["continuity_passport"]

        passport_note = ""
        if isinstance(latest_passport, dict):
            passport_note = (
                "\n\nStructured continuity_passport to inherit exactly:\n"
                f"{json.dumps(latest_passport, ensure_ascii=False)}"
            )

        if previous_episode_script:
            return (
                f"Previous episode script:\n{previous_episode_script}\n\n"
                f"Previous episode video URL: {previous_video_url or 'not available'}"
                f"{passport_note}"
            )

        return (
            "No previous episode. This is Episode 1. Establish the story world, "
            "the central emotional pressure, and a precise final-state handoff."
            f"{passport_note}"
        )

    def _normalize_episode_quality_evaluation(self, payload: dict[str, Any]) -> dict[str, Any]:
        criterion_scores = payload.get("criterion_scores")
        if not isinstance(criterion_scores, dict):
            raise ValueError("Gemini quality evaluation did not include criterion_scores")

        overall_score = self._score_from_payload(payload, "overall_score")
        raw_hard_failures = payload.get("hard_failures")
        if not isinstance(raw_hard_failures, list):
            raise ValueError("Gemini quality evaluation did not include hard_failures")

        hard_failures = [
            failure.strip()
            for failure in raw_hard_failures
            if isinstance(failure, str) and failure.strip()
        ]
        must_revise = bool(payload.get("must_revise")) or bool(hard_failures)
        if hard_failures:
            overall_score = min(overall_score, 7)

        normalized_scores = {
            "verbal_hook_strength": self._score_from_payload(
                criterion_scores,
                "verbal_hook_strength",
            ),
            "dialogue_tension": self._score_from_payload(criterion_scores, "dialogue_tension"),
            "misconception_confrontation": self._score_from_payload(
                criterion_scores,
                "misconception_confrontation",
            ),
            "power_reversal_payoff": self._score_from_payload(
                criterion_scores,
                "power_reversal_payoff",
            ),
            "continuity_with_previous_episode": self._score_from_payload(
                criterion_scores,
                "continuity_with_previous_episode",
            ),
            "seedmaker_conversation_feasibility": self._score_from_payload(
                criterion_scores,
                "seedmaker_conversation_feasibility",
            ),
            "avoidance_of_generic_ai_explainer_style": self._score_from_payload(
                criterion_scores,
                "avoidance_of_generic_ai_explainer_style",
            ),
        }
        rationale = payload.get("rationale")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("Gemini quality evaluation did not include rationale")

        return {
            "overall_score": overall_score,
            "criterion_scores": normalized_scores,
            "hard_failures": hard_failures,
            "must_revise": must_revise or overall_score < 8,
            "rationale": rationale.strip(),
        }

    def _normalize_generated_series_episodes(
        self,
        *,
        payload: dict[str, Any],
        topic: str,
        episode_count: int,
        audience_level: str,
        style_intensity: str,
        language: str,
    ) -> list[dict[str, Any]]:
        raw_episodes = payload.get("episodes")
        if not isinstance(raw_episodes, list):
            raw_episodes = payload.get("episode_plans")
        if not isinstance(raw_episodes, list):
            raw_episodes = []

        episodes = [
            episode
            for episode in raw_episodes
            if isinstance(episode, dict)
        ]

        if len(episodes) > episode_count:
            logger.warning(
                "%s returned %s series episodes for requested episode_count=%s; trimming extras",
                self._provider_label(),
                len(episodes),
                episode_count,
            )
            episodes = episodes[:episode_count]

        if len(episodes) < episode_count:
            logger.warning(
                "%s returned %s series episodes for requested episode_count=%s; filling missing plans",
                self._provider_label(),
                len(episodes),
                episode_count,
            )
            fallback = self._build_fallback_series_plan(
                topic=topic,
                episode_count=episode_count,
                audience_level=audience_level,
                style_intensity=style_intensity,
                language=language,
            )
            fallback_episodes = fallback["episodes"]
            episodes.extend(fallback_episodes[len(episodes):episode_count])

        normalized = []
        for index, episode in enumerate(episodes[:episode_count], start=1):
            episode = {**episode}
            episode["episode_number"] = index
            normalized.append(self._normalize_series_episode_plan(episode))

        if len(normalized) != episode_count:
            raise ValueError(
                f"{self._provider_label()} series plan could not be normalized to the requested episode count"
            )

        payload["episodes"] = normalized
        return normalized

    def _episode_needs_revision(self, evaluation: dict[str, Any]) -> bool:
        return bool(evaluation.get("must_revise")) or int(evaluation.get("overall_score") or 0) < 8

    def _score_from_payload(self, payload: dict[str, Any], key: str) -> int:
        value = payload.get(key)
        if not isinstance(value, (int, float)):
            raise ValueError(f"Gemini quality evaluation did not include numeric {key}")

        return max(1, min(10, round(float(value))))

    def _fallback_enabled(self) -> bool:
        return os.getenv("GEMINI_ENABLE_FALLBACK_PROMPT", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }

    def _episode_plan_from_series_plan(
        self,
        series_plan: dict[str, Any],
        episode_number: int,
    ) -> dict[str, Any]:
        episode_plans = series_plan.get("episode_plans")
        if not isinstance(episode_plans, list):
            episode_plans = series_plan.get("episodes")
        if not isinstance(episode_plans, list):
            raise ValueError("Series plan is missing episodes")

        for episode_plan in episode_plans:
            if not isinstance(episode_plan, dict):
                continue
            if int(episode_plan.get("episode_number") or 0) == episode_number:
                return self._normalize_series_episode_plan(episode_plan)

        raise ValueError(f"Series plan is missing episode {episode_number}")

    def _normalize_series_episode_plan(self, episode_plan: dict[str, Any]) -> dict[str, Any]:
        payoff = (
            episode_plan.get("cliffhanger_or_payoff")
            or episode_plan.get("ending_beat")
            or episode_plan.get("continuity_bridge")
            or ""
        )
        script_summary = episode_plan.get("script_summary") or payoff
        ending_beat = episode_plan.get("ending_beat") or payoff
        continuity_bridge = episode_plan.get("continuity_bridge") or ending_beat
        return {
            "episode_number": episode_plan.get("episode_number"),
            "episode_title": episode_plan.get("episode_title")
            or episode_plan.get("title")
            or "",
            "learning_goal": episode_plan.get("learning_goal") or "",
            "emotional_goal": episode_plan.get("emotional_goal") or "",
            "dramatic_conflict": episode_plan.get("dramatic_conflict") or "",
            "visual_hook": episode_plan.get("visual_hook") or "",
            "script_summary": script_summary,
            "ending_beat": ending_beat,
            "continuity_bridge": continuity_bridge,
            "cliffhanger_or_payoff": payoff,
        }

    def _string_or_default(self, value: Any, default: str) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip()

        return default

    def _build_fallback_prompt(self, topic: str) -> str:
        return (
            "15秒，9:16竖屏，写实教育微短剧风格，真实手机电影质感，轻微手持镜头，自然光，人物面部稳定，服装一致，动作自然，口型与中文对白同步，中文字幕清晰位于画面下三分之一。\n\n"
            "【承接要求】\n这是第一段，建立人物、场景、道具、错误信念和第一冲突。\n\n"
            "【人物】\n角色A：25岁左右，疲惫但敏锐，灰色帽衫，语速短促，情绪压着火。\n角色B：25岁左右，固执防御，深色外套，急着证明自己没错。\n\n"
            f"【场景】\n一间真实凌乱的书桌旁，不换地点。\n核心道具：桌上一件能代表“{topic}”的可触摸物件，状态会发生清楚变化。\n\n"
            "【镜头与剧情】\n"
            f"0–3秒：手持近景，角色A把核心道具推到角色B面前，物件发出一声闷响。对白：A：“你看，你把它弄反了。” 字幕：“你把它弄反了” 声音：物件碰桌声、紧张呼吸声。\n"
            f"3–8秒：手部特写，角色B按最直觉的错误理解操作道具，结果越弄越乱。对白：B：“这不是一直都这样吗？” 字幕：“错误信念：看起来越直觉越危险” 声音：轻微摩擦声、房间底噪。\n"
            f"8–12秒：道具状态突然显出反向证据，角色A停住B的手。对白：A：“错就错在这一步。” 字幕：“证据已经变了” 声音：音乐短暂停顿。\n"
            f"12–15秒：镜头停在道具最终状态，角色A看着道具说金句。对白：A：“看变化，别猜。” 字幕：“看变化，别猜。你刚才也信了吗？” 声音：轻微落点声、环境声保留。\n\n"
            "【正向约束】\n人物面部稳定，五官清晰，服装一致，发型一致，动作自然，手部结构正常，口型与中文对白同步，中文字幕清晰，画面稳定，光线自然，镜头运动流畅，道具状态连续，情绪递进明确。\n\n"
            f"封面文案：大标题“看变化，别猜”，小标题“15秒看懂{topic}”。\n"
            f"发布文案：一个道具、一场争执，把{topic}讲明白。\n"
            "#知识短剧 #教育微短剧 #涨知识 #抖音短剧 #TikTok学习 #Reels #Shorts #冷知识\n"
            "评论钩子：你第一眼也判断错了吗？"
        )

    def _build_fallback_series_plan(
        self,
        *,
        topic: str,
        episode_count: int,
        audience_level: str,
        style_intensity: str,
        language: str,
    ) -> dict[str, Any]:
        episode_plans = []
        for index in range(1, episode_count + 1):
            if index == 1:
                conflict = f"关于 {topic} 的熟悉直觉被一个可见后果当场打破。"
                ending = "第一次反转证明简单解释不够。"
                bridge = "保留同一道具、粗粝手持镜头质感和未解决的矛盾。"
            elif index == episode_count:
                conflict = f"{topic} 最后缺失的一块必须解决矛盾，同时保留反直觉感。"
                ending = "知识 payoff 落地，并重新解释开头的冲突钩子。"
                bridge = "以被解决的视觉母题结束，让最终画面成为系列记忆点。"
            else:
                conflict = f"围绕 {topic} 的矛盾通过一次具体可见测试升级。"
                ending = "新线索出现，把观众推向下一集。"
                bridge = "承接同一场景、道具位置、光线和新线索。"

            episode_plans.append(
                {
                    "episode_number": index,
                    "episode_title": f"{topic}：第{index}段",
                    "learning_goal": f"用一个具体可见的变化讲清 {topic} 的一个关键点。",
                    "emotional_goal": "压力中的好奇，最后通过视觉反转获得清晰。",
                    "dramatic_conflict": conflict,
                    "visual_hook": f"一个代表 {topic} 的触感道具出现反常变化。",
                    "script_summary": "用前3秒冲突钩子、可见错误信念、中文对白/字幕和中文金句，把戏剧问题变成一个清晰学习点。",
                    "ending_beat": ending,
                    "continuity_bridge": bridge,
                    "cliffhanger_or_payoff": ending,
                }
            )

        return {
            "series_title": f"{topic}：15秒反转",
            "logline": f"一部中文教育微短剧，让 {topic} 从争执开始，通过可见后果讲明白。",
            "topic": topic,
            "episode_count": episode_count,
            "audience_level": audience_level,
            "style_intensity": style_intensity,
            "language": language,
            "lesson_to_drama_plan": {
                "core_concept": f"{topic} 的核心机制",
                "wrong_belief": f"把 {topic} 当成直觉上显而易见的事",
                "visible_test": "用同一个道具做一次可见测试",
                "human_stakes": "角色因为错误判断面临即时尴尬或损失",
                "object_anchor": "桌面上的触感核心道具",
                "world": "一个真实的日常房间",
                "character_pair": "一名急着纠错的人和一名固执误判的人",
                "recurring_visual_motif": "同一物件每集发生一个状态变化",
            },
            "core_learning_outcome": f"观众通过可见后果理解 {topic} 的核心机制。",
            "main_character_or_visual_anchor": "一个反复出现的触感道具和同一处真实凌乱空间。",
            "world": "一个狭小真实的日常空间，压力通过手、物件和实用光表现。",
            "visual_bible": "导演控制信息用中文：同一9:16竖屏手持空间，实用光源，触感核心物件，不完美真实构图，克制演员数量；观众看到和听到的对白、字幕、封面、发布文案和CTA全部用中文。",
            "emotional_arc": "冲突钩子、错误信念、升级、反转、中文金句和评论钩子。",
            "recurring_visual_motif": "同一物件每集带着一个可见变化回到画面。",
            "central_conflict": f"关于 {topic} 看似显而易见的判断，一被测试就失效。",
            "episodes": episode_plans,
            "episode_plans": episode_plans,
            "continuity_rules": [
                "保持一个连续的9:16竖屏视觉世界。",
                "使用粗粝手持真实感、可见纹理和不完美构图。",
                "导演控制信息、观众对白、字幕、口播、封面、发布文案和CTA全部用中文。",
                "承接上一集最后的道具状态。",
            ],
        }

    def _build_fallback_episode_prompt(
        self,
        *,
        series_plan: dict[str, Any],
        episode_plan: dict[str, Any],
        episode_number: int,
        previous_episode_script: str | None,
        previous_video_url: str | None,
        continuity_state: dict[str, Any],
    ) -> dict[str, Any]:
        topic = self._string_or_default(series_plan.get("topic"), "这个主题")
        title = self._string_or_default(episode_plan.get("episode_title"), f"第{episode_number}段")
        learning_goal = self._string_or_default(
            episode_plan.get("learning_goal"),
            f"用可见后果讲清 {topic} 的一个具体知识点。",
        )
        conflict = self._string_or_default(
            episode_plan.get("dramatic_conflict"),
            f"一个可见矛盾让 {topic} 变得紧迫。",
        )
        ending = self._string_or_default(
            episode_plan.get("ending_beat"),
            "以清楚反转或悬念收尾。",
        )
        previous_reference = (
            f"@上一段视频用于参考人物外观、服装、场景光影、镜头节奏、情绪状态和最后一帧构图，不改变人物身份，不重新开场：{previous_video_url}。 "
            if previous_video_url
            else ""
        )
        scene_script = {
            "0:00-0:03_Hook": {
                "visual": "同一个真实竖屏场景里的手持近景，实用光打在角色紧张的脸上。",
                "action": "角色A在争吵中把核心道具推到角色B面前，动作慢而清楚。",
                "dialogue": f"你刚才的判断，把{topic}弄反了。",
                "caption": f"你把{topic}弄反了",
                "sound": "门被推响，紧张房间底噪，近距离呼吸声",
                "emotion": "愤怒指责、公开压力、无处后退",
            },
            "0:03-0:08_WrongBelief": {
                "visual": "过肩反应镜头，同一房间，两人之间只有一个触感物件。",
                "action": f"角色B按错误理解操作道具，让冲突背后的错误假设显出来：{conflict}",
                "dialogue": f"大家不都这么理解{topic}吗？",
                "caption": "错误信念露出来了",
                "sound": "物件摩擦声，短促吸气，微弱紧张节奏",
                "emotion": "轻蔑升高、防御性确定、旁观者震惊",
            },
            "0:08-0:12_ReversalEvidence": {
                "visual": "物件和主角克制表情的极近特写，反转落下时画面停稳。",
                "action": f"角色A指向准确可见的变化点，房间安静下来：{ending}",
                "dialogue": "不对，证据变了。",
                "caption": "证据变了",
                "sound": "环境声瞬间降低，轻微落点声，音乐停在最后一个词",
                "emotion": "克制笃定、对手失势、权力关系反转",
            },
            "0:12-0:15_GoldenLine": {
                "visual": "最后定格在道具最终状态，人物看着道具，不看镜头讲课。",
                "action": f"角色A用一句短金句把 {topic} 的知识落点压住。",
                "dialogue": "看变化，别猜。",
                "caption": "看变化，别猜。你刚才也信了吗？",
                "sound": "轻微落点声，环境声保留",
                "emotion": "恍然大悟、张力收束、留下追问",
            },
        }

        continuity_passport = {
            "character_identity": f"同一对围绕 {topic} 争执的角色：角色A负责纠错，角色B坚持错误直觉。",
            "wardrobe": "角色A灰色休闲上衣，角色B深色外套，后续保持一致。",
            "location_lock": self._string_or_default(series_plan.get("world"), "同一处真实日常空间"),
            "lighting_state": "自然侧光加室内实用光，光线方向保持一致。",
            "object_anchor": f"代表 {topic} 的核心触感道具。",
            "object_state_end": f"道具停在能证明 {topic} 的变化状态上。",
            "emotional_state_end": "角色A压住怒气变得笃定，角色B开始动摇但还没完全服气。",
            "last_frame_description": "最后一帧定格在核心道具状态，人物表情在画面边缘可见。",
            "next_opening_action": "下一段直接从角色B伸手再次碰道具或追问开始。",
            "unresolved_thread": f"{topic} 的错误直觉还没有完全被角色B接受。",
            "do_not_reset": True,
        }

        seedmaker_prompt = (
            "15秒，9:16竖屏，写实教育微短剧风格，真实手机电影质感，轻微手持镜头，自然光，人物面部稳定，服装一致，动作自然，口型与中文对白同步，中文字幕清晰位于画面下三分之一。\n\n"
            "【承接要求】\n"
            + (
                "这是第一段，建立人物、场景、道具、错误信念和第一冲突。\n"
                if episode_number == 1
                else "承接上一段视频，保持同一人物、同一服装、同一场景逻辑、同一光线方向、同一道具状态、同一情绪发展，不重新开场。上一段视频用于参考人物外观、服装、场景光影、镜头节奏、情绪状态和最后一帧构图。\n"
            )
            + previous_reference
            + "\n【人物】\n"
            "角色A：25岁左右，灰色休闲上衣，眼神压着火，说话短促，负责指出错误。\n"
            "角色B：25岁左右，深色外套，表情防御，语气固执，代表错误信念。\n\n"
            f"【场景】\n{self._string_or_default(series_plan.get('world'), '同一处真实日常空间')}，不换地点。\n"
            f"核心道具：{continuity_passport['object_anchor']}\n\n"
            "【镜头与剧情】\n"
            f"0–3秒：{scene_script['0:00-0:03_Hook']['visual']} {scene_script['0:00-0:03_Hook']['action']} 对白：A：“{scene_script['0:00-0:03_Hook']['dialogue']}” 字幕：“{scene_script['0:00-0:03_Hook']['caption']}” 声音：{scene_script['0:00-0:03_Hook']['sound']}\n"
            f"3–8秒：{scene_script['0:03-0:08_WrongBelief']['visual']} {scene_script['0:03-0:08_WrongBelief']['action']} 对白：B：“{scene_script['0:03-0:08_WrongBelief']['dialogue']}” 字幕：“{scene_script['0:03-0:08_WrongBelief']['caption']}” 声音：{scene_script['0:03-0:08_WrongBelief']['sound']}\n"
            f"8–12秒：{scene_script['0:08-0:12_ReversalEvidence']['visual']} {scene_script['0:08-0:12_ReversalEvidence']['action']} 对白：A：“{scene_script['0:08-0:12_ReversalEvidence']['dialogue']}” 字幕：“{scene_script['0:08-0:12_ReversalEvidence']['caption']}” 声音：{scene_script['0:08-0:12_ReversalEvidence']['sound']}\n"
            f"12–15秒：{scene_script['0:12-0:15_GoldenLine']['visual']} {scene_script['0:12-0:15_GoldenLine']['action']} 对白：A：“{scene_script['0:12-0:15_GoldenLine']['dialogue']}” 字幕：“{scene_script['0:12-0:15_GoldenLine']['caption']}” 声音：{scene_script['0:12-0:15_GoldenLine']['sound']}\n\n"
            "【正向约束】\n"
            "人物面部稳定，五官清晰，服装一致，发型一致，动作自然，手部结构正常，口型与中文对白同步，中文字幕清晰，画面稳定，光线自然，镜头运动流畅，道具状态连续，情绪递进明确，不重新开场。\n\n"
            f"封面文案：大标题“看变化，别猜”，小标题“{title}”。\n"
            f"发布文案：15秒中文微短剧，把 {topic} 讲成一场可见的争执。\n"
            "#知识短剧 #教育微短剧 #涨知识 #抖音短剧 #TikTok学习 #Reels #Shorts #冷知识\n"
            "评论钩子：你刚才也信了哪个错误直觉？"
        )

        fallback_evaluation = {
            "overall_score": 8,
            "criterion_scores": {
                "verbal_hook_strength": 8,
                "dialogue_tension": 8,
                "misconception_confrontation": 8,
                "power_reversal_payoff": 8,
                "continuity_with_previous_episode": 8,
                "seedmaker_conversation_feasibility": 8,
                "avoidance_of_generic_ai_explainer_style": 8,
            },
            "hard_failures": [],
            "must_revise": False,
            "rationale": "Fallback prompt uses the Chinese story-driven microdrama structure without live Gemini scoring.",
        }

        return {
            "episode_number": episode_number,
            "episode_title": title,
            "script_summary": (
                f"第 {episode_number} 集用指责开场，暴露关于 {topic} 的错误信念，"
                f"并用中文金句收束：{learning_goal}"
            ),
            "dramatic_question": scene_script["0:00-0:03_Hook"]["dialogue"],
            "scene_script": scene_script,
            "educational_reveal": scene_script["0:12-0:15_GoldenLine"]["dialogue"],
            "continuity_passport": continuity_passport,
            "seedmaker_prompt": seedmaker_prompt,
            "cover_copy": {
                "big_title": "看变化，别猜",
                "small_subtitle": f"15秒看懂{topic}",
            },
            "post_caption": f"一场争执，把 {topic} 讲明白。",
            "hashtags": [
                "#知识短剧",
                "#教育微短剧",
                "#涨知识",
                "#抖音短剧",
                "#TikTok学习",
                "#Reels",
                "#Shorts",
                "#冷知识",
            ],
            "comment_hook": "你刚才也信了哪个错误直觉？",
            "episode_summary": (
                f"第 {episode_number} 集用指责开场，暴露关于 {topic} 的错误信念，"
                f"并用中文金句收束：{learning_goal}"
            ),
            "continuity_notes": (
                f"承接第 {episode_number} 集最后的对峙状态、手持镜头质感、核心道具、"
                f"道具变化和情绪权力变化：{ending}"
            ),
            "original_quality_score": fallback_evaluation["overall_score"],
            "final_quality_score": fallback_evaluation["overall_score"],
            "quality_check": {
                "revision_attempted": False,
                "original_evaluation": fallback_evaluation,
                "final_evaluation": fallback_evaluation,
            },
        }
