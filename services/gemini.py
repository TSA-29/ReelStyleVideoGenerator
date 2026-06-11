from __future__ import annotations

import asyncio
import ast
import json
import logging
import os
from typing import Any


logger = logging.getLogger(__name__)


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


def non_negative_int_from_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None or not raw_value.strip():
        return default

    try:
        value = int(raw_value)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using %s", name, raw_value, default)
        return default

    if value < 0:
        logger.warning("Ignoring negative %s=%r; using %s", name, raw_value, default)
        return default

    return value


class GeminiService:
    def __init__(self) -> None:
        self.provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
        logger.info("LLM provider selected: %s", self.provider)

        if self.provider not in {"gemini", "siliconflow", "openai_compatible"}:
            raise RuntimeError(f"Unsupported LLM_PROVIDER: {self.provider}")

        self.api_key = os.getenv("GEMINI_API_KEY")
        if self.provider == "gemini" and not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")

        self.model_name = (
            os.getenv("GEMINI_MODEL", "gemini-3-flash-preview").strip()
            or "gemini-3-flash-preview"
        )
        self._genai: Any | None = None
        self._model: Any | None = None
        self._is_configured = False
        self._siliconflow_client: Any | None = None
        self._openai_compatible_client: Any | None = None
        self._siliconflow_model = (
            os.getenv("SILICONFLOW_MODEL", "google/gemma-4-31B-it").strip()
            or "google/gemma-4-31B-it"
        )
        self._openai_compatible_model = (
            os.getenv("LLM_MODEL", "gpt-5.4").strip()
            or "gpt-5.4"
        )
        self._openai_compatible_base_url = (
            os.getenv("LLM_BASE_URL", "").strip()
        )
        self._siliconflow_timeout_seconds = positive_float_from_env(
            "SILICONFLOW_TIMEOUT_SECONDS",
            300,
        )
        self._siliconflow_max_retries = non_negative_int_from_env(
            "SILICONFLOW_MAX_RETRIES",
            1,
        )
        self._openai_compatible_timeout_seconds = positive_float_from_env(
            "LLM_TIMEOUT_SECONDS",
            300,
        )
        self._openai_compatible_max_retries = non_negative_int_from_env(
            "LLM_MAX_RETRIES",
            1,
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

只根据用户输入的 topic/title，创作一个 15 秒中文教育微短剧 SeedMaker 生产提示词。

Topic:
{topic}

语言规则：
1. 导演提示、镜头、动作、光线、音效、连续性、正向约束全部用中文。
2. 成片中观众听到和看到的内容也全部用中文：角色对白、口播、屏幕文字、封面文案、发布文案、评论钩子。
3. 不生成英文对白或英文屏幕文字。Hashtags 可以中文或中英混合，但要适合抖音/TikTok/Reels/Shorts。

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
15秒，9:16竖屏，写实教育微短剧风格，真实手机电影质感，轻微手持镜头，自然光，人物面部稳定，服装一致，动作自然，口型与中文对白同步，关键道具文字或屏幕文字清晰。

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
画面文字：“一个短中文视觉标签，不能复写对白”
声音：脚步声/呼吸声/物件碰撞声/低频紧张音

3–8秒：错误信念可视化。角色B按照错误理解操作道具，镜头给手部或道具特写。
对白：B：“一句短中文错误信念台词”
画面文字：“道具、屏幕或白板上的短中文关键词”
声音：道具声音、环境声

8–12秒：反转证据。道具结果变化，证明错误信念不成立。
对白：A：“一句短中文反转台词”
画面文字：“短中文证据标签”
声音：音乐瞬间收紧或停顿

12–15秒：知识金句。人物看着道具或对方，不看镜头讲课。最后画面定格在道具状态。
对白：A：“一句中文金句，最好12字以内”
画面文字：“短中文关键词或问题钩子”
声音：轻微落点声，环境声保留

【正向约束】
人物面部稳定，五官清晰，服装一致，发型一致，动作自然，手部结构正常，口型与中文对白同步，关键画面文字清晰，画面稳定，光线自然，镜头运动流畅，道具状态连续，情绪递进明确。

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
        episode_duration_seconds: int = 15,
        segments_per_episode: int | None = None,
        optional_style_direction: str = "",
        visual_mode: str = "auto",
        audience_level: str | None = None,
        style_intensity: str | None = None,
        language: str = "Chinese",
    ) -> dict[str, Any]:
        if episode_duration_seconds not in {15, 30, 45, 60}:
            raise ValueError("episode_duration_seconds must be one of 15, 30, 45, or 60")
        segments_per_episode = segments_per_episode or episode_duration_seconds // 15
        total_segments = episode_count * segments_per_episode
        audience_level = (audience_level or "beginner").strip() or "beginner"
        style_intensity = (style_intensity or "balanced").strip() or "balanced"
        optional_style_direction = (optional_style_direction or "").strip()
        visual_mode = (visual_mode or "auto").strip() or "auto"
        language = language.strip() or "Chinese"

        prompt = f"""你是一名中国竖屏微短剧导演、教育内容编剧、系列统筹和连续性监督。

请为下面主题创作一个中文教育微短剧系列计划。注意：用户看到的是 episode，但 SeedMaker 每次只能生成 15 秒 segment。

Topic:
{topic}

Episode count:
{episode_count}

Episode duration:
{episode_duration_seconds} 秒

Segments per episode:
{segments_per_episode}

Total 15-second segments:
{total_segments}

Optional style direction:
{optional_style_direction or "用户未填写"}

Visual mode request:
{visual_mode}

Target audience:
{audience_level}

Style intensity:
{style_intensity}

Default finished-video language:
中文。保留传入 language 字段只为兼容旧接口；除非以后代码显式实现其他语言配置，本次计划中的对白、口播、屏幕文字、封面文案、发布文案、评论钩子都必须是中文。

This is Stage 1 of a 3-stage generation process.
Your job is to create the series bible and full story arc BEFORE any scene script, SeedMaker prompt, or video is generated.
Do not write full SeedMaker production prompts here.

每个 episode 可以是 15/30/45/60 秒，但每个 segment 必须正好是一个 15 秒 SeedMaker 生成单元。
不要让 LLM 或 SeedMaker 直接生成 30/45/60 秒视频。长 episode 必须由多个 15 秒 segment 顺序承接。
The full series should teach one concept through escalating, social-native microdrama beats.
Segment 2 必须直接承接 Segment 1 的脚本、成片和 continuity_passport。Episode 2 Segment 1 必须承接上一集最后一段，但可以有新的集级钩子。

【风格选择规则】
用户可以提供 optional_style_direction。若用户填写，则必须优先尊重，但仍需保证知识点清晰、15秒片段可生成、视觉连续性强。
若用户未填写，则你必须根据 topic 自动选择最适合的表现方式。

可选表现方式包括：
1. 写实真人微短剧：适合职场、校园、家庭、消费、心理、社交误解类知识点。
2. 信息漫画系列：适合抽象概念、历史、科学、经济、AI、宇宙、医学基础知识。
3. 拟人角色系列：适合把行星、细胞、算法、国家、产品、金钱、时间等抽象对象变成角色。
4. 道具实验系列：适合物理、数学、工程、统计、生活常识，用可见道具证明知识点。
5. 屏幕生活剧：适合互联网、AI工具、社交媒体、诈骗、隐私、软件产品类主题。
6. 产品/商业决策短剧：适合创业、定价、市场、用户增长、商业模型类主题。
7. 白板手绘解释器：适合抽象概念、STEM、算法、产品流程、商业模型、课程资料转视频，用白底画布、手绘线条、箭头、框图、关键词和分步绘制来解释，类似把 deck/doc/prompt 转成清晰 whiteboard explainer。
8. YouTube 漫画白板：适合想要典型 YouTube 教育漫画、手绘小人、漫画分镜、气泡对白、箭头和简单图解的知识视频，不使用真人写实戏剧。

你必须输出 format_strategy：
- visual_mode
- why_this_format
- character_or_visual_system
- continuity_risk
- seedmaker_feasibility
- style_rules
- what_to_preserve_across_segments

format_strategy、visual_bible、continuity_rules 必须共同形成一个可执行的 microdrama production bible，至少覆盖：
- genre_engine：本系列属于哪种微短剧引擎，例如悬疑误会、职场对赌、校园压力、亲密关系冲突、商业危机、实验反转、屏幕证据反转。
- theme_tension：知识点背后的人性矛盾，例如贪快 vs 证据、面子 vs 事实、控制感 vs 不确定性。
- character_lock：每个角色或视觉角色的欲望、恐惧、状态压力、外貌/造型/轮廓、服装颜色、标志性动作和说话节奏。
- world_lock：一个可持续拍摄的地点/界面/画布系统，固定空间关系、光线方向、色彩气质和核心道具位置。
- camera_grammar：本系列固定使用的镜头语言，例如手持近景、过肩反应、道具极近特写、慢推、轻微横移、rack focus、静止构图。
- first_last_frame_logic：每段第一帧从上一段最后一帧接起，每段最后一帧留下可继承的姿势、道具状态、构图和情绪压力。

Chinese language direction:
- Director-facing SeedMaker details generated later must be Chinese: scene, character appearance, clothing, lighting, camera, action, emotion, sound, pacing, continuity, image quality, and positive constraints.
- Audience-facing finished-video content must also be Chinese: plot beats, character dialogue, voiceover lines, intentional screen/board text, cover copy, post copy, CTA, and comment hook.
- Hashtags can be Chinese or mixed, but must fit Douyin/TikTok/Reels/Shorts style.
- Do not plan English character dialogue or English screen/board text in the default flow.
- Chinese micro-short drama pacing is the structure reference: first-3-second hook, strong conflict, wrong belief, short dialogue, visible action, reversal, final knowledge landing.
- This is not a normal explainer. The viewer should learn naturally through story.
- Do not force one fixed theme, story world, or opening style, but once the world is chosen, preserve it across episodes.
- Creatively decide the best realistic world, characters, emotional tension, and visual metaphor based on the topic and audience.
- Use a real character problem, concrete situation, strong tactile visual metaphor, and payoff that teaches exactly one knowledge point per episode.
- The series must feel realistic, tense, cinematic, emotionally believable, social-media native, visually clear, and easy for AI video generation.
- The educational idea should surface through pressure, objects, consequences, examples, and reveals, not through lecture structure.
- Episode 1 Segment 1 必须建立世界、角色/视觉系统、钩子和第一冲突。
- 后续 segment 必须继续上一段，不重新开场，保留角色身份、服装/造型、视觉模式、物体状态、光线、情绪状态和最后一帧逻辑。
- 后续 episode 的第 1 段必须延续系列世界和视觉系统，但允许新的集级钩子。
- 每个 15 秒 segment 都要有局部微结构：钩子 -> 错误信念 -> 反转证据 -> 中文金句/承接。
- 每集最后一个 segment 必须给本集 payoff 或 cliffhanger。
- 最后一集最后一个 segment 必须给最终知识 takeaway、中文金句和中文评论钩子。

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
- English final-video dialogue or screen text in the default flow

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
- character behavior driven by desire, fear, status pressure, secret, deadline, cost, or visible consequence
- consistent casting/design locks, wardrobe silhouette, color palette, location map, camera grammar, and first-frame/final-frame handoffs
- Chinese spoken lines and intentional Chinese screen/board text as part of the planned final video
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
  "episode_count": {episode_count},
  "episode_duration_seconds": {episode_duration_seconds},
  "segments_per_episode": {segments_per_episode},
  "total_segments": {total_segments},
  "optional_style_direction": "style direction or empty string",
  "visual_mode": "auto or selected visual mode",
  "format_strategy": {{
    "visual_mode": "one of realistic_microdrama, animated_comic, anthropomorphic_objects, prop_experiment, screenlife, business_drama, whiteboard_explainer, whiteboard_comic",
    "why_this_format": "为什么这种形式最适合",
    "character_or_visual_system": "连续角色或视觉系统",
    "continuity_risk": "最容易断裂的连续性风险",
    "seedmaker_feasibility": "为什么每段15秒可生成",
    "style_rules": "必须保持的风格规则",
    "what_to_preserve_across_segments": "跨片段必须保留什么"
  }},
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
      "episode_duration_seconds": {episode_duration_seconds},
      "segment_count": {segments_per_episode},
      "episode_learning_goal": "what the viewer understands after this episode",
      "episode_emotional_goal": "what the viewer should feel in this episode",
      "episode_arc": "episode-level story arc across its segments",
      "continuity_bridge": "exact final state and unresolved thread to carry into the next episode",
      "ending_beat": "final reveal, tension beat, cliffhanger, or educational payoff",
      "cliffhanger_or_payoff": "reveal, tension beat, cliffhanger, or educational payoff",
      "segments": [
        {{
          "episode_number": 1,
          "segment_number": 1,
          "global_segment_number": 1,
          "segment_role": "opening / continuation / episode_payoff / final_series_payoff",
          "time_range_in_episode": "0-15秒",
          "learning_micro_goal": "one tiny knowledge move",
          "dramatic_function": "story function of this segment",
          "opening_state": "what state this segment starts from",
          "ending_state": "what state this segment ends on",
          "continuity_bridge_to_next_segment": "exact visual/emotional/object handoff"
        }}
      ]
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
                        "episode_count": {"type": "integer"},
                        "episode_duration_seconds": {"type": "integer"},
                        "segments_per_episode": {"type": "integer"},
                        "total_segments": {"type": "integer"},
                        "optional_style_direction": {"type": "string"},
                        "visual_mode": {"type": "string"},
                        "format_strategy": {
                            "type": "object",
                            "properties": {
                                "visual_mode": {"type": "string"},
                                "why_this_format": {"type": "string"},
                                "character_or_visual_system": {"type": "string"},
                                "continuity_risk": {"type": "string"},
                                "seedmaker_feasibility": {"type": "string"},
                                "style_rules": {"type": "string"},
                                "what_to_preserve_across_segments": {"type": "string"},
                            },
                            "required": [
                                "visual_mode",
                                "why_this_format",
                                "character_or_visual_system",
                                "continuity_risk",
                                "seedmaker_feasibility",
                                "style_rules",
                                "what_to_preserve_across_segments",
                            ],
                        },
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
                                    "episode_duration_seconds": {"type": "integer"},
                                    "segment_count": {"type": "integer"},
                                    "episode_learning_goal": {"type": "string"},
                                    "episode_emotional_goal": {"type": "string"},
                                    "episode_arc": {"type": "string"},
                                    "continuity_bridge": {"type": "string"},
                                    "ending_beat": {"type": "string"},
                                    "cliffhanger_or_payoff": {"type": "string"},
                                    "segments": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "episode_number": {"type": "integer"},
                                                "segment_number": {"type": "integer"},
                                                "global_segment_number": {"type": "integer"},
                                                "segment_role": {"type": "string"},
                                                "time_range_in_episode": {"type": "string"},
                                                "learning_micro_goal": {"type": "string"},
                                                "dramatic_function": {"type": "string"},
                                                "opening_state": {"type": "string"},
                                                "ending_state": {"type": "string"},
                                                "continuity_bridge_to_next_segment": {"type": "string"},
                                            },
                                            "required": [
                                                "episode_number",
                                                "segment_number",
                                                "global_segment_number",
                                                "segment_role",
                                                "time_range_in_episode",
                                                "learning_micro_goal",
                                                "dramatic_function",
                                                "opening_state",
                                                "ending_state",
                                                "continuity_bridge_to_next_segment",
                                            ],
                                        },
                                    },
                                },
                                "required": [
                                    "episode_number",
                                    "episode_title",
                                    "episode_duration_seconds",
                                    "segment_count",
                                    "episode_learning_goal",
                                    "episode_emotional_goal",
                                    "episode_arc",
                                    "continuity_bridge",
                                    "ending_beat",
                                    "cliffhanger_or_payoff",
                                    "segments",
                                ],
                            },
                        },
                    },
                    "required": [
                        "series_title",
                        "logline",
                        "topic",
                        "episode_count",
                        "episode_duration_seconds",
                        "segments_per_episode",
                        "total_segments",
                        "optional_style_direction",
                        "visual_mode",
                        "format_strategy",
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
                episode_duration_seconds=episode_duration_seconds,
                segments_per_episode=segments_per_episode,
                total_segments=total_segments,
                optional_style_direction=optional_style_direction,
                visual_mode=visual_mode,
                audience_level=audience_level,
                style_intensity=style_intensity,
                language=language,
            )
            payload["episode_count"] = episode_count
            payload["episode_duration_seconds"] = episode_duration_seconds
            payload["segments_per_episode"] = segments_per_episode
            payload["total_segments"] = total_segments
            payload["optional_style_direction"] = optional_style_direction
            payload["visual_mode"] = visual_mode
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
                    episode_duration_seconds=episode_duration_seconds,
                    segments_per_episode=segments_per_episode,
                    optional_style_direction=optional_style_direction,
                    visual_mode=visual_mode,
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

    async def generate_segment_prompt(
        self,
        *,
        series_plan: dict[str, Any],
        episode_plan: dict[str, Any],
        segment_plan: dict[str, Any],
        episode_number: int,
        segment_number: int,
        global_segment_number: int,
        segment_count_in_episode: int,
        continuity_state: dict[str, Any],
        previous_segment_script: str | None = None,
        previous_segment_video_url: str | None = None,
    ) -> dict[str, Any]:
        segment_role = self._string_or_default(
            segment_plan.get("segment_role"),
            "开场段落" if global_segment_number == 1 else "连续段落",
        )
        segment_episode_plan = {
            **segment_plan,
            "episode_number": global_segment_number,
            "episode_title": (
                f"第{episode_number}集 第{segment_number}段："
                f"{self._string_or_default(segment_plan.get('learning_micro_goal'), segment_role)}"
            ),
            "learning_goal": self._string_or_default(
                segment_plan.get("learning_micro_goal"),
                episode_plan.get("episode_learning_goal")
                or episode_plan.get("learning_goal")
                or "完成一个清晰的知识推进。",
            ),
            "emotional_goal": self._string_or_default(
                episode_plan.get("episode_emotional_goal")
                or episode_plan.get("emotional_goal"),
                "紧张、好奇，并在反转中获得清晰。",
            ),
            "dramatic_conflict": self._string_or_default(
                segment_plan.get("dramatic_function"),
                episode_plan.get("episode_arc") or episode_plan.get("dramatic_conflict") or "",
            ),
            "visual_hook": self._string_or_default(
                segment_plan.get("opening_state"),
                "承接上一段最后一帧，继续推进冲突。",
            ),
            "script_summary": self._string_or_default(
                segment_plan.get("ending_state"),
                "15秒内完成钩子、错误信念、反转证据和中文金句。",
            ),
            "ending_beat": self._string_or_default(
                segment_plan.get("continuity_bridge_to_next_segment"),
                "把最后一帧交给下一段继续。",
            ),
            "continuity_bridge": self._string_or_default(
                segment_plan.get("continuity_bridge_to_next_segment"),
                "下一段直接承接，不重新开场。",
            ),
            "cliffhanger_or_payoff": self._string_or_default(
                segment_plan.get("continuity_bridge_to_next_segment"),
                "留下清晰承接点。",
            ),
        }
        segment_series_plan = {
            **series_plan,
            "episode_count": int(series_plan.get("total_segments") or global_segment_number),
            "episode_plans": [
                {
                    **segment_episode_plan,
                    "episode_number": global_segment_number,
                }
            ],
            "episodes": [
                {
                    **segment_episode_plan,
                    "episode_number": global_segment_number,
                }
            ],
            "segment_context": {
                "episode_number": episode_number,
                "segment_number": segment_number,
                "global_segment_number": global_segment_number,
                "segment_count_in_episode": segment_count_in_episode,
                "segment_role": segment_role,
                "previous_segment_script": previous_segment_script,
                "previous_segment_video_url": previous_segment_video_url,
                "continuity_passport": continuity_state.get("latest_continuity_passport"),
            },
        }

        payload = await self.generate_episode_prompt(
            series_plan=segment_series_plan,
            episode_number=global_segment_number,
            previous_episode_script=previous_segment_script,
            previous_video_url=previous_segment_video_url,
            continuity_state=continuity_state,
        )
        payload["episode_number"] = episode_number
        payload["segment_number"] = segment_number
        payload["global_segment_number"] = global_segment_number
        payload["segment_count_in_episode"] = segment_count_in_episode
        payload["segment_role"] = segment_role
        payload["previous_segment_script"] = previous_segment_script
        payload["previous_segment_video_url"] = previous_segment_video_url
        payload["continuity_passport_input"] = continuity_state.get("latest_continuity_passport")
        return payload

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

Segment context JSON:
{json.dumps(series_plan.get("segment_context") or {}, ensure_ascii=False)}

Previous context:
{previous_context}

Before writing the scene, extract and obey the production bible from Series plan JSON:
- format_strategy.visual_mode, character_or_visual_system, style_rules, what_to_preserve_across_segments
- visual_bible, central_conflict, recurring_visual_motif, continuity_rules
- any character/design locks, world locks, camera grammar, theme tension, and first/last-frame continuity logic embedded in those fields

Chinese scene-script rules:
1. Audience-facing content must be Chinese: dialogue, conversations, spoken lines, intentional screen/board text, cover-style text, CTA, and comment hooks.
2. Director-facing fields must be Chinese: visual, action, sound, and emotion.
3. Do not write English dialogue or English screen/board text in the default flow.

Creative rules:
1. 0:00-0:03 Hook: Start mid-conflict with a shocking accusation, fear, emotional pressure, counterintuitive action, or wrong belief.
2. 0:03-0:08 Wrong belief: Make the wrong belief visible through short Chinese dialogue and one clear, slow action with the object.
3. 0:08-0:12 Reversal evidence: The prop/object/consequence changes and proves the wrong belief is not enough.
4. 0:12-0:15 Golden line: End with one memorable Chinese golden line, preferably 12 Chinese characters or fewer, plus an implied Chinese comment hook or cliffhanger.
5. Dialogue must be short, natural, oral, and tense. Use pauses if useful, but no long monologues.
6. Every time block must include visual, action, dialogue, screen_text, sound, and emotion.
7. Use one location, maximum two characters, maximum three shot changes, stable actions, and AI-video-feasible blocking.
8. screen_text must be short intentional visual text such as a prop label, board keyword, UI text, equation, or diagram label; it must not duplicate dialogue line by line.
9. Include Chinese voice/dialogue where useful, but do not rely on a random narrator.
10. Use positive constraints only; do not write negative prompts.
11. If this is Episode 1 Segment 1, create the hook and first conflict. If this is Segment 2 or later, continue directly from the previous video and preserve character identity, clothing/style, visual mode, object state, lighting, emotional state, and final-frame logic. If this is Segment 1 of a later episode, preserve the series bible and visual system but allow a new episode-level hook. If this is the final segment in the series, deliver the knowledge takeaway, memorable Chinese golden line, and implied Chinese comment hook.
12. Give every role a playable micro-motive in the action: desire, fear, status pressure, hidden cost, deadline, secret, or visible consequence.
13. Every visual field must contain shot size, focus target, and one simple camera behavior, such as static close-up, slow push-in, handheld over-shoulder, rack focus, or slight lateral slide.
14. Make the hook a recognizable short-video drama engine: accusation, exposed mistake, irreversible choice, sudden loss, deadline pressure, status humiliation, secret reveal, or physical evidence contradiction.
15. End with a match-on-action or match-on-object handoff that the next segment can inherit exactly.

Output ONLY a JSON object with this shape:
{{
  "episode_number": {episode_number},
  "episode_title": "title",
  "scene_script": {{
    "0:00-0:03_Hook": {{"visual": "...", "action": "...", "dialogue": "...", "screen_text": "...", "sound": "...", "emotion": "..."}},
    "0:03-0:08_WrongBelief": {{"visual": "...", "action": "...", "dialogue": "...", "screen_text": "...", "sound": "...", "emotion": "..."}},
    "0:08-0:12_ReversalEvidence": {{"visual": "...", "action": "...", "dialogue": "...", "screen_text": "...", "sound": "...", "emotion": "..."}},
    "0:12-0:15_GoldenLine": {{"visual": "...", "action": "...", "dialogue": "...", "screen_text": "...", "sound": "...", "emotion": "..."}}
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
        selected_visual_mode = self._resolve_visual_mode(series_plan)
        seedmaker_style_template = self._seedmaker_style_template(selected_visual_mode)
        continuity_identity_rule = self._visual_mode_continuity_rule(selected_visual_mode)
        seedmaker_production_outline = self._seedmaker_production_outline(
            visual_mode=selected_visual_mode,
            episode_number=episode_number,
            previous_video_url=previous_video_url,
            continuity_identity_rule=continuity_identity_rule,
        )
        segment_context = series_plan.get("segment_context")
        segment_role_value = ""
        if isinstance(segment_context, dict):
            segment_role_value = self._string_or_default(segment_context.get("segment_role"), "")
        if episode_number == 1:
            segment_role = "第1段：建立人物、场景、道具、错误信念和第一冲突。"
        elif episode_number == episode_count:
            segment_role = "最后一段：承接上一段并完成最终知识反转、中文金句和中文评论钩子。"
        elif "episode_payoff" in segment_role_value:
            segment_role = "本集收束段：承接上一段并给出本集 payoff 或 cliffhanger，同时保留下一集承接点。"
        else:
            segment_role = "续集段落：承接上一段已生成视频，不重新开场。"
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

Segment context JSON:
{json.dumps(series_plan.get("segment_context") or {}, ensure_ascii=False)}

Segment role:
{segment_role}

Visual mode:
{selected_visual_mode}

Previous video URL:
{previous_video_url or ""}

Production rules:
1. This is one connected 15-second clip in 9:16 vertical format.
2. The video API generates only this 15-second segment. Do not imply the API can generate arbitrary longer durations directly.
3. The finished clip must end at or before 15.0 seconds. Keep the final visual state readable before the endpoint; do not script action that spills beyond 15.0 seconds.
4. Preserve character consistency across the clip and, if a previous video URL exists, continue from the previous episode's visible final state.
5. If this is Segment 2 or later, the SeedMaker prompt must explicitly state in Chinese: 承接上一段视频，保持同一人物/视觉角色、同一服装/造型、同一场景/画布逻辑、同一光线/画面规则、同一道具/图形状态、同一情绪发展，不重新开场。
6. If a previous video URL exists, the prompt must explicitly define its purpose in Chinese: @上一段视频用于参考人物/视觉角色外观、服装/造型、场景/画布光影、镜头节奏、情绪状态和最后一帧构图，不改变人物/视觉角色身份，不重新开场。
7. If this is the final segment, the SeedMaker prompt must deliver the knowledge takeaway, memorable Chinese golden line, and Chinese comment hook.
8. Use maximum three shot changes for the full 15 seconds.
9. Make actions slow, steady, readable, and feasible for an AI video model.
10. 根据 visual_mode 使用匹配的视觉规则，不要把所有风格都写成真人写实。当前视觉连续性规则：{continuity_identity_rule}
11. Do not write negative prompts. Use positive constraints only.
12. The video should teach through story, not a lecture, teacher explanation, or generic narrator.
13. If the visual mode is comic, animated, screenlife, object, or prop-based, do not force live-action actor rules unless the mode itself requires real people.
14. The SeedMaker prompt must state exact subject, action, context, shot size, focus target, camera behavior, lighting/mood, core prop or screen state, first-frame composition, and final-frame composition.
15. Use one deliberate camera behavior per time block and keep it simple enough for a text-to-video model.
16. For realistic modes, include casting locks: age range, face shape, hair, wardrobe silhouette/color, physical habit, emotional baseline, and voice rhythm. For non-human modes, include equivalent design locks: silhouette, color, icon/object features, motion behavior, and expression style.
17. Treat every continuation as a match cut from the previous final frame: same spatial layout, same prop or screen state, same light direction, and the next visible action beginning from that inherited state.

Language rules for the generated `seedmaker_prompt`:
- Chinese for all director-facing details.
- Chinese for all audience-facing dialogue, spoken lines, intentional screen/board text, cover copy, post caption, CTA, and comment hook.
- Hashtags can be Chinese or mixed.
- Do not include English dialogue or English screen/board text in the default flow.

The actual `seedmaker_prompt` must be clean and production-relevant. Do not stuff app/social metadata into the video prompt unless it should appear on screen.

Use this Seedance prompt template exactly, adapted to the script and visual_mode:
{seedmaker_style_template}

{seedmaker_production_outline}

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
  "cover_copy": {{"big_title": "short Chinese cover title", "small_subtitle": "short Chinese supporting cover line"}},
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
1. Audience-facing content must be Chinese: dialogue, conversations, spoken lines, intentional screen/board text, cover copy, post copy, CTA, and comment hooks.
2. Director-facing fields must be Chinese: visual, action, sound, and emotion.
3. Do not write English dialogue or English screen/board text in the default flow.
4. The Hook (0-3s): Start mid-conflict with a shocking accusation, mistake, emotional pressure, counterintuitive action, or wrong belief.
5. The Wrong Belief (3-8s): Make the wrong belief visible through short Chinese dialogue and a clear, slow action. No textbook explanation.
6. The Reversal Evidence (8-12s): Reveal the actual knowledge point through a prop/object change, consequence, or tiny example.
7. The Golden Line (12-15s): End with one short Chinese golden line plus a Chinese comment hook or cliffhanger.
7. Every time block must include visual, action, dialogue, screen_text, sound, and emotion.
8. Keep one location, maximum two characters, maximum three shot changes, stable AI-video-feasible actions.
9. Do not use a teacher lecture, generic narrator, long monologue, or English final-video dialogue/screen text.
10. Use positive constraints only; do not write negative prompts.
11. If this is Episode/Segment 2 or later, continue from previous video continuity. If this is the final Episode/Segment, deliver the knowledge takeaway, memorable Chinese golden line, and implied Chinese comment hook.
12. Strengthen the character/theme engine: every role needs a playable desire, fear, status pressure, hidden cost, deadline, secret, or visible consequence.
13. Every visual field must include shot size, focus target, and one simple camera behavior, while preserving the series visual_bible and continuity rules.

Output ONLY JSON:
{{
  "episode_number": {episode_number},
  "episode_title": "title",
  "scene_script": {{
    "0:00-0:03_Hook": {{"visual": "...", "action": "...", "dialogue": "...", "screen_text": "...", "sound": "...", "emotion": "..."}},
    "0:03-0:08_WrongBelief": {{"visual": "...", "action": "...", "dialogue": "...", "screen_text": "...", "sound": "...", "emotion": "..."}},
    "0:08-0:12_ReversalEvidence": {{"visual": "...", "action": "...", "dialogue": "...", "screen_text": "...", "sound": "...", "emotion": "..."}},
    "0:12-0:15_GoldenLine": {{"visual": "...", "action": "...", "dialogue": "...", "screen_text": "...", "sound": "...", "emotion": "..."}}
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
        prompt = f"""You are a strict quality evaluator for one 15-second Chinese educational microdrama SeedMaker segment prompt.

Score the segment from 1-10 on each criterion:
1. First-3-second hook strength
2. Natural Chinese dialogue and intentional screen/board text
3. One clear knowledge point
4. Wrong belief is visible
5. Reversal is visual
6. Segment continuity
7. Episode continuity
8. Visual_mode consistency
9. SeedMaker feasibility
10. Whether the segment restarts when it should continue
11. Whether comic/animated styles are wrongly forced into live-action rules
12. Whether realistic styles preserve live-action continuity
13. Whether the final segment of an episode gives payoff or cliffhanger
14. Whether the final segment of the final episode gives final knowledge takeaway + Chinese golden line + Chinese comment hook
15. Whether character/theme/casting/world/camera locks from the production bible are used specifically
16. Whether the SeedMaker prompt includes exact first-frame and final-frame composition

Use the full 1-10 range. Penalize textbook explanation, vague dialogue, a lecture/teacher format, random narrator-driven education, weak first 3 seconds, no clear misconception being challenged, weak reversal, no memorable Chinese golden line, weak continuity, unrealistic human behavior, complex actions, too many shot changes, missing Chinese dialogue or intentional screen/board text, location/cast complexity, generic characters, generic theme, missing casting/design locks, missing camera/framing/focus instruction, missing first-frame/final-frame composition, negative prompts, English audience-facing dialogue/screen text, or anything that feels like a normal AI explainer.

Hard failure checks:
- The first 3 seconds do not contain conflict, counterintuitive behavior, misunderstanding, accusation, fear, or emotional pressure.
- The build-up does not make the wrong belief visible.
- The scene teaches multiple knowledge points instead of one.
- The payoff does not reveal the educational truth through reversal, consequence, example, or golden line.
- Dialogue sounds like a teacher, textbook, or corporate narrator.
- A long monologue replaces short natural exchange.
- The lesson is delivered as a lecture instead of through story action.
- The scene feels like a lecture or normal explainer.
- Characters or visual roles have no playable desire, fear, status pressure, secret, deadline, cost, or visible consequence.
- The SeedMaker prompt lacks concrete casting/design locks, world lock, camera behavior, or first-frame/final-frame composition.
- No physical object or visible consequence proves the lesson.
- The educational reveal is generic and could fit any topic.
- Character dialogue is not Chinese.
- Intentional screen/board text is not Chinese.
- The ending has no Chinese golden line.
- Director-facing scene/camera/appearance/action/sound/continuity/positive constraints are not written in Chinese in the SeedMaker prompt.
- screen_text, sound, emotion, or visible action are missing from the script.
- The prompt uses negative prompt phrasing instead of positive constraints.
- Actions are too complex for AI video.
- More than two characters are required.
- More than one location is required.
- No clear continuity handoff or continuity_passport exists.
- Segment 2 or later restarts the story instead of continuing from the previous generated video.
- Segment 2 or later is missing this Chinese continuity instruction: 承接上一段视频，保持同一人物/视觉角色、同一服装/造型、同一场景/画布逻辑、同一光线/画面规则、同一道具/图形状态、同一情绪发展，不重新开场。
- The prompt forces animated_comic, anthropomorphic_objects, prop_experiment, screenlife, business_drama, whiteboard_explainer, or whiteboard_comic into live-action-only rules.
- The selected visual_mode is not consistently preserved.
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
- correct language: Chinese director details and Chinese audience-facing dialogue/voice/screen text/cover copy/post copy/CTA/comment hook
- less narrator dependence and more visible cause-and-effect
- better continuity with the previous episode
- stronger golden line and comment hook

Preserve the series plan, episode learning goal, 15-second length, 9:16 vertical format, exact 0:00-0:03 / 0:03-0:08 / 0:08-0:12 / 0:12-0:15 timing, and SeedMaker feasibility.
Use positive constraints only. Do not write negative prompts.
Do not write English dialogue or English screen text in the default flow. If this is Episode/Segment 2 or later, continue from the previous video and preserve characters, clothing, setting, light direction, emotion, object state, and story logic. If this is the final segment, deliver the knowledge takeaway, memorable Chinese golden line, and Chinese comment hook.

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
  "cover_copy": {{"big_title": "short Chinese cover title", "small_subtitle": "short Chinese supporting cover line"}},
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
        if self.provider == "openai_compatible":
            return await self._generate_openai_compatible_json(prompt)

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

        content = self._chat_completion_content(response, provider_label="SiliconFlow")
        payload = await self._parse_or_repair_chat_json(
            content=content,
            provider_label="SiliconFlow",
            completion_factory=self._create_siliconflow_completion,
        )
        if not isinstance(payload, dict):
            raise ValueError("SiliconFlow response was not a JSON object")

        return payload

    async def _generate_openai_compatible_json(self, prompt: str) -> dict[str, Any]:
        logger.info("OpenAI-compatible LLM request started")
        response = await self._create_openai_compatible_completion(prompt)
        logger.info("OpenAI-compatible LLM response received")

        content = self._chat_completion_content(
            response,
            provider_label="OpenAI-compatible LLM",
        )
        payload = await self._parse_or_repair_chat_json(
            content=content,
            provider_label="OpenAI-compatible LLM",
            completion_factory=self._create_openai_compatible_completion,
        )
        if not isinstance(payload, dict):
            raise ValueError("OpenAI-compatible LLM response was not a JSON object")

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

    async def _create_openai_compatible_completion(self, prompt: str) -> Any:
        client = self._get_openai_compatible_client()
        return await asyncio.to_thread(
            client.chat.completions.create,
            model=self._openai_compatible_model,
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
            timeout=self._siliconflow_timeout_seconds,
            max_retries=self._siliconflow_max_retries,
        )
        return self._siliconflow_client

    def _get_openai_compatible_client(self) -> Any:
        if self._openai_compatible_client is not None:
            return self._openai_compatible_client

        api_key = os.getenv("NEW_OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
        if not api_key:
            raise RuntimeError("NEW_OPENAI_API_KEY is not set")
        if not self._openai_compatible_base_url:
            raise RuntimeError("LLM_BASE_URL is not set")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("Failed to import OpenAI SDK") from exc

        self._openai_compatible_client = OpenAI(
            api_key=api_key,
            base_url=self._openai_compatible_base_url,
            timeout=self._openai_compatible_timeout_seconds,
            max_retries=self._openai_compatible_max_retries,
        )
        return self._openai_compatible_client

    async def _parse_or_repair_chat_json(
        self,
        *,
        content: Any,
        provider_label: str,
        completion_factory: Any,
    ) -> Any:
        try:
            return self._parse_json_content(content, provider_label=provider_label)
        except ValueError as original_exc:
            logger.warning(
                "%s response was not parseable JSON; requesting one repair attempt",
                provider_label,
            )

            repair_response = await completion_factory(
                self._build_json_repair_prompt(content)
            )
            repaired_content = self._chat_completion_content(
                repair_response,
                provider_label=f"{provider_label} repair",
            )
            try:
                return self._parse_json_content(
                    repaired_content,
                    provider_label=f"{provider_label} repair",
                )
            except ValueError as repair_exc:
                raise ValueError(
                    f"{provider_label} JSON parse failed after repair retry: {repair_exc}"
                ) from original_exc

    def _chat_completion_content(self, response: Any, *, provider_label: str) -> Any:
        if isinstance(response, str):
            return response

        if isinstance(response, dict):
            choices = response.get("choices")
            if isinstance(choices, list) and choices:
                choice = choices[0]
                message = choice.get("message") if isinstance(choice, dict) else None
                if isinstance(message, dict):
                    return message.get("content")
            return response.get("content")

        choices = getattr(response, "choices", None)
        if isinstance(choices, list) and choices:
            message = getattr(choices[0], "message", None)
            if isinstance(message, dict):
                return message.get("content")
            content = getattr(message, "content", None)
            if content is not None:
                return content

        raise ValueError(f"{provider_label} response did not include message content")

    def _parse_json_content(self, content: Any, *, provider_label: str) -> Any:
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{provider_label} response content was empty")

        last_error: Exception | None = None
        for index, candidate in enumerate(self._json_parse_candidates(content), start=1):
            try:
                payload = json.loads(candidate)
            except json.JSONDecodeError as exc:
                last_error = exc
                relaxed_candidate = self._remove_trailing_json_commas(candidate)
                if relaxed_candidate != candidate:
                    try:
                        payload = json.loads(relaxed_candidate)
                    except json.JSONDecodeError as relaxed_exc:
                        last_error = relaxed_exc
                    else:
                        logger.info(
                            "JSON parsed successfully for %s response after comma cleanup",
                            provider_label,
                        )
                        return payload

                try:
                    payload = ast.literal_eval(candidate)
                except (SyntaxError, ValueError) as literal_exc:
                    last_error = literal_exc
                    continue
            if index > 1:
                logger.info(
                    "JSON parsed successfully for %s response after extracting object",
                    provider_label,
                )
            else:
                logger.info("JSON parsed successfully for %s response", provider_label)
            return payload

        logger.warning("JSON parse failed for %s response", provider_label)
        if isinstance(last_error, json.JSONDecodeError):
            raise ValueError(
                f"{provider_label} JSON parse failed: {last_error.msg} "
                f"at line {last_error.lineno} column {last_error.colno}"
            ) from last_error
        if last_error is not None:
            raise ValueError(f"{provider_label} JSON parse failed: {last_error}") from last_error
        raise ValueError(f"{provider_label} JSON parse failed")

    def _json_parse_candidates(self, content: str) -> list[str]:
        stripped = content.strip()
        candidates = [self._strip_json_code_fence(stripped)]

        for text in (candidates[0], stripped):
            extracted = self._extract_first_json_value(text)
            if extracted and extracted not in candidates:
                candidates.append(extracted)

        return candidates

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

    def _extract_first_json_value(self, content: str) -> str | None:
        start = -1
        for index, character in enumerate(content):
            if character in "{[":
                start = index
                break
        if start < 0:
            return None

        opening = content[start]
        closing_by_opening = {"{": "}", "[": "]"}
        stack = [closing_by_opening[opening]]
        quote: str | None = None
        is_escaped = False

        for index in range(start + 1, len(content)):
            character = content[index]
            if quote is not None:
                if is_escaped:
                    is_escaped = False
                elif character == "\\":
                    is_escaped = True
                elif character == quote:
                    quote = None
                continue

            if character in {'"', "'"}:
                quote = character
                continue
            if character in "{[":
                stack.append(closing_by_opening[character])
                continue
            if character in "}]":
                if not stack or character != stack[-1]:
                    return None
                stack.pop()
                if not stack:
                    return content[start:index + 1].strip()

        return None

    def _remove_trailing_json_commas(self, content: str) -> str:
        cleaned: list[str] = []
        quote: str | None = None
        is_escaped = False
        length = len(content)

        for index, character in enumerate(content):
            if quote is not None:
                cleaned.append(character)
                if is_escaped:
                    is_escaped = False
                elif character == "\\":
                    is_escaped = True
                elif character == quote:
                    quote = None
                continue

            if character in {'"', "'"}:
                quote = character
                cleaned.append(character)
                continue

            if character == ",":
                next_index = index + 1
                while next_index < length and content[next_index].isspace():
                    next_index += 1
                if next_index < length and content[next_index] in "}]":
                    continue

            cleaned.append(character)

        return "".join(cleaned)

    def _build_json_repair_prompt(self, content: Any) -> str:
        return (
            "Convert the following malformed model response into one valid JSON value. "
            "Preserve the same keys, values, order, language, and meaning. "
            "Return only JSON, with no markdown, no code fence, and no explanation.\n\n"
            "Malformed response:\n"
            f"{content}"
        )

    def _provider_label(self) -> str:
        if self.provider == "siliconflow":
            return "SiliconFlow"
        if self.provider == "openai_compatible":
            return "OpenAI-compatible LLM"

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
                "screen_text": {"type": "string"},
                "sound": {"type": "string"},
                "emotion": {"type": "string"},
            },
            "required": ["visual", "action", "dialogue", "screen_text", "sound", "emotion"],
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
            if "screen_text" not in beat_payload and "caption" in beat_payload:
                beat_payload["screen_text"] = beat_payload["caption"]
            for key in ("visual", "action", "dialogue", "screen_text", "sound", "emotion"):
                value = beat_payload.get(key)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Gemini scene script did not include {beat}.{key}")
                beat_payload[key] = value.strip()
            beat_payload.pop("caption", None)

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

    def _resolve_visual_mode(self, series_plan: dict[str, Any]) -> str:
        requested = self._string_or_default(series_plan.get("visual_mode"), "auto")
        format_strategy = series_plan.get("format_strategy")
        if requested == "auto" and isinstance(format_strategy, dict):
            requested = self._string_or_default(format_strategy.get("visual_mode"), "auto")
        allowed = {
            "realistic_microdrama",
            "animated_comic",
            "anthropomorphic_objects",
            "prop_experiment",
            "screenlife",
            "business_drama",
            "whiteboard_explainer",
            "whiteboard_comic",
        }
        if requested in allowed:
            return requested
        return "realistic_microdrama"

    def _seedmaker_style_template(self, visual_mode: str) -> str:
        templates = {
            "realistic_microdrama": (
                "15秒，9:16竖屏，写实教育微短剧风格，真实手机电影质感，轻微手持镜头，"
                "自然光，人物面部稳定，服装一致，动作自然，口型与中文对白同步，关键道具文字清晰。"
            ),
            "animated_comic": (
                "15秒，9:16竖屏，信息漫画短剧风格，角色造型统一，线条清晰，色块稳定，"
                "镜头轻微推进，关键画面文字清晰。知识点通过角色冲突、表情变化、道具变化和画面比喻呈现。"
            ),
            "anthropomorphic_objects": (
                "15秒，9:16竖屏，拟人化知识短剧风格，把抽象概念变成可识别角色。"
                "角色外形、颜色、表情、标志物保持一致。知识点通过角色之间的误会、冲突、证据和反转落地，关键画面文字清晰。"
            ),
            "prop_experiment": (
                "15秒，9:16竖屏，道具实验短剧风格，一个具体道具承担知识证明功能。"
                "镜头清楚展示手部动作、道具状态变化、结果反转和中文金句，动作稳定，关键道具文字清晰。"
            ),
            "screenlife": (
                "15秒，9:16竖屏，屏幕生活短剧风格，以手机界面、聊天窗口、搜索框、弹窗、"
                "短视频评论区或应用界面推动剧情。屏幕文字清晰，操作步骤简单，冲突通过屏幕信息变化和人物反应呈现。"
            ),
            "business_drama": (
                "15秒，9:16竖屏，商业决策微短剧风格，以会议桌、白板、价格牌、订单、"
                "数据卡片或用户反馈作为核心道具。知识点通过商业误判、可见后果、反转证据和一句中文金句落地。"
            ),
            "whiteboard_explainer": (
                "15秒，9:16竖屏，白板手绘解释器风格，干净白色或浅米色画布，黑色马克笔线条搭配一到两种强调色，"
                "可见手、笔尖或逐笔绘制动画。用箭头、框图、坐标、简单角色图标和中文关键词分步出现，"
                "像把 deck/doc/prompt 转成清晰 whiteboard explainer。镜头轻微平移或推进，板书和图形位置连续，"
                "每段只画一个核心概念变化。"
            ),
            "whiteboard_comic": (
                "15秒，9:16竖屏，YouTube漫画白板知识视频风格，纯2D手绘涂鸦小人、漫画分镜、"
                "气泡对白、粗黑轮廓、简洁箭头和高对比中文关键词。画面像典型教育YouTube白板动画，"
                "白色画布上分步出现图标、表情、符号和简单示意图；不使用真人写实镜头。"
                "节奏清楚，最后画面在15.0秒内完整停住。"
            ),
        }
        return templates.get(visual_mode, templates["realistic_microdrama"])

    def _seedmaker_production_outline(
        self,
        *,
        visual_mode: str,
        episode_number: int,
        previous_video_url: str | None,
        continuity_identity_rule: str,
    ) -> str:
        if visual_mode in {"whiteboard_explainer", "whiteboard_comic"}:
            continuity_block = (
                "这是第一段，建立画布、图形系统、视觉角色、错误信念和第一冲突。"
                if episode_number == 1
                else (
                    "承接上一段白板视频，保持同一画布比例、线条粗细、视觉角色造型、强调色、"
                    "图形位置、中文关键词和最后一帧构图，不重新开场。上一段视频用于参考白板布局、"
                    "绘制节奏、板书状态和最后一帧构图。"
                )
            )
            reference_block = (
                "@上一段视频用于参考白板布局、视觉角色造型、线条粗细、强调色、绘制节奏、板书状态和最后一帧构图，不重新开场。"
                if previous_video_url
                else ""
            )
        else:
            continuity_block = (
                "这是第一段，建立人物、场景、道具、错误信念和第一冲突。"
                if episode_number == 1
                else (
                    "承接上一段视频，保持同一人物、同一服装、同一场景逻辑、同一光线方向、"
                    "同一道具状态、同一情绪发展，不重新开场。上一段视频用于参考人物外观、"
                    "服装、场景光影、镜头节奏、情绪状态和最后一帧构图。"
                )
            )
            reference_block = (
                "@上一段视频用于参考人物外观、服装、场景光影、镜头节奏、情绪状态和最后一帧构图，不改变人物身份，不重新开场。"
                if previous_video_url
                else ""
            )

        if visual_mode == "whiteboard_explainer":
            return f"""【承接要求】
{continuity_block}
{reference_block}

【白板视觉系统】
一个连续的竖屏白板画布，白色或浅米色背景，黑色手绘线条，一到两种强调色。可见手、笔尖或逐笔绘制动画。人物冲突表现为两个图标、两个框、两条路径，或一个错误假设与一个证据反转。

【画布与核心图形】
核心画布：一个固定的白板区域，不换画布。
核心图形：一个能证明知识点的图形系统，例如流程图、坐标轴、对比框、因果箭头、时间线、漏斗或简化示意图。

【分镜与绘制节奏】
0–3秒：冲突钩子。笔尖快速画出错误假设、红色问号或断裂箭头，立即制造悬念。动作慢、清楚、可见。
中文声音：“一句短中文问题或冲突句”
画面文字：“一个短中文关键词或符号”
声音：马克笔划过白板声、轻微节奏音

3–8秒：错误信念可视化。用一个框图、箭头或小图标把错误理解画出来，新增元素不超过三个。
中文声音：“一句短中文错误信念句”
画面文字：“短中文标签，标在图形旁”
声音：笔尖摩擦声、轻微停顿

8–12秒：反转证据。用强调色补上一条箭头、数据点、对比框或遮罩揭示，证明错误信念不成立。
中文声音：“一句短中文反转句”
画面文字：“短中文证据标签”
声音：一笔落下的清脆声

12–15秒：知识金句。镜头停在完整图形上，最后补一个圈、下划线或小箭头作为记忆点。
中文声音：“一句中文金句，最好12字以内”
画面文字：“短中文关键词或问题钩子”
声音：轻微落点声，环境声保留

【正向约束】
{continuity_identity_rule}，板书清晰，图形简洁，笔画出现顺序明确，镜头运动流畅，画布元素位置连续，知识点只落在一个核心图形变化上，不重新开场。"""

        if visual_mode == "whiteboard_comic":
            return f"""【承接要求】
{continuity_block}
{reference_block}

【漫画白板视觉系统】
一个连续的竖屏白板画布，白色背景，粗黑手绘线条，少量红/蓝/黄色强调。主视觉是稳定的2D涂鸦角色、表情符号、漫画气泡、箭头、对比框和简单图解。画面像典型YouTube教育漫画白板，不出现真人写实表演。

【画布与角色锁定】
核心画布：固定9:16白板区域，不换画布。
视觉角色：两个简化小人、两个图标或两个概念角色，轮廓、表情风格、颜色标签保持一致。
核心图形：一个可扩展的漫画式解释图，例如分镜格、因果箭头、对比框、流程路线、时间线或漏斗。

【分镜与绘制节奏】
0–3秒：漫画冲突钩子。画出夸张表情、红色问号、断裂箭头或气泡对白，立刻制造误解。
中文声音：“一句短中文问题或冲突句”
画面文字：“一个短中文关键词或符号”
声音：白板笔声、轻快弹跳音

3–8秒：错误信念可视化。用气泡、箭头和最多三个新元素把错误理解画出来。
中文声音：“一句短中文错误信念句”
画面文字：“短中文标签，贴在漫画图形旁”
声音：笔尖摩擦声、轻微停顿

8–12秒：反转证据。用强调色补一条箭头、打叉、放大框或新证据图标，让错误信念翻转。
中文声音：“一句短中文反转句”
画面文字：“短中文证据标签”
声音：一笔落下的清脆声或小鼓点

12–15秒：知识金句。完整漫画白板图停住，最后加圈、下划线或箭头；最终画面必须在15.0秒内清楚停稳。
中文声音：“一句中文金句，最好12字以内”
画面文字：“短中文关键词或问题钩子”
声音：轻微落点声

【正向约束】
{continuity_identity_rule}，2D手绘角色造型稳定，气泡文字清晰，分镜简洁，箭头方向连续，元素数量克制，最后画面在15.0秒内完整停住，不重新开场。"""

        return f"""【承接要求】
{continuity_block}
{reference_block}

【人物/视觉系统】
角色A：年龄、外貌、服装、情绪、说话方式；如果 visual_mode 不是真人，则改写为稳定的主视觉角色、图标或对象。
角色B：年龄、外貌、服装、情绪、说话方式；如果 visual_mode 不是真人，则改写为稳定的对立角色、图标或对象。

【场景】
一个具体清楚的场景或画面系统，不换地点/界面/画布。
核心道具：一个可触摸、可变化、可证明知识点的道具、界面元素、图形或视觉隐喻。

【镜头与剧情】
0–3秒：冲突钩子。近景/特写。角色A做出反常动作、指责角色B，或主视觉元素出现反常变化。动作慢、清楚、可见。
对白：A：“一句短中文冲突台词”
画面文字：“短中文视觉标签，不能复写对白”
声音：脚步声/呼吸声/物件碰撞声/低频紧张音

3–8秒：错误信念可视化。角色B按照错误理解操作道具/界面/图形，镜头给手部、道具、屏幕或图形特写。
对白：B：“一句短中文错误信念台词”
画面文字：“道具、屏幕或白板上的短中文关键词”
声音：道具声音、环境声

8–12秒：反转证据。道具、屏幕或图形结果变化，证明错误信念不成立。
对白：A：“一句短中文反转台词”
画面文字：“短中文证据标签”
声音：音乐瞬间收紧或停顿

12–15秒：知识金句。人物看着道具或对方，不看镜头讲课；非真人模式则停在最终图形、道具或界面状态。
对白：A：“一句中文金句，最好12字以内”
画面文字：“短中文关键词或问题钩子”
声音：轻微落点声，环境声保留

【正向约束】
{continuity_identity_rule}，关键画面文字清晰，画面稳定，镜头运动流畅，道具/屏幕/角色/图形状态连续，情绪递进明确，不重新开场。"""

    def _visual_mode_continuity_rule(self, visual_mode: str) -> str:
        rules = {
            "realistic_microdrama": "人物面部稳定，五官清晰，服装一致，发型一致，动作自然，口型与中文对白同步，光线自然",
            "animated_comic": "角色造型统一，线条粗细一致，色块稳定，表情风格一致，画面比喻连续",
            "anthropomorphic_objects": "拟人角色外形、颜色、表情、标志物和角色关系保持一致",
            "prop_experiment": "道具状态、手部动作、实验步骤、结果变化和中文金句清楚连续",
            "screenlife": "屏幕界面、聊天对象、应用样式、文字层级和操作步骤保持连续",
            "business_drama": "商业场景、核心道具、数据卡片、人物决策压力和反馈证据保持连续",
            "whiteboard_explainer": "白板画布、笔迹粗细、强调色、图形位置、箭头方向、板书关键词和分步绘制节奏保持连续",
            "whiteboard_comic": "漫画白板画布、2D涂鸦角色造型、粗黑线条、气泡样式、强调色、箭头方向、分镜位置和中文关键词保持连续",
        }
        return rules.get(visual_mode, rules["realistic_microdrama"])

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
            "承接上一段视频，保持同一人物/视觉角色、同一服装/造型、同一场景/画布逻辑、"
            "同一光线/画面规则、同一道具/图形状态、同一情绪发展，不重新开场。"
        )
        reference_line = (
            "@上一段视频用于参考人物/视觉角色外观、服装/造型、场景/画布光影、镜头节奏、"
            "情绪状态和最后一帧构图，不改变人物/视觉角色身份，不重新开场。"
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
        episode_duration_seconds: int,
        segments_per_episode: int,
        total_segments: int,
        optional_style_direction: str,
        visual_mode: str,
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
                episode_duration_seconds=episode_duration_seconds,
                segments_per_episode=segments_per_episode,
                optional_style_direction=optional_style_direction,
                visual_mode=visual_mode,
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
            episode["episode_duration_seconds"] = episode_duration_seconds
            episode["segment_count"] = segments_per_episode
            episode["segments"] = self._normalize_series_segment_plans(
                episode.get("segments"),
                episode_number=index,
                segments_per_episode=segments_per_episode,
            )
            normalized.append(self._normalize_series_episode_plan(episode))

        if len(normalized) != episode_count:
            raise ValueError(
                f"{self._provider_label()} series plan could not be normalized to the requested episode count"
            )

        payload["episodes"] = normalized
        payload["episode_duration_seconds"] = episode_duration_seconds
        payload["segments_per_episode"] = segments_per_episode
        payload["total_segments"] = total_segments
        payload["optional_style_direction"] = optional_style_direction
        payload["visual_mode"] = visual_mode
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

    def _fallback_visual_mode(self, *, visual_mode: str, optional_style_direction: str) -> str:
        if visual_mode and visual_mode != "auto":
            return self._resolve_visual_mode({"visual_mode": visual_mode})

        style_hint = optional_style_direction.lower()
        if any(keyword in style_hint for keyword in ("youtube", "comic", "漫画", "涂鸦", "气泡")) and any(
            keyword in style_hint for keyword in ("whiteboard", "白板", "手绘")
        ):
            return "whiteboard_comic"
        if any(keyword in style_hint for keyword in ("whiteboard", "白板", "simi", "lamina")):
            return "whiteboard_explainer"

        return "animated_comic"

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

    def _normalize_series_segment_plans(
        self,
        raw_segments: Any,
        *,
        episode_number: int,
        segments_per_episode: int,
    ) -> list[dict[str, Any]]:
        segments = raw_segments if isinstance(raw_segments, list) else []
        normalized = []
        for segment_number in range(1, segments_per_episode + 1):
            raw_segment = {}
            for candidate in segments:
                if not isinstance(candidate, dict):
                    continue
                if int(candidate.get("segment_number") or 0) == segment_number:
                    raw_segment = candidate
                    break

            global_segment_number = (episode_number - 1) * segments_per_episode + segment_number
            start = (segment_number - 1) * 15
            end = segment_number * 15
            normalized.append(
                {
                    "episode_number": episode_number,
                    "segment_number": segment_number,
                    "global_segment_number": global_segment_number,
                    "segment_role": raw_segment.get("segment_role")
                    or ("开场段落" if global_segment_number == 1 else "连续段落"),
                    "time_range_in_episode": raw_segment.get("time_range_in_episode")
                    or f"{start}-{end}秒",
                    "learning_micro_goal": raw_segment.get("learning_micro_goal")
                    or "推进一个清晰、可视化的知识点。",
                    "dramatic_function": raw_segment.get("dramatic_function")
                    or "用冲突、错误信念、证据反转和中文金句推进。",
                    "opening_state": raw_segment.get("opening_state")
                    or ("建立世界、角色和第一冲突。" if global_segment_number == 1 else "承接上一段最后一帧。"),
                    "ending_state": raw_segment.get("ending_state")
                    or "留下下一段可继承的视觉、情绪和道具状态。",
                    "continuity_bridge_to_next_segment": raw_segment.get(
                        "continuity_bridge_to_next_segment"
                    )
                    or "下一段直接承接，不重新开场。",
                }
            )
        return normalized

    def _normalize_series_episode_plan(self, episode_plan: dict[str, Any]) -> dict[str, Any]:
        payoff = (
            episode_plan.get("cliffhanger_or_payoff")
            or episode_plan.get("ending_beat")
            or episode_plan.get("continuity_bridge")
            or ""
        )
        script_summary = (
            episode_plan.get("script_summary")
            or episode_plan.get("episode_arc")
            or payoff
        )
        ending_beat = episode_plan.get("ending_beat") or payoff
        continuity_bridge = episode_plan.get("continuity_bridge") or ending_beat
        episode_number = int(episode_plan.get("episode_number") or 1)
        segment_count = int(episode_plan.get("segment_count") or 1)
        segments = self._normalize_series_segment_plans(
            episode_plan.get("segments"),
            episode_number=episode_number,
            segments_per_episode=segment_count,
        )
        return {
            "episode_number": episode_number,
            "episode_title": episode_plan.get("episode_title")
            or episode_plan.get("title")
            or "",
            "episode_duration_seconds": episode_plan.get("episode_duration_seconds") or segment_count * 15,
            "segment_count": segment_count,
            "episode_learning_goal": episode_plan.get("episode_learning_goal")
            or episode_plan.get("learning_goal")
            or "",
            "episode_emotional_goal": episode_plan.get("episode_emotional_goal")
            or episode_plan.get("emotional_goal")
            or "",
            "episode_arc": episode_plan.get("episode_arc") or script_summary,
            "learning_goal": episode_plan.get("learning_goal") or "",
            "emotional_goal": episode_plan.get("emotional_goal") or "",
            "dramatic_conflict": episode_plan.get("dramatic_conflict") or "",
            "visual_hook": episode_plan.get("visual_hook") or "",
            "script_summary": script_summary,
            "ending_beat": ending_beat,
            "continuity_bridge": continuity_bridge,
            "cliffhanger_or_payoff": payoff,
            "segments": segments,
        }

    def _string_or_default(self, value: Any, default: str) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip()

        return default

    def _build_fallback_prompt(self, topic: str) -> str:
        return (
            "15秒，9:16竖屏，写实教育微短剧风格，真实手机电影质感，轻微手持镜头，自然光，人物面部稳定，服装一致，动作自然，口型与中文对白同步，关键道具文字或屏幕文字清晰。\n\n"
            "【承接要求】\n这是第一段，建立人物、场景、道具、错误信念和第一冲突。\n\n"
            "【人物】\n角色A：25岁左右，疲惫但敏锐，灰色帽衫，语速短促，情绪压着火。\n角色B：25岁左右，固执防御，深色外套，急着证明自己没错。\n\n"
            f"【场景】\n一间真实凌乱的书桌旁，不换地点。\n核心道具：桌上一件能代表“{topic}”的可触摸物件，状态会发生清楚变化。\n\n"
            "【镜头与剧情】\n"
            f"0–3秒：手持近景，角色A把核心道具推到角色B面前，物件发出一声闷响。对白：A：“你看，你把它弄反了。” 画面文字：“错误直觉” 声音：物件碰桌声、紧张呼吸声。\n"
            f"3–8秒：手部特写，角色B按最直觉的错误理解操作道具，结果越弄越乱。对白：B：“这不是一直都这样吗？” 画面文字：“直觉失效” 声音：轻微摩擦声、房间底噪。\n"
            f"8–12秒：道具状态突然显出反向证据，角色A停住B的手。对白：A：“错就错在这一步。” 画面文字：“证据变了” 声音：音乐短暂停顿。\n"
            f"12–15秒：镜头停在道具最终状态，角色A看着道具说金句。对白：A：“看变化，别猜。” 画面文字：“看变化” 声音：轻微落点声、环境声保留。\n\n"
            "【正向约束】\n人物面部稳定，五官清晰，服装一致，发型一致，动作自然，手部结构正常，口型与中文对白同步，关键画面文字清晰，画面稳定，光线自然，镜头运动流畅，道具状态连续，情绪递进明确。\n\n"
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
        episode_duration_seconds: int = 15,
        segments_per_episode: int = 1,
        optional_style_direction: str = "",
        visual_mode: str = "auto",
        audience_level: str = "beginner",
        style_intensity: str = "balanced",
        language: str = "Chinese",
    ) -> dict[str, Any]:
        total_segments = episode_count * segments_per_episode
        chosen_visual_mode = self._fallback_visual_mode(
            visual_mode=visual_mode,
            optional_style_direction=optional_style_direction,
        )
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

            segment_plans = []
            for segment_number in range(1, segments_per_episode + 1):
                global_segment_number = (index - 1) * segments_per_episode + segment_number
                if global_segment_number == 1:
                    role = "opening"
                    opening_state = "建立两个地图角色、争执场景、核心视觉隐喻和第一冲突。"
                elif index == episode_count and segment_number == segments_per_episode:
                    role = "final_series_payoff"
                    opening_state = "直接承接上一段最后一帧，进入最终知识落点。"
                elif segment_number == segments_per_episode:
                    role = "episode_payoff"
                    opening_state = "承接本集上一段的道具/角色状态，给本集 payoff 或 cliffhanger。"
                else:
                    role = "continuation"
                    opening_state = "承接上一段最后一帧，不重新开场。"

                start = (segment_number - 1) * 15
                end = segment_number * 15
                segment_plans.append(
                    {
                        "episode_number": index,
                        "segment_number": segment_number,
                        "global_segment_number": global_segment_number,
                        "segment_role": role,
                        "time_range_in_episode": f"{start}-{end}秒",
                        "learning_micro_goal": f"用一个可见变化推进 {topic} 的第 {global_segment_number} 个微知识点。",
                        "dramatic_function": "让错误信念在角色冲突中被证据反转。",
                        "opening_state": opening_state,
                        "ending_state": "保留同一视觉系统、核心道具状态、情绪压力和下一段起手动作。",
                        "continuity_bridge_to_next_segment": "下一段直接承接最后一帧的角色位置、道具状态和情绪压力，不重新开场。",
                    }
                )

            episode_plans.append(
                {
                    "episode_number": index,
                    "episode_title": f"{topic}：第{index}段",
                    "episode_duration_seconds": episode_duration_seconds,
                    "segment_count": segments_per_episode,
                    "episode_learning_goal": f"用多个15秒片段讲清 {topic} 的一个关键层次。",
                    "episode_emotional_goal": "压力中的好奇，最后通过视觉反转获得清晰。",
                    "episode_arc": "从错误直觉开始，经由可见测试升级，到 payoff 或 cliffhanger 结束。",
                    "learning_goal": f"用一个具体可见的变化讲清 {topic} 的一个关键点。",
                    "emotional_goal": "压力中的好奇，最后通过视觉反转获得清晰。",
                    "dramatic_conflict": conflict,
                    "visual_hook": f"一个代表 {topic} 的触感道具出现反常变化。",
                    "script_summary": "用前3秒冲突钩子、可见错误信念、中文对白和中文金句，把戏剧问题变成一个清晰学习点。",
                    "ending_beat": ending,
                    "continuity_bridge": bridge,
                    "cliffhanger_or_payoff": ending,
                    "segments": segment_plans,
                }
            )

        return {
            "series_title": f"{topic}：15秒反转",
            "logline": f"一部中文教育微短剧，让 {topic} 从争执开始，通过可见后果讲明白。",
            "topic": topic,
            "episode_count": episode_count,
            "episode_duration_seconds": episode_duration_seconds,
            "segments_per_episode": segments_per_episode,
            "total_segments": total_segments,
            "optional_style_direction": optional_style_direction,
            "visual_mode": visual_mode,
            "audience_level": audience_level,
            "style_intensity": style_intensity,
            "language": language,
            "format_strategy": {
                "visual_mode": chosen_visual_mode,
                "why_this_format": "抽象知识适合用清晰角色、可见比喻和连续冲突呈现。",
                "character_or_visual_system": "两个稳定角色围绕同一核心道具持续争执。",
                "continuity_risk": "角色造型、道具状态和最后一帧承接最容易断裂。",
                "seedmaker_feasibility": "每段只包含一个地点、一个可见动作和一个知识反转。",
                "style_rules": "所有创意、镜头、画面文字、对白和连续性说明使用中文。",
                "what_to_preserve_across_segments": "角色身份、视觉模式、核心道具、光线方向、情绪状态和最后一帧逻辑。",
            },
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
            "visual_bible": "导演控制信息用中文：同一9:16竖屏手持空间，实用光源，触感核心物件，不完美真实构图，克制演员数量；观众看到和听到的对白、屏幕文字、封面、发布文案和CTA全部用中文。",
            "emotional_arc": "冲突钩子、错误信念、升级、反转、中文金句和评论钩子。",
            "recurring_visual_motif": "同一物件每集带着一个可见变化回到画面。",
            "central_conflict": f"关于 {topic} 看似显而易见的判断，一被测试就失效。",
            "episodes": episode_plans,
            "episode_plans": episode_plans,
            "continuity_rules": [
                "保持一个连续的9:16竖屏视觉世界。",
                "使用粗粝手持真实感、可见纹理和不完美构图。",
                "导演控制信息、观众对白、口播、屏幕文字、封面、发布文案和CTA全部用中文。",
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
            f"@上一段视频用于参考人物/视觉角色外观、服装/造型、场景/画布光影、镜头节奏、情绪状态和最后一帧构图，不改变人物/视觉角色身份，不重新开场：{previous_video_url}。 "
            if previous_video_url
            else ""
        )
        scene_script = {
            "0:00-0:03_Hook": {
                "visual": "同一个真实竖屏场景里的手持近景，实用光打在角色紧张的脸上。",
                "action": "角色A在争吵中把核心道具推到角色B面前，动作慢而清楚。",
                "dialogue": f"你刚才的判断，把{topic}弄反了。",
                "screen_text": "错误直觉",
                "sound": "门被推响，紧张房间底噪，近距离呼吸声",
                "emotion": "愤怒指责、公开压力、无处后退",
            },
            "0:03-0:08_WrongBelief": {
                "visual": "过肩反应镜头，同一房间，两人之间只有一个触感物件。",
                "action": f"角色B按错误理解操作道具，让冲突背后的错误假设显出来：{conflict}",
                "dialogue": f"大家不都这么理解{topic}吗？",
                "screen_text": "错误信念",
                "sound": "物件摩擦声，短促吸气，微弱紧张节奏",
                "emotion": "轻蔑升高、防御性确定、旁观者震惊",
            },
            "0:08-0:12_ReversalEvidence": {
                "visual": "物件和主角克制表情的极近特写，反转落下时画面停稳。",
                "action": f"角色A指向准确可见的变化点，房间安静下来：{ending}",
                "dialogue": "不对，证据变了。",
                "screen_text": "证据变了",
                "sound": "环境声瞬间降低，轻微落点声，音乐停在最后一个词",
                "emotion": "克制笃定、对手失势、权力关系反转",
            },
            "0:12-0:15_GoldenLine": {
                "visual": "最后定格在道具最终状态，人物看着道具，不看镜头讲课。",
                "action": f"角色A用一句短金句把 {topic} 的知识落点压住。",
                "dialogue": "看变化，别猜。",
                "screen_text": "看变化",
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

        selected_visual_mode = self._resolve_visual_mode(series_plan)
        style_template = self._seedmaker_style_template(selected_visual_mode)
        continuity_rule = self._visual_mode_continuity_rule(selected_visual_mode)
        seedmaker_prompt = (
            f"{style_template}\n\n"
            "【承接要求】\n"
            + (
                "这是第一段，建立人物、场景、道具、错误信念和第一冲突。\n"
                if episode_number == 1
                else "承接上一段视频，保持同一人物/视觉角色、同一服装/造型、同一场景/画布逻辑、同一光线/画面规则、同一道具/图形状态、同一情绪发展，不重新开场。上一段视频用于参考人物/视觉角色外观、服装/造型、场景/画布光影、镜头节奏、情绪状态和最后一帧构图。\n"
            )
            + previous_reference
            + "\n【人物】\n"
            "角色A：25岁左右，灰色休闲上衣，眼神压着火，说话短促，负责指出错误。\n"
            "角色B：25岁左右，深色外套，表情防御，语气固执，代表错误信念。\n\n"
            f"【场景】\n{self._string_or_default(series_plan.get('world'), '同一处真实日常空间')}，不换地点。\n"
            f"核心道具：{continuity_passport['object_anchor']}\n\n"
            "【镜头与剧情】\n"
            f"0–3秒：{scene_script['0:00-0:03_Hook']['visual']} {scene_script['0:00-0:03_Hook']['action']} 对白：A：“{scene_script['0:00-0:03_Hook']['dialogue']}” 画面文字：“{scene_script['0:00-0:03_Hook']['screen_text']}” 声音：{scene_script['0:00-0:03_Hook']['sound']}\n"
            f"3–8秒：{scene_script['0:03-0:08_WrongBelief']['visual']} {scene_script['0:03-0:08_WrongBelief']['action']} 对白：B：“{scene_script['0:03-0:08_WrongBelief']['dialogue']}” 画面文字：“{scene_script['0:03-0:08_WrongBelief']['screen_text']}” 声音：{scene_script['0:03-0:08_WrongBelief']['sound']}\n"
            f"8–12秒：{scene_script['0:08-0:12_ReversalEvidence']['visual']} {scene_script['0:08-0:12_ReversalEvidence']['action']} 对白：A：“{scene_script['0:08-0:12_ReversalEvidence']['dialogue']}” 画面文字：“{scene_script['0:08-0:12_ReversalEvidence']['screen_text']}” 声音：{scene_script['0:08-0:12_ReversalEvidence']['sound']}\n"
            f"12–15秒：{scene_script['0:12-0:15_GoldenLine']['visual']} {scene_script['0:12-0:15_GoldenLine']['action']} 对白：A：“{scene_script['0:12-0:15_GoldenLine']['dialogue']}” 画面文字：“{scene_script['0:12-0:15_GoldenLine']['screen_text']}” 声音：{scene_script['0:12-0:15_GoldenLine']['sound']}\n\n"
            "【正向约束】\n"
            f"{continuity_rule}，关键画面文字清晰，画面稳定，镜头运动流畅，道具状态连续，情绪递进明确，不重新开场。\n\n"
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
