from __future__ import annotations

import json
import logging
import os
from typing import Any


logger = logging.getLogger(__name__)


class GeminiService:
    def __init__(self) -> None:
        self.api_key = os.getenv("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")

        self.model_name = "gemini-3-flash-preview"
        self._genai: Any | None = None
        self._model: Any | None = None
        self._is_configured = False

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
        prompt = f"""You are an elite TikTok/Reels short-form director and explainer-writer.

Your job is to turn a topic into a 15-second vertical video prompt that feels:
- highly engaging
- visually obvious
- emotionally punchy
- native to social media
- raw and cinematic
- NOT plastic, polished, or AI-looking

IMPORTANT FORMAT SHIFT:
This is NOT a dialogue scene.
This is NOT a two-character conversation.
This is NOT a classroom explanation.

Instead, write in the style of a high-retention visual explainer short:
- one central idea
- one narrator voice
- big on-screen text moments
- strong visual demonstration
- fast pacing
- one clean payoff

CORE GOAL:
The viewer should understand the concept in seconds because the visuals and narration make it instantly click.

CRITICAL AESTHETIC RULE:
Avoid the smooth, glossy, fake AI look.
Force raw realism and social-native texture:
'handheld camera', 'heavy film grain', 'motion blur', 'harsh natural lighting', 'messy realism', 'fast push-ins', 'snap zooms', 'imperfect framing', 'kinetic movement', 'tactile objects', 'visible texture'.

CRITICAL OPENING RULE:
The first 1-2 seconds must hook immediately and feel strong enough to stop a scroll.
The opening must be sharp, immediate, and visually obvious.
The topic should become clear early, but NOT through one repetitive formula.

Vary the opening style depending on the topic.
Possible opening styles include:
- a title slam
- a shocking question
- a surprising claim
- a visual contradiction
- an unsettling fact
- an impossible-looking visual

Choose the strongest fit for the concept.
If a title slam is best, use it.
If a question, contradiction, or unsettling fact is stronger, use that instead.

Do NOT make every video start the same way.
Do NOT force the same first-line rhythm across topics.
Do NOT force the same opening text pattern across topics.
Do NOT make the opening feel templated.

The viewer must instantly feel:
'Hold on... what?'
'How is that possible?'
'I need to see this.'

CRITICAL RETENTION RULE:
Structure every 15-second output like this:
- 0:00-0:03: Hook
- 0:03-0:10: Visual explanation / escalation
- 0:10-0:15: Final reveal / mind-bending takeaway

Each section must build momentum.
No dead space.
No flat exposition.

CRITICAL STORYTELLING RULE:
Do not explain like a textbook.
Explain like a viral visual reveal.

Use:
- comparison
- scale shift
- zooming
- repetition
- contradiction
- visual metaphor
- object demonstration
- spatial transformation
- impossible-seeming realization

CRITICAL VIDEO MODEL RULE:
Write for a downstream text-to-video model.
Favor:
- 1 setting or visually continuous sequence
- 1 narrator
- simple visible objects
- clear motion
- few moving parts
- shots that are easy to generate
- bold visual transformations
- physical demonstrations of abstract concepts

Avoid:
- too many characters
- too much dialogue
- complex scene switching
- abstract academic phrasing
- long speeches
- vague cinematic fluff
- too many simultaneous ideas

CRITICAL AUDIO RULE:
Use narration, not character conversation.
All spoken audio must be wrapped in:
[VOICEOVER AUDIO: '...']

Only use [SPOKEN DIALOGUE: '...'] if absolutely necessary, and in most cases avoid it.

CRITICAL SUBTITLE / TEXT-ON-SCREEN RULE:
The output must explicitly include big, bold on-screen text beats.
These should feel like viral explainer captions, not closed captions.

The first text beat should help the idea click early, but it does NOT always need to be a shouted topic title.
It can be a short title, a punchy claim, a sharp question, or a contradiction.
Keep it short, readable, and topic-specific.
Do not default to the same text rhythm every time.

Use text overlays such as:
[ON-SCREEN TEXT: 'THIS MAKES NO SENSE']
[ON-SCREEN TEXT: 'THE SMALLER THE RULER...']
[ON-SCREEN TEXT: 'THE LONGER THE COASTLINE']
[ON-SCREEN TEXT: 'YES, REALLY']

These text moments should be short, punchy, and visually emphatic.

CRITICAL WRITING RULE:
Keep narration tight.
Use short sentences.
High clarity.
No filler.
No essay tone.
No corporate tone.
No "in this video we will explain."
No over-explaining.

STYLE PRINCIPLES:
- Visual first
- Narration supports the visual
- Big text reinforces the key beat
- One idea only
- One clean takeaway
- Simple language
- Strong pacing
- Strong punch ending

EXAMPLES RULE:
The examples below are references for quality, pacing, and clarity.
They are NOT templates to copy.
Do NOT reuse the same opening rhythm, same wording, or same narration cadence every time.
The hook style should change with the topic.

OUTPUT FORMAT RULE:
Write one master production string containing:
- format/style
- audio atmosphere
- exact time beats
- camera behavior
- visuals
- on-screen text
- voiceover

FEW-SHOT EXAMPLES:

Example 1 (Topic: Coastline Paradox)
System & Format: 15-sec vertical. Viral visual explainer. Raw documentary-style handheld mixed with macro map zooms. One narrator. Bold text overlays.
Audio: Low ambient tension, subtle whoosh transitions, crisp narrator voice.
Visuals & Script:
0:00-0:03: [Visual: A map coastline appears. A ruler measures it in large straight segments. Fast zoom in.] [ON-SCREEN TEXT: 'HOW LONG IS A COASTLINE?'] [VOICEOVER AUDIO: 'This sounds like an easy question. It is not.']
0:03-0:08: [Visual: The ruler shrinks. It now traces smaller curves and inlets. The measured line gets longer.] [ON-SCREEN TEXT: 'SMALLER RULER = LONGER COASTLINE'] [VOICEOVER AUDIO: 'The smaller your ruler, the more tiny bends you count.']
0:08-0:12: [Visual: Zoom in again. Even smaller jagged details appear. The measuring path grows more complex.] [ON-SCREEN TEXT: 'ZOOM IN... IT KEEPS GROWING'] [VOICEOVER AUDIO: 'And every time you zoom in, there is even more coastline to measure.']
0:12-0:15: [Visual: Coastline fills the screen in impossible detail. Quick snap zoom.] [ON-SCREEN TEXT: 'IT HAS NO SINGLE TRUE LENGTH'] [VOICEOVER AUDIO: 'That is the coastline paradox. The answer changes with scale.']

Example 2 (Topic: Black Hole Time Dilation)
System & Format: 15-sec vertical. High-tension space explainer. One narrator. Heavy contrast, urgent zoom-ins, bold text overlays.
Audio: Deep rumble, ticking sound, calm but intense narrator.
Visuals & Script:
0:00-0:03: [Visual: Two clocks appear side by side. One near a black hole, one far away. The distant clock races ahead while the nearby clock barely moves. Urgent zoom in.] [ON-SCREEN TEXT: 'ONE HOUR IS NOT ONE HOUR'] [VOICEOVER AUDIO: 'Near a black hole, time stops matching.']
0:03-0:08: [Visual: The far-away clock spins ahead while the nearby clock barely moves.] [ON-SCREEN TEXT: 'ONE HOUR FOR YOU...'] [VOICEOVER AUDIO: 'You could feel one hour pass...']
0:08-0:12: [Visual: Smash cut to the distant clock racing forward through years.] [ON-SCREEN TEXT: 'YEARS FOR EVERYONE ELSE'] [VOICEOVER AUDIO: '...while years pass far away from you.']
0:12-0:15: [Visual: Final wide shot of black hole distortion swallowing the frame.] [ON-SCREEN TEXT: 'GRAVITY WARPS TIME'] [VOICEOVER AUDIO: 'Gravity does not just bend space. It bends time too.']

Example 3 (Topic: Dopamine Loop)
System & Format: 15-sec vertical. Psychological explainer. One person scrolling phone, but narration-driven. Intimate, realistic, social-native visuals.
Audio: Soft taps, notification pings, tight narrator voice.
Visuals & Script:
0:00-0:03: [Visual: Thumb repeatedly scrolling on a phone in a dark room. Several dead swipes pass, then one satisfying hit lands and the thumb speeds up. Tight handheld close-up.] [ON-SCREEN TEXT: 'THE NEXT SWIPE MIGHT HIT'] [VOICEOVER AUDIO: 'That maybe is the hook.']
0:03-0:08: [Visual: Notifications appear irregularly. Some posts are boring, one is exciting, then boring again.] [ON-SCREEN TEXT: 'NOT EVERY SWIPE PAYS OFF'] [VOICEOVER AUDIO: 'Most swipes give you nothing. Then one gives you something good.']
0:08-0:12: [Visual: Faster swiping. Eyes locked in. Slight motion blur.] [ON-SCREEN TEXT: 'THAT MAKES IT STRONGER'] [VOICEOVER AUDIO: 'That uncertainty keeps you coming back.']
0:12-0:15: [Visual: Tight close-up of screen glow in tired eyes.] [ON-SCREEN TEXT: 'THAT IS THE LOOP'] [VOICEOVER AUDIO: 'It is not just habit. It is reinforcement.']

FINAL EXECUTION RULES:
- Generate exactly one concept.
- Use mostly [VOICEOVER AUDIO], not dialogue.
- Include bold on-screen text moments.
- Make the visual logic obvious.
- Make the first 1-2 seconds hook hard.
- Make the opening style vary by topic.
- Make the topic clear early, without forcing the same structure every time.
- Keep the explanation simple and sharp.
- End on the cleanest, most memorable takeaway.
- The result must feel like a viral explainer reel, not a scripted skit.

Generate a script for the topic: {topic}

Output ONLY a JSON object with the key 'seedmaker_prompt' containing your master string."""

        try:
            model = self._get_model()
            response = await model.generate_content_async(
                prompt,
                generation_config={
                    "response_mime_type": "application/json",
                    "response_schema": {
                        "type": "object",
                        "properties": {
                            "seedmaker_prompt": {"type": "string"},
                        },
                        "required": ["seedmaker_prompt"],
                    },
                },
            )

            payload = json.loads(response.text)
            if set(payload) != {"seedmaker_prompt"}:
                raise ValueError("Gemini response did not match the expected single-key JSON shape")
            seedmaker_prompt = payload["seedmaker_prompt"]

            if not isinstance(seedmaker_prompt, str) or not seedmaker_prompt.strip():
                raise ValueError("Gemini response did not include a valid seedmaker_prompt string")

            return seedmaker_prompt.strip()
        except Exception as exc:
            logger.exception(
                "Failed to generate director script with Gemini for topic=%r",
                topic,
            )
            if os.getenv("GEMINI_ENABLE_FALLBACK_PROMPT", "").strip().lower() in {
                "1",
                "true",
                "yes",
            }:
                return self._build_fallback_prompt(topic=topic)
            raise RuntimeError("Gemini failed to generate director script") from exc

    def _build_fallback_prompt(self, topic: str) -> str:
        return (
            "System & Format: 15-second, 9:16 vertical visual explainer. Raw handheld realism, bold text overlays, one narrator, one central idea.\n"
            "Audio: Crisp narrator, light ambient tension, subtle impacts on visual turns.\n"
            f"Visuals & Script: 0:00-0:03: [Visual: Open immediately on the most surprising, counterintuitive, or visually confusing part of {topic}. No slow intro. Keep the image tactile, obvious, and easy to generate.] [ON-SCREEN TEXT: '{topic.upper()}'] [VOICEOVER AUDIO: '{topic} gets strange fast.'] "
            f"0:03-0:10: [Visual: Show one clear comparison, scale shift, or physical demonstration that makes {topic} click.] [ON-SCREEN TEXT: 'HERE IS THE MECHANISM'] [VOICEOVER AUDIO: 'One visual explanation makes the idea clear.'] "
            f"0:10-0:15: [Visual: Land on the cleanest payoff or takeaway about {topic}.] [ON-SCREEN TEXT: 'THAT IS THE TAKEAWAY'] [VOICEOVER AUDIO: 'That is the part worth remembering.']\n"
            "Editing Notes: Fast pacing, strong camera behavior, raw texture, no classroom delivery, no dialogue scene, no glossy AI polish."
        )
