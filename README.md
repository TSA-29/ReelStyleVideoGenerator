# ReelStyle Video Generator

ReelStyle Video Generator is a full-stack micro-drama and short-form video generator. The backend turns a user topic into a high-retention vertical video prompt with Gemini, sends it to SeedMaker for text-to-video generation, and exposes task status endpoints. The frontend is a Next.js app for interacting with the generator.

## Project Structure

```text
.
├── main.py                 # FastAPI application entrypoint
├── routers/                # API route handlers
├── services/               # Gemini, SeedMaker, and prompt persistence services
├── frontend/               # Next.js frontend
├── requirements.txt        # Python backend dependencies
└── generated_prompts/      # Local generated prompt records, ignored by Git
```

## Requirements

- Python 3.11+
- Node.js 20+
- npm
- Gemini API key or SiliconFlow API key
- SeedMaker API key

## Environment

Create a local `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
SEEDMAKER_API_KEY=your_seedmaker_api_key
CORS_ORIGINS=http://localhost:3000
```

Optional:

```env
LLM_PROVIDER=gemini
GEMINI_ENABLE_FALLBACK_PROMPT=true
SERIES_VIDEO_GENERATION_TIMEOUT_SECONDS=86400
```

`SERIES_VIDEO_GENERATION_TIMEOUT_SECONDS` controls how long the series runner waits for
each SeedMaker segment before marking it timed out. The default is 86400 seconds
(24 hours).

To use SiliconFlow instead of Gemini:

```env
LLM_PROVIDER=siliconflow
SILICONFLOW_API_KEY=your_siliconflow_api_key
SILICONFLOW_BASE_URL=https://api.siliconflow.com/v1
SILICONFLOW_MODEL=google/gemma-4-31B-it
SEEDMAKER_API_KEY=your_seedmaker_api_key
```

The `.env` file is ignored by Git and should not be committed.

## Backend Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

On Windows, activate the virtual environment with `.venv\Scripts\activate`.

The backend runs at `http://localhost:8000`.

## Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

The frontend runs at `http://localhost:3000`.

## API Endpoints

### Health Check

```http
GET /
```

Returns:

```json
{"status": "ok"}
```

### Generate Video

```http
POST /api/videos/generate
Content-Type: application/json

{
  "topic": "coastline paradox"
}
```

Returns a SeedMaker task id, processing status, and the generated prompt.

### Check Video Status

```http
GET /api/videos/{task_id}/status
```

Returns task status, video URL when available, errors when present, and the saved prompt.

### Generate Series

```http
POST /api/series/generate
Content-Type: application/json

{
  "topic": "为什么海岸线越量越长",
  "episode_count": 2,
  "episode_duration_seconds": 30,
  "optional_style_direction": "信息漫画风，像两个地图角色争吵",
  "visual_mode": "auto",
  "audience_level": "beginner",
  "style_intensity": "balanced"
}
```

Returns a local series id immediately with `queued` status. Planning, segment prompt generation, SeedMaker submission, and polling continue in the background.

Rules:

- `episode_count` is limited to 1-5.
- `episode_duration_seconds` must be `15`, `30`, `45`, or `60`; missing values default to `15`.
- SeedMaker still receives only 15-second jobs, so `segments_per_episode = episode_duration_seconds / 15`.
- `total_segments` is currently limited to 20.
- Missing `optional_style_direction` defaults to an empty string; missing `visual_mode` defaults to `auto`.
- `visual_mode` can be `auto`, `realistic_microdrama`, `animated_comic`, `anthropomorphic_objects`, `prop_experiment`, `screenlife`, `business_drama`, `whiteboard_explainer`, or `whiteboard_comic`.
- Completed SeedMaker outputs are accepted only when their measured duration is `<= 15.0` seconds. Over-length or unmeasurable clips fail the segment and are not used as future references.

### Check Series Status

```http
GET /api/series/{series_id}/status
```

Returns series progress, the generated series plan once planning finishes, continuity state, nested episode/segment statuses, and any error. Progress includes `completed_segments`, `total_segments`, `completed_episodes`, and `total_episodes`.

### List Series Episodes

```http
GET /api/series/{series_id}/episodes
```

Returns per-episode JSON records. Each episode contains segment records with the segment plan, generated scene script, SeedMaker prompt, SeedMaker task id, previous video URL, output video URL when ready, continuity passport, quality check, error, and status.

## Notes

- Generated prompt JSON files are stored locally in `generated_prompts/`.
- Series generation stores one canonical nested `series_<id>.json` record, compatibility `series_<id>_episode_<n>.json` records, and segment records named `series_<id>_episode_<n>_segment_<m>.json`.
- Video outputs and generated prompt records are ignored by Git.
- The frontend has its own README in `frontend/README.md` for Next.js-specific details.
