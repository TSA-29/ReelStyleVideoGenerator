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
```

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
  "topic": "coastline paradox",
  "episode_count": 3
}
```

Returns a local series id immediately with `queued` status. Planning, prompt generation, SeedMaker submission, and polling continue in the background. Episode count is limited to 1-5.

### Check Series Status

```http
GET /api/series/{series_id}/status
```

Returns series progress, the generated series plan once planning finishes, continuity state, episode statuses, and any error.

### List Series Episodes

```http
GET /api/series/{series_id}/episodes
```

Returns per-episode JSON records including the episode plan, generated SeedMaker prompt, SeedMaker task id, reference video URL, output video URL when ready, and status.

## Notes

- Generated prompt JSON files are stored locally in `generated_prompts/`.
- Series generation stores one `series_<id>.json` record and one `series_<id>_episode_<n>.json` record per episode.
- Video outputs and generated prompt records are ignored by Git.
- The frontend has its own README in `frontend/README.md` for Next.js-specific details.
