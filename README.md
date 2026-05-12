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
- Gemini API key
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
GEMINI_ENABLE_FALLBACK_PROMPT=true
```

The `.env` file is ignored by Git and should not be committed.

## Backend Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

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

## Notes

- Generated prompt JSON files are stored locally in `generated_prompts/`.
- Video outputs and generated prompt records are ignored by Git.
- The frontend has its own README in `frontend/README.md` for Next.js-specific details.
