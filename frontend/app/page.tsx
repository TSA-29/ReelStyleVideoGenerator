"use client";

import { useEffect, useMemo, useRef, useState } from "react";

const API_BASE_URL = "http://127.0.0.1:8000";
const POLL_INTERVAL_MS = 5000;
const EPISODE_OPTIONS = [1, 2, 3, 4, 5];
const DURATION_OPTIONS = [15, 30, 45, 60];

type ApiErrorResponse = {
  detail?: string;
};

type VisualMode =
  | "auto"
  | "realistic_microdrama"
  | "animated_comic"
  | "anthropomorphic_objects"
  | "prop_experiment"
  | "screenlife"
  | "business_drama"
  | "whiteboard_explainer"
  | "whiteboard_comic";

type AudienceLevel = "beginner" | "intermediate" | "advanced";
type StyleIntensity = "grounded" | "balanced" | "dramatic";

type SegmentStatus = {
  episode_number: number;
  segment_number: number;
  global_segment_number: number;
  status: string;
  segment_plan?: {
    segment_role?: string;
    time_range_in_episode?: string;
    learning_micro_goal?: string;
    continuity_bridge_to_next_segment?: string;
  } | null;
  scene_script?: Record<string, unknown> | null;
  seedmaker_prompt?: string | null;
  previous_video_url?: string | null;
  output_video_url?: string | null;
  video_url?: string | null;
  output_duration_seconds?: number | null;
  duration_check_status?: string | null;
  duration_error?: string | null;
  rejected_video_url?: string | null;
  continuity_passport?: Record<string, unknown> | null;
  continuity_notes?: string | null;
  quality_check?: Record<string, unknown> | null;
  error?: string | null;
};

type EpisodeStatus = {
  episode_number: number;
  episode_title?: string;
  episode_duration_seconds?: number;
  segment_count?: number;
  episode_learning_goal?: string;
  episode_emotional_goal?: string;
  episode_arc?: string;
  status: string;
  segments?: SegmentStatus[];
  video_url?: string | null;
  error?: string | null;
};

type SeriesPlanEpisode = {
  episode_number: number;
  episode_title?: string;
  episode_arc?: string;
};

type SeriesPlan = {
  series_title?: string;
  logline?: string;
  visual_mode?: string;
  format_strategy?: {
    visual_mode?: string;
    why_this_format?: string;
  };
  episodes?: SeriesPlanEpisode[];
  episode_plans?: SeriesPlanEpisode[];
};

type SeriesGenerateResponse = {
  series_id: string;
  status: string;
  status_detail?: string;
  episode_count: number;
  episode_duration_seconds: number;
  segments_per_episode: number;
  completed_segments: number;
  total_segments: number;
  completed_episodes: number;
  total_episodes: number;
  visual_mode?: string;
  optional_style_direction?: string;
  series_plan?: SeriesPlan | null;
  episodes?: EpisodeStatus[];
  created_at?: string | null;
  updated_at?: string | null;
};

type SeriesStatusResponse = SeriesGenerateResponse & {
  topic: string;
  current_episode?: number | null;
  current_segment?: number | null;
  current_global_segment?: number | null;
  error?: string | null;
};

const visualModeOptions: { value: VisualMode; label: string }[] = [
  { value: "auto", label: "Auto" },
  { value: "whiteboard_comic", label: "YouTube Whiteboard Comic" },
  { value: "whiteboard_explainer", label: "Whiteboard Explainer" },
  { value: "animated_comic", label: "Animated Comic" },
  { value: "realistic_microdrama", label: "Realistic Microdrama" },
  { value: "anthropomorphic_objects", label: "Anthropomorphic Objects" },
  { value: "prop_experiment", label: "Prop Experiment" },
  { value: "screenlife", label: "Screenlife" },
  { value: "business_drama", label: "Business Drama" },
];

function getErrorMessage(error: unknown) {
  if (error instanceof Error && error.message) {
    return error.message;
  }
  return "Something went wrong. Please try again.";
}

function readApiError(data: ApiErrorResponse, fallback: string) {
  return data.detail?.trim() || fallback;
}

function formatStatus(status?: string | null) {
  if (!status) {
    return "Waiting";
  }
  return status
    .replaceAll("_", " ")
    .split(" ")
    .filter(Boolean)
    .map((part) => part[0].toUpperCase() + part.slice(1))
    .join(" ");
}

function isSeriesTerminal(status: string) {
  return ["completed", "failed", "partially_failed"].includes(status);
}

function getTone(status: string) {
  if (["completed", "succeeded", "success"].includes(status)) {
    return "tone-success";
  }
  if (
    [
      "failed",
      "failure",
      "error",
      "prompt_timeout",
      "submit_timeout",
      "generation_timeout",
      "duration_exceeded",
      "duration_check_failed",
    ].includes(status)
  ) {
    return "tone-danger";
  }
  if (["planning", "generating_prompt", "submitted", "processing"].includes(status)) {
    return "tone-active";
  }
  return "tone-idle";
}

function formatTime(value?: string | null) {
  if (!value) {
    return "Waiting";
  }
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) {
    return "Waiting";
  }
  return date.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function promptPreview(prompt?: string | null) {
  const trimmed = prompt?.trim();
  if (!trimmed) {
    return "Prompt appears after scripting.";
  }
  if (trimmed.length <= 260) {
    return trimmed;
  }
  return `${trimmed.slice(0, 260).trim()}...`;
}

function formatDuration(value?: number | null) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "Pending";
  }
  return `${value.toFixed(5)}s`;
}

function getProgressPercent(series: SeriesStatusResponse | null) {
  if (!series) {
    return 0;
  }
  if (series.status === "completed") {
    return 100;
  }
  const total = Math.max(1, series.total_segments || 1);
  const base = Math.round(((series.completed_segments || 0) / total) * 100);
  if (series.status === "planning") {
    return Math.max(5, base);
  }
  if (series.status === "failed") {
    return Math.max(8, base);
  }
  return Math.min(98, Math.max(4, base));
}

export default function Home() {
  const [seriesTopic, setSeriesTopic] = useState("");
  const [episodeCount, setEpisodeCount] = useState(2);
  const [episodeDurationSeconds, setEpisodeDurationSeconds] = useState(30);
  const [visualMode, setVisualMode] = useState<VisualMode>("whiteboard_comic");
  const [optionalStyleDirection, setOptionalStyleDirection] = useState(
    "typical YouTube comic whiteboard, 2D doodle characters, speech bubbles, arrows, simple diagrams",
  );
  const [audienceLevel, setAudienceLevel] = useState<AudienceLevel>("beginner");
  const [styleIntensity, setStyleIntensity] = useState<StyleIntensity>("balanced");
  const [series, setSeries] = useState<SeriesStatusResponse | null>(null);
  const [isGeneratingSeries, setIsGeneratingSeries] = useState(false);
  const [seriesError, setSeriesError] = useState<string | null>(null);
  const [seriesLastCheckedAt, setSeriesLastCheckedAt] = useState<string | null>(null);

  const seriesPollTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const segmentsPerEpisode = episodeDurationSeconds / 15;
  const requestedTotalSegments = episodeCount * segmentsPerEpisode;
  const progressPercent = getProgressPercent(series);
  const episodes = useMemo(() => series?.episodes || [], [series]);

  const clearSeriesPoll = () => {
    if (seriesPollTimeoutRef.current) {
      clearTimeout(seriesPollTimeoutRef.current);
      seriesPollTimeoutRef.current = null;
    }
  };

  const pollSeriesStatus = async (seriesId: string) => {
    try {
      setSeriesLastCheckedAt(new Date().toISOString());
      const response = await fetch(`${API_BASE_URL}/api/series/${seriesId}/status`, {
        method: "GET",
        headers: { "Content-Type": "application/json" },
        cache: "no-store",
      });
      const data = (await response.json()) as SeriesStatusResponse | ApiErrorResponse;
      if (!response.ok) {
        throw new Error(readApiError(data as ApiErrorResponse, "Failed to fetch status."));
      }

      const statusData = data as SeriesStatusResponse;
      setSeries(statusData);
      if (isSeriesTerminal(statusData.status)) {
        clearSeriesPoll();
        setIsGeneratingSeries(false);
        if (statusData.status !== "completed") {
          setSeriesError(statusData.error?.trim() || "Series stopped before completion.");
        }
        return;
      }

      seriesPollTimeoutRef.current = setTimeout(() => {
        void pollSeriesStatus(seriesId);
      }, POLL_INTERVAL_MS);
    } catch (err) {
      clearSeriesPoll();
      setIsGeneratingSeries(false);
      setSeriesError(getErrorMessage(err));
    }
  };

  const handleGenerateSeries = async () => {
    const trimmedTopic = seriesTopic.trim();
    if (!trimmedTopic) {
      setSeriesError("Enter a topic first.");
      return;
    }

    clearSeriesPoll();
    setIsGeneratingSeries(true);
    setSeries(null);
    setSeriesError(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/series/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          topic: trimmedTopic,
          episode_count: episodeCount,
          episode_duration_seconds: episodeDurationSeconds,
          optional_style_direction: optionalStyleDirection.trim() || null,
          visual_mode: visualMode,
          audience_level: audienceLevel,
          style_intensity: styleIntensity,
        }),
      });
      const data = (await response.json()) as SeriesGenerateResponse | ApiErrorResponse;
      if (!response.ok) {
        throw new Error(readApiError(data as ApiErrorResponse, "Failed to start series."));
      }

      const generationData = data as SeriesGenerateResponse;
      setSeries({
        ...generationData,
        topic: trimmedTopic,
      });
      void pollSeriesStatus(generationData.series_id);
    } catch (err) {
      clearSeriesPoll();
      setIsGeneratingSeries(false);
      setSeriesError(getErrorMessage(err));
    }
  };

  useEffect(() => {
    return () => clearSeriesPoll();
  }, []);

  return (
    <main className="studio-shell min-h-screen px-4 py-5 text-[var(--color-app-text)] sm:px-6 lg:px-8">
      <div className="mx-auto flex w-full max-w-7xl flex-col gap-5">
        <header className="studio-hero p-5 sm:p-6 lg:p-7">
          <div className="grid gap-5 lg:grid-cols-[minmax(0,1fr)_380px] lg:items-end">
            <div className="max-w-3xl">
              <div className="status-label">
                <span className="led led-red" />
                Series Console
              </div>
              <h1 className="mt-4 text-3xl font-extrabold sm:text-5xl">Plan. Render. Check.</h1>
              <p className="mt-3 max-w-2xl text-base leading-7 text-[var(--color-app-muted)]">
                Build connected Chinese shorts. Each SeedMaker segment is checked against the
                strict 15.00000s limit.
              </p>
            </div>

            <div className="readout-grid">
              <div className="readout-cell">
                <span>{episodeCount}</span>
                <small>Episodes</small>
              </div>
              <div className="readout-cell">
                <span>{episodeDurationSeconds}s</span>
                <small>Each</small>
              </div>
              <div className="readout-cell">
                <span>{requestedTotalSegments}</span>
                <small>Jobs</small>
              </div>
            </div>
          </div>
        </header>

        <section className="grid gap-5 lg:grid-cols-[minmax(320px,0.82fr)_minmax(0,1.18fr)]">
          <div className="studio-panel h-fit p-5 sm:p-6">
            <div className="panel-heading">
              <div>
                <p className="panel-kicker">Input</p>
                <h2>Series generator</h2>
              </div>
              <span className="metal-tag">Active</span>
            </div>

            <div className="mt-5 space-y-5">
              <label className="field-block">
                <span className="field-label">Topic</span>
                <textarea
                  value={seriesTopic}
                  onChange={(event) => setSeriesTopic(event.target.value)}
                  placeholder="为什么海岸线越量越长"
                  disabled={isGeneratingSeries}
                  className="studio-input min-h-28 resize-y"
                />
              </label>

              <div className="field-block">
                <span className="field-label">Episodes</span>
                <div className="segmented-grid">
                  {EPISODE_OPTIONS.map((count) => (
                    <button
                      key={count}
                      type="button"
                      onClick={() => setEpisodeCount(count)}
                      disabled={isGeneratingSeries}
                      className={`count-button ${episodeCount === count ? "is-active" : ""}`}
                    >
                      {count}
                    </button>
                  ))}
                </div>
              </div>

              <label className="field-block">
                <span className="field-label">Duration</span>
                <select
                  value={episodeDurationSeconds}
                  onChange={(event) => setEpisodeDurationSeconds(Number(event.target.value))}
                  disabled={isGeneratingSeries}
                  className="studio-input"
                >
                  {DURATION_OPTIONS.map((duration) => (
                    <option key={duration} value={duration}>
                      {duration} seconds
                    </option>
                  ))}
                </select>
              </label>

              <label className="field-block">
                <span className="field-label">Visual mode</span>
                <select
                  value={visualMode}
                  onChange={(event) => setVisualMode(event.target.value as VisualMode)}
                  disabled={isGeneratingSeries}
                  className="studio-input"
                >
                  {visualModeOptions.map((option) => (
                    <option key={option.value} value={option.value}>
                      {option.label}
                    </option>
                  ))}
                </select>
              </label>

              <label className="field-block">
                <span className="field-label">Style note</span>
                <textarea
                  value={optionalStyleDirection}
                  onChange={(event) => setOptionalStyleDirection(event.target.value)}
                  placeholder="typical YouTube comic whiteboard, speech bubbles, arrows"
                  disabled={isGeneratingSeries}
                  className="studio-input min-h-28 resize-y"
                />
              </label>

              <div className="grid gap-3 sm:grid-cols-2">
                <label className="field-block">
                  <span className="field-label">Audience</span>
                  <select
                    value={audienceLevel}
                    onChange={(event) => setAudienceLevel(event.target.value as AudienceLevel)}
                    disabled={isGeneratingSeries}
                    className="studio-input"
                  >
                    <option value="beginner">Beginner</option>
                    <option value="intermediate">Intermediate</option>
                    <option value="advanced">Advanced</option>
                  </select>
                </label>

                <label className="field-block">
                  <span className="field-label">Intensity</span>
                  <select
                    value={styleIntensity}
                    onChange={(event) => setStyleIntensity(event.target.value as StyleIntensity)}
                    disabled={isGeneratingSeries}
                    className="studio-input"
                  >
                    <option value="grounded">Grounded</option>
                    <option value="balanced">Balanced</option>
                    <option value="dramatic">Dramatic</option>
                  </select>
                </label>
              </div>

              <div className="spec-strip">
                <span>{episodeCount} episodes</span>
                <span>{segmentsPerEpisode} segments each</span>
                <strong>{requestedTotalSegments} SeedMaker jobs</strong>
              </div>

              <button
                type="button"
                onClick={() => void handleGenerateSeries()}
                disabled={isGeneratingSeries}
                className="studio-button-primary"
              >
                {isGeneratingSeries ? <span className="spinner" /> : null}
                {isGeneratingSeries ? "Generating" : "Generate"}
              </button>

              {seriesError ? <div className="alert-box">{seriesError}</div> : null}
            </div>
          </div>

          <div className="studio-panel p-5 sm:p-6">
            <div className="panel-heading">
              <div>
                <p className="panel-kicker">Output</p>
                <h2>Status</h2>
              </div>
              {series ? <span className={`status-chip ${getTone(series.status)}`}>{formatStatus(series.status)}</span> : null}
            </div>

            {!series && isGeneratingSeries ? (
              <div className="inline-status mt-5">
                <span className="spinner" />
                Starting job
              </div>
            ) : null}

            {series ? (
              <div className="mt-5 space-y-5">
                <section className="machine-display">
                  <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
                    <div className="max-w-2xl">
                      <p className="display-title">
                        {series.series_plan?.series_title || series.topic}
                      </p>
                      <p className="mt-2 text-sm leading-6">
                        {series.series_plan?.logline || "Planning will appear here."}
                      </p>
                      {series.series_plan?.format_strategy?.visual_mode ? (
                        <p className="mt-3 font-mono text-xs font-bold uppercase tracking-[0.08em]">
                          Mode: {formatStatus(series.series_plan.format_strategy.visual_mode)}
                        </p>
                      ) : null}
                    </div>
                    <div className="counter-badge">
                      {series.completed_segments}/{series.total_segments}
                    </div>
                  </div>

                  <div className="status-line mt-4">
                    {!isSeriesTerminal(series.status) ? <span className="spinner dark" /> : null}
                    <div>
                      <p>{series.status_detail || "Waiting for update."}</p>
                      <small>
                        Checked {formatTime(seriesLastCheckedAt)} | Updated{" "}
                        {formatTime(series.updated_at)}
                      </small>
                    </div>
                    <strong>{progressPercent}%</strong>
                  </div>

                  <div
                    className="progress-track mt-4"
                    aria-label={`Series progress ${progressPercent}%`}
                  >
                    <div className="progress-fill" style={{ width: `${progressPercent}%` }} />
                  </div>
                </section>

                <div className="space-y-4">
                  {episodes.map((episode) => (
                    <article key={episode.episode_number} className="episode-card">
                      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                        <div>
                          <p className="meta-line">
                            Episode {episode.episode_number} |{" "}
                            {episode.episode_duration_seconds || series.episode_duration_seconds}s |{" "}
                            {episode.segment_count || series.segments_per_episode} segments
                          </p>
                          <h3>{episode.episode_title || `Episode ${episode.episode_number}`}</h3>
                        </div>
                        <span className={`status-chip ${getTone(episode.status)}`}>
                          {formatStatus(episode.status)}
                        </span>
                      </div>

                      {episode.episode_arc || episode.episode_learning_goal ? (
                        <p className="mt-3 text-sm leading-6 text-[var(--color-app-muted)]">
                          {episode.episode_arc || episode.episode_learning_goal}
                        </p>
                      ) : null}

                      <div className="mt-4 divide-y divide-[var(--color-border-dark)]/30">
                        {(episode.segments || []).map((segment) => (
                          <section
                            key={`${episode.episode_number}-${segment.segment_number}`}
                            className="segment-row"
                          >
                            <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
                              <div>
                                <p className="meta-line">
                                  Segment {segment.segment_number} | Global{" "}
                                  {segment.global_segment_number}
                                </p>
                                <p className="font-semibold">
                                  {segment.segment_plan?.segment_role || "15-second unit"}
                                </p>
                              </div>
                              <span className={`status-chip ${getTone(segment.status)}`}>
                                {formatStatus(segment.status)}
                              </span>
                            </div>

                            {segment.segment_plan?.learning_micro_goal ? (
                              <p className="mt-2 text-sm leading-6 text-[var(--color-app-muted)]">
                                {segment.segment_plan.learning_micro_goal}
                              </p>
                            ) : null}

                            <div className="meter-grid mt-3">
                              <div>
                                <small>Time</small>
                                <strong>{segment.segment_plan?.time_range_in_episode || "15s"}</strong>
                              </div>
                              <div>
                                <small>Output</small>
                                <strong>{formatDuration(segment.output_duration_seconds)}</strong>
                              </div>
                              <div>
                                <small>Check</small>
                                <strong>{formatStatus(segment.duration_check_status)}</strong>
                              </div>
                              <div>
                                <small>Reference</small>
                                <strong>{segment.previous_video_url ? "Used" : "None"}</strong>
                              </div>
                            </div>

                            <details className="detail-box mt-3">
                              <summary>Generated prompt</summary>
                              <p>{promptPreview(segment.seedmaker_prompt)}</p>
                            </details>

                            {segment.continuity_notes || segment.continuity_passport ? (
                              <details className="detail-box mt-3">
                                <summary>Continuity</summary>
                                <pre>
                                  {segment.continuity_notes ||
                                    JSON.stringify(segment.continuity_passport, null, 2)}
                                </pre>
                              </details>
                            ) : null}

                            {segment.error || segment.duration_error ? (
                              <div className="alert-box mt-3">
                                {segment.error || segment.duration_error}
                              </div>
                            ) : null}

                            {segment.output_video_url || segment.video_url ? (
                              <div className="video-shell mt-3">
                                <div className="mx-auto aspect-[9/16] max-h-[520px] w-full max-w-[292px]">
                                  <video
                                    src={segment.output_video_url || segment.video_url || undefined}
                                    controls
                                    playsInline
                                    preload="none"
                                    className="h-full w-full object-cover"
                                  >
                                    Your browser does not support the video tag.
                                  </video>
                                </div>
                              </div>
                            ) : null}
                          </section>
                        ))}
                      </div>
                    </article>
                  ))}
                </div>
              </div>
            ) : (
              <div className="empty-state mt-5">No run yet.</div>
            )}
          </div>
        </section>
      </div>
    </main>
  );
}
