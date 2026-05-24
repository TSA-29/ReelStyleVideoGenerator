"use client";

import { useEffect, useMemo, useRef, useState } from "react";

const API_BASE_URL = "http://127.0.0.1:8000";
const POLL_INTERVAL_MS = 5000;
const EPISODE_OPTIONS = [1, 2, 3, 4, 5];

type ApiErrorResponse = {
  detail?: string;
};

type EpisodeStatus = {
  episode_number: number;
  episode_title?: string;
  status: string;
  scene_script?: Record<string, unknown> | null;
  educational_reveal?: string | null;
  seedmaker_prompt?: string | null;
  video_url?: string | null;
  error?: string | null;
  script_summary?: string;
  final_quality_score?: number | null;
  previous_episode_script_used?: boolean;
  previous_video_reference_used?: boolean;
  reference_video_url?: string | null;
};

type SeriesPlanEpisode = {
  episode_number: number;
  episode_title: string;
  script_summary?: string;
};

type SeriesPlan = {
  series_title?: string;
  logline?: string;
  episode_plans?: SeriesPlanEpisode[];
};

type SeriesGenerateResponse = {
  series_id: string;
  status: string;
  status_detail?: string;
  episode_count: number;
  series_plan?: SeriesPlan | null;
  episodes?: EpisodeStatus[];
  created_at?: string | null;
  updated_at?: string | null;
};

type SeriesStatusResponse = {
  series_id: string;
  topic: string;
  episode_count: number;
  status: string;
  status_detail?: string;
  current_episode?: number | null;
  error?: string | null;
  series_plan?: SeriesPlan | null;
  episodes?: EpisodeStatus[];
  created_at?: string | null;
  updated_at?: string | null;
};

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

function getEpisodeTone(status: string) {
  if (["completed", "succeeded", "success"].includes(status)) {
    return "border-emerald-300/40 bg-emerald-300/12 text-emerald-100";
  }

  if (["failed", "failure", "error"].includes(status)) {
    return "border-rose-300/40 bg-rose-300/12 text-rose-100";
  }

  if (
    [
      "generating_prompt",
      "generating_video",
      "generating_episode",
      "polling_episode",
      "processing",
    ].includes(status)
  ) {
    return "border-cyan-300/40 bg-cyan-300/12 text-cyan-100";
  }

  return "border-white/12 bg-white/6 text-slate-300";
}

function isEpisodeActive(series: SeriesStatusResponse, episodeNumber: number) {
  return Boolean(
    series.current_episode === episodeNumber &&
      ["generating_prompt", "generating_video", "generating_episode", "polling_episode"].includes(
        series.status,
      ),
  );
}

function getActiveStep(series: SeriesStatusResponse) {
  if (series.status_detail?.trim()) {
    return series.status_detail.trim();
  }

  if (series.status === "planning") {
    return "Building the story arc and continuity rules.";
  }

  if (series.current_episode) {
    if (series.status === "generating_prompt" || series.status === "generating_episode") {
      return `Scripting Episode ${series.current_episode} from the previous handoff.`;
    }

    if (series.status === "generating_video" || series.status === "polling_episode") {
      return `Rendering Episode ${series.current_episode} in SeedMaker.`;
    }
  }

  return "Waiting for the next series update.";
}

function getSeriesProgressPercent(
  series: SeriesStatusResponse,
  completedEpisodeCount: number,
) {
  if (series.status === "completed") {
    return 100;
  }

  if (series.status === "failed" || series.status === "partially_failed") {
    return Math.max(8, Math.round((completedEpisodeCount / series.episode_count) * 100));
  }

  if (series.status === "planning") {
    return 8;
  }

  const activeEpisode = series.current_episode || completedEpisodeCount + 1;
  const activeEpisodeIndex = Math.max(0, activeEpisode - 1);
  let activeEpisodeProgress = 0;

  if (series.status === "generating_prompt" || series.status === "generating_episode") {
    activeEpisodeProgress = 0.35;
  }

  if (series.status === "generating_video" || series.status === "polling_episode") {
    activeEpisodeProgress = 0.75;
  }

  const progress =
    ((activeEpisodeIndex + activeEpisodeProgress) / series.episode_count) * 100;
  return Math.min(98, Math.max(4, Math.round(progress)));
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
    return "Prompt preview will appear after this episode is scripted.";
  }

  if (trimmed.length <= 260) {
    return trimmed;
  }

  return `${trimmed.slice(0, 260).trim()}...`;
}

export default function Home() {
  const [seriesTopic, setSeriesTopic] = useState("");
  const [episodeCount, setEpisodeCount] = useState(3);
  const [series, setSeries] = useState<SeriesStatusResponse | null>(null);
  const [isGeneratingSeries, setIsGeneratingSeries] = useState(false);
  const [seriesError, setSeriesError] = useState<string | null>(null);
  const [seriesLastCheckedAt, setSeriesLastCheckedAt] = useState<string | null>(null);

  const seriesPollTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const clearSeriesPoll = () => {
    if (seriesPollTimeoutRef.current) {
      clearTimeout(seriesPollTimeoutRef.current);
      seriesPollTimeoutRef.current = null;
    }
  };

  const episodes = useMemo(() => {
    if (!series) {
      return [];
    }

    const statusByNumber = new Map(
      (series.episodes || []).map((episode) => [episode.episode_number, episode]),
    );
    const planByNumber = new Map(
      (series.series_plan?.episode_plans || []).map((episode) => [
        episode.episode_number,
        episode,
      ]),
    );

    return Array.from({ length: series.episode_count }, (_, index) => {
      const episodeNumber = index + 1;
      const statusEpisode = statusByNumber.get(episodeNumber);
      const planEpisode = planByNumber.get(episodeNumber);

      return {
        episode_number: episodeNumber,
        episode_title:
          statusEpisode?.episode_title ||
          planEpisode?.episode_title ||
          `Episode ${episodeNumber}`,
        status:
          statusEpisode?.status ||
          (series.current_episode === episodeNumber ? series.status : "queued"),
        seedmaker_prompt: statusEpisode?.seedmaker_prompt,
        scene_script: statusEpisode?.scene_script,
        educational_reveal: statusEpisode?.educational_reveal,
        video_url: statusEpisode?.video_url,
        error: statusEpisode?.error,
        script_summary: statusEpisode?.script_summary || planEpisode?.script_summary,
        final_quality_score: statusEpisode?.final_quality_score,
        previous_episode_script_used: statusEpisode?.previous_episode_script_used,
        previous_video_reference_used: statusEpisode?.previous_video_reference_used,
        reference_video_url: statusEpisode?.reference_video_url,
      };
    });
  }, [series]);

  const completedEpisodeCount = episodes.filter((episode) =>
    ["completed", "succeeded", "success"].includes(episode.status),
  ).length;
  const seriesProgressPercent = series
    ? getSeriesProgressPercent(series, completedEpisodeCount)
    : 0;

  const pollSeriesStatus = async (seriesId: string) => {
    try {
      setSeriesLastCheckedAt(new Date().toISOString());
      const response = await fetch(`${API_BASE_URL}/api/series/${seriesId}/status`, {
        method: "GET",
        headers: {
          "Content-Type": "application/json",
        },
        cache: "no-store",
      });

      const data = (await response.json()) as
        | SeriesStatusResponse
        | ApiErrorResponse;

      if (!response.ok) {
        throw new Error(
          readApiError(data as ApiErrorResponse, "Failed to fetch the series status."),
        );
      }

      const statusData = data as SeriesStatusResponse;
      setSeries(statusData);

      if (isSeriesTerminal(statusData.status)) {
        clearSeriesPoll();
        setIsGeneratingSeries(false);

        if (statusData.status !== "completed") {
          setSeriesError(
            statusData.error?.trim() || "Series generation stopped before all episodes completed.",
          );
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
      setSeriesError("Enter a topic before generating a series.");
      return;
    }

    clearSeriesPoll();
    setIsGeneratingSeries(true);
    setSeries(null);
    setSeriesError(null);

    try {
      const response = await fetch(`${API_BASE_URL}/api/series/generate`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          topic: trimmedTopic,
          episode_count: episodeCount,
        }),
      });

      const data = (await response.json()) as
        | SeriesGenerateResponse
        | ApiErrorResponse;

      if (!response.ok) {
        throw new Error(
          readApiError(data as ApiErrorResponse, "Failed to start series generation."),
        );
      }

      const generationData = data as SeriesGenerateResponse;

      if (!generationData.series_id) {
        throw new Error("The backend did not return a series ID.");
      }

      setSeries({
        series_id: generationData.series_id,
        topic: trimmedTopic,
        episode_count: generationData.episode_count,
        status: generationData.status,
        status_detail: generationData.status_detail,
        series_plan: generationData.series_plan,
        episodes: generationData.episodes || [],
        created_at: generationData.created_at,
        updated_at: generationData.updated_at,
      });

      void pollSeriesStatus(generationData.series_id);
    } catch (err) {
      clearSeriesPoll();
      setIsGeneratingSeries(false);
      setSeriesError(getErrorMessage(err));
    }
  };

  useEffect(() => {
    return () => {
      clearSeriesPoll();
    };
  }, []);

  return (
    <main className="studio-shell min-h-screen px-4 py-6 text-[var(--color-app-text)] sm:px-6 lg:px-8">
      <div className="mx-auto flex w-full max-w-7xl flex-col gap-6">
        <header className="studio-hero overflow-hidden rounded-lg p-5 sm:p-6 lg:p-8">
          <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px] lg:items-end">
            <div className="max-w-3xl space-y-4">
              <p className="text-sm font-semibold text-[var(--color-accent)]">
                Micro-Drama Studio
              </p>
              <div className="space-y-3">
                <h1 className="text-3xl font-semibold text-white sm:text-5xl">
                  Build connected 15-second episode series.
                </h1>
                <p className="max-w-2xl text-base leading-7 text-[var(--color-app-muted)]">
                  Choose the episode count once, then let the system plan, script,
                  prompt, and render each chapter with continuity.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2 rounded-lg border border-white/10 bg-black/20 p-3">
              <div className="rounded-md border border-white/10 bg-white/7 px-3 py-3">
                <p className="text-2xl font-semibold text-white">{episodeCount}</p>
                <p className="mt-1 text-xs text-[var(--color-app-muted)]">Episodes</p>
              </div>
              <div className="rounded-md border border-white/10 bg-white/7 px-3 py-3">
                <p className="text-2xl font-semibold text-white">15s</p>
                <p className="mt-1 text-xs text-[var(--color-app-muted)]">Each</p>
              </div>
              <div className="rounded-md border border-white/10 bg-white/7 px-3 py-3">
                <p className="text-2xl font-semibold text-white">
                  {episodeCount * 15}s
                </p>
                <p className="mt-1 text-xs text-[var(--color-app-muted)]">Total</p>
              </div>
            </div>
          </div>
        </header>

        <section className="grid gap-6 lg:grid-cols-[minmax(320px,0.82fr)_minmax(0,1.18fr)]">
          <div className="studio-panel h-fit p-5 sm:p-6">
            <div className="flex items-start justify-between gap-4">
              <div className="space-y-2">
                <h2 className="text-xl font-semibold text-white">Series generator</h2>
                <p className="text-sm leading-6 text-[var(--color-app-muted)]">
                  One prompt, multiple connected vertical episodes.
                </p>
              </div>
              <span className="rounded-md border border-[var(--color-primary)]/30 bg-[var(--color-primary)]/12 px-3 py-1 text-xs font-semibold text-pink-100">
                Active tool
              </span>
            </div>

            <div className="mt-6 space-y-5">
              <label className="block space-y-2">
                <span className="text-sm font-medium text-slate-100">Topic</span>
                <input
                  type="text"
                  value={seriesTopic}
                  onChange={(event) => setSeriesTopic(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" && !isGeneratingSeries) {
                      void handleGenerateSeries();
                    }
                  }}
                  placeholder="Photosynthesis explained as a tense forest rescue"
                  disabled={isGeneratingSeries}
                  className="studio-input"
                />
              </label>

              <div className="space-y-3">
                <span className="text-sm font-medium text-slate-100">
                  Episode count
                </span>
                <div className="grid grid-cols-5 gap-2">
                  {EPISODE_OPTIONS.map((count) => (
                    <button
                      key={count}
                      type="button"
                      onClick={() => setEpisodeCount(count)}
                      disabled={isGeneratingSeries}
                      className={`h-12 rounded-md border text-sm font-semibold transition duration-200 focus:outline-none focus:ring-2 focus:ring-[var(--color-ring)] disabled:cursor-not-allowed disabled:opacity-50 ${
                        episodeCount === count
                          ? "border-[var(--color-primary)] bg-[var(--color-primary)] text-white shadow-[0_0_24px_rgba(236,72,153,0.28)]"
                          : "border-white/12 bg-white/7 text-slate-200 hover:border-[var(--color-accent)]/60 hover:bg-white/10"
                      }`}
                      aria-pressed={episodeCount === count}
                    >
                      {count}
                    </button>
                  ))}
                </div>
                <p className="text-sm text-[var(--color-app-muted)]">
                  {episodeCount} episode{episodeCount === 1 ? "" : "s"} at 15 seconds
                  each.
                </p>
              </div>

              <button
                type="button"
                onClick={() => void handleGenerateSeries()}
                disabled={isGeneratingSeries}
                className="studio-button-primary"
              >
                {isGeneratingSeries ? (
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/35 border-t-white" />
                ) : null}
                {isGeneratingSeries ? "Generating Series" : "Generate Series"}
              </button>

              {seriesError ? (
                <div className="rounded-md border border-rose-300/40 bg-rose-300/12 px-3 py-3 text-sm leading-6 text-rose-100">
                  {seriesError}
                </div>
              ) : null}
            </div>
          </div>

          <div className="studio-panel p-5 sm:p-6">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
              <div className="space-y-2">
                <h2 className="text-xl font-semibold text-white">Series status</h2>
                <p className="text-sm leading-6 text-[var(--color-app-muted)]">
                  Planning, prompt generation, and rendering update here.
                </p>
              </div>
              {series ? (
                <span className="w-fit rounded-md border border-white/12 bg-white/7 px-3 py-1 text-xs font-semibold text-slate-200">
                  {formatStatus(series.status)}
                </span>
              ) : null}
            </div>

            {!series && isGeneratingSeries ? (
              <div className="mt-5 rounded-md border border-cyan-300/35 bg-cyan-300/12 p-4 text-sm text-cyan-100">
                <div className="flex items-center gap-3">
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-cyan-100/25 border-t-cyan-100" />
                  <div>
                    <p className="font-semibold">Starting the series job</p>
                    <p className="mt-1 text-cyan-100/80">
                      Waiting for the backend to return a series ID.
                    </p>
                  </div>
                </div>
              </div>
            ) : null}

            {series ? (
              <div className="mt-5 space-y-5">
                <div className="rounded-lg border border-white/10 bg-black/24 p-4">
                  <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
                    <div className="max-w-2xl">
                      <p className="text-base font-semibold text-white">
                        {series.series_plan?.series_title || series.topic}
                      </p>
                      <p className="mt-2 text-sm leading-6 text-[var(--color-app-muted)]">
                        {series.series_plan?.logline ||
                          "The series plan will appear as soon as planning completes."}
                      </p>
                    </div>
                    <div className="rounded-md border border-amber-300/35 bg-amber-300/12 px-3 py-2 text-sm font-semibold text-amber-100">
                      {completedEpisodeCount}/{series.episode_count} ready
                    </div>
                  </div>

                  <div className="mt-4 rounded-md border border-white/10 bg-white/7 px-3 py-3">
                    <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                      <div className="flex items-start gap-3">
                        {!isSeriesTerminal(series.status) ? (
                          <span className="mt-0.5 h-4 w-4 animate-spin rounded-full border-2 border-cyan-100/25 border-t-cyan-100" />
                        ) : null}
                        <div>
                          <p className="text-sm font-semibold text-white">
                            {getActiveStep(series)}
                          </p>
                          <p className="mt-1 text-xs text-[var(--color-app-muted)]">
                            Last checked {formatTime(seriesLastCheckedAt)} | Backend
                            updated {formatTime(series.updated_at)}
                          </p>
                        </div>
                      </div>
                      <span className="w-fit rounded-md border border-cyan-300/35 bg-cyan-300/12 px-3 py-1 text-xs font-semibold text-cyan-100">
                        {seriesProgressPercent}%
                      </span>
                    </div>
                  </div>

                  <div
                    className="mt-4 h-2 overflow-hidden rounded-full bg-white/10"
                    aria-label={`Series progress ${seriesProgressPercent}%`}
                  >
                    <div
                      className="h-full rounded-full bg-[linear-gradient(90deg,var(--color-primary),var(--color-accent),var(--color-warm))] transition-all duration-300"
                      style={{
                        width: `${seriesProgressPercent}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="space-y-3">
                  {episodes.map((episode) => (
                    <article key={episode.episode_number} className="episode-card">
                      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
                        <div>
                          <p className="text-xs font-semibold text-[var(--color-accent)]">
                            Episode {episode.episode_number} | 15 seconds
                          </p>
                          <h3 className="mt-1 text-base font-semibold text-white">
                            {episode.episode_title}
                          </h3>
                        </div>
                        <span
                          className={`w-fit rounded-md border px-3 py-1 text-xs font-semibold ${getEpisodeTone(
                            episode.status,
                          )}`}
                        >
                          {isEpisodeActive(series, episode.episode_number)
                            ? `${formatStatus(episode.status)} now`
                            : formatStatus(episode.status)}
                        </span>
                      </div>

                      {isEpisodeActive(series, episode.episode_number) ? (
                        <div className="mt-3 flex items-center gap-2 rounded-md border border-cyan-300/35 bg-cyan-300/12 px-3 py-2 text-sm text-cyan-100">
                          <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-cyan-100/25 border-t-cyan-100" />
                          {episode.status === "generating_prompt" ||
                          episode.status === "generating_episode"
                            ? "Writing the scene script and SeedMaker prompt for this episode."
                            : "Rendering this episode and waiting for SeedMaker status."}
                        </div>
                      ) : null}

                      {episode.script_summary ? (
                        <p className="mt-3 text-sm leading-6 text-[var(--color-app-muted)]">
                          {episode.script_summary}
                        </p>
                      ) : null}

                      {episode.educational_reveal ? (
                        <p className="mt-2 text-sm font-medium text-slate-200">
                          Reveal: {episode.educational_reveal}
                        </p>
                      ) : null}

                      {episode.scene_script ? (
                        <details className="mt-3 rounded-md border border-white/10 bg-black/22 px-3 py-2 text-xs text-slate-300">
                          <summary className="cursor-pointer font-semibold text-slate-100">
                            Scene script
                          </summary>
                          <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-words font-mono text-[11px] leading-5 text-slate-300">
                            {JSON.stringify(episode.scene_script, null, 2)}
                          </pre>
                        </details>
                      ) : null}

                      <div className="mt-3 grid gap-2 text-xs text-[var(--color-app-muted)] sm:grid-cols-3">
                        <div className="rounded-md border border-white/10 bg-white/7 px-3 py-2">
                          Script handoff:{" "}
                          <span className="font-semibold text-white">
                            {episode.episode_number === 1
                              ? "Starts arc"
                              : episode.previous_episode_script_used
                                ? "Used"
                                : "Waiting"}
                          </span>
                        </div>
                        <div className="rounded-md border border-white/10 bg-white/7 px-3 py-2">
                          Video reference:{" "}
                          <span className="font-semibold text-white">
                            {episode.episode_number === 1
                              ? "None"
                              : episode.previous_video_reference_used
                                ? "Used"
                                : "Waiting"}
                          </span>
                        </div>
                        <div className="rounded-md border border-white/10 bg-white/7 px-3 py-2">
                          Prompt score:{" "}
                          <span className="font-semibold text-white">
                            {episode.final_quality_score
                              ? `${episode.final_quality_score}/10`
                              : "Pending"}
                          </span>
                        </div>
                      </div>

                      <div className="mt-3 rounded-md border border-white/10 bg-black/22 p-3">
                        <p className="text-xs font-semibold text-slate-300">
                          Generated prompt preview
                        </p>
                        <p className="mt-2 whitespace-pre-wrap break-words text-sm leading-6 text-slate-200">
                          {promptPreview(episode.seedmaker_prompt)}
                        </p>
                      </div>

                      {episode.error ? (
                        <div className="mt-3 rounded-md border border-rose-300/40 bg-rose-300/12 px-3 py-2 text-sm text-rose-100">
                          {episode.error}
                        </div>
                      ) : null}

                      {episode.video_url ? (
                        <div className="mt-3 overflow-hidden rounded-md border border-white/12 bg-black">
                          <div className="mx-auto aspect-[9/16] max-h-[520px] w-full max-w-[292px]">
                            <video
                              src={episode.video_url}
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
                    </article>
                  ))}
                </div>
              </div>
            ) : (
              <div className="mt-5 rounded-lg border border-dashed border-white/16 bg-white/5 p-8 text-center text-sm leading-6 text-[var(--color-app-muted)]">
                Start a series to see progress for each 15-second episode here.
              </div>
            )}
          </div>
        </section>
      </div>
    </main>
  );
}
