"use client";

import { useEffect, useRef, useState } from "react";

const API_BASE_URL = "http://127.0.0.1:8000";
const POLL_INTERVAL_MS = 5000;
const LOADING_STEP_INTERVAL_MS = 1800;
const loadingSteps = [
  "Writing Script...",
  "Directing AI Actors...",
  "Rendering 9:16 Frames...",
  "Adding Cinematic Audio...",
];

type GenerateResponse = {
  task_id: string;
  status: string;
  prompt?: string | null;
};

type StatusResponse = {
  task_id: string;
  status: string;
  video_url?: string | null;
  error_message?: string | null;
  prompt?: string | null;
};

type ApiErrorResponse = {
  detail?: string;
};

function getErrorMessage(error: unknown) {
  if (error instanceof Error && error.message) {
    return error.message;
  }

  return "Something went wrong while generating the video.";
}

export default function Home() {
  const [topic, setTopic] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [loadingStep, setLoadingStep] = useState("");
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [generatedPrompt, setGeneratedPrompt] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const pollTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const loadingStepIntervalRef = useRef<ReturnType<typeof setInterval> | null>(
    null,
  );
  const loadingStepIndexRef = useRef(0);

  const stopTimers = () => {
    if (pollTimeoutRef.current) {
      clearTimeout(pollTimeoutRef.current);
      pollTimeoutRef.current = null;
    }

    if (loadingStepIntervalRef.current) {
      clearInterval(loadingStepIntervalRef.current);
      loadingStepIntervalRef.current = null;
    }
  };

  const startLoadingSteps = () => {
    stopTimers();
    loadingStepIndexRef.current = 0;
    setLoadingStep(loadingSteps[0]);

    loadingStepIntervalRef.current = setInterval(() => {
      loadingStepIndexRef.current =
        (loadingStepIndexRef.current + 1) % loadingSteps.length;
      setLoadingStep(loadingSteps[loadingStepIndexRef.current]);
    }, LOADING_STEP_INTERVAL_MS);
  };

  const pollStatus = async (taskId: string) => {
    try {
      const response = await fetch(
        `${API_BASE_URL}/api/videos/${taskId}/status`,
        {
          method: "GET",
          headers: {
            "Content-Type": "application/json",
          },
          cache: "no-store",
        },
      );

      const data = (await response.json()) as StatusResponse | ApiErrorResponse;

      if (!response.ok) {
        throw new Error(
          "detail" in data && data.detail
            ? data.detail
            : "Failed to fetch the video status.",
        );
      }

      const statusData = data as StatusResponse;
      const promptText = statusData.prompt?.trim();

      if (promptText) {
        setGeneratedPrompt(promptText);
      }

      if (statusData.status === "succeeded") {
        stopTimers();

        if (!statusData.video_url) {
          throw new Error("The video finished without returning a video URL.");
        }

        setVideoUrl(statusData.video_url);
        setIsGenerating(false);
        setLoadingStep("");
        return;
      }

      if (statusData.status === "failed") {
        throw new Error(
          statusData.error_message?.trim() ||
            "Video generation failed. Please try a new topic.",
        );
      }

      pollTimeoutRef.current = setTimeout(() => {
        void pollStatus(taskId);
      }, POLL_INTERVAL_MS);
    } catch (err) {
      stopTimers();
      setIsGenerating(false);
      setLoadingStep("");
      setError(getErrorMessage(err));
    }
  };

  const handleGenerate = async () => {
    const trimmedTopic = topic.trim();

    if (!trimmedTopic) {
      setError("Enter a topic before generating a video.");
      return;
    }

    setIsGenerating(true);
    setVideoUrl(null);
    setGeneratedPrompt(null);
    setError(null);
    startLoadingSteps();

    try {
      const response = await fetch(`${API_BASE_URL}/api/videos/generate`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ topic: trimmedTopic }),
      });

      const data = (await response.json()) as GenerateResponse | ApiErrorResponse;

      if (!response.ok) {
        throw new Error(
          "detail" in data && data.detail
            ? data.detail
            : "Failed to start video generation.",
        );
      }

      const generationData = data as GenerateResponse;

      if (!generationData.task_id) {
        throw new Error("The backend did not return a task ID.");
      }

      const promptText = generationData.prompt?.trim();
      if (promptText) {
        setGeneratedPrompt(promptText);
      }

      void pollStatus(generationData.task_id);
    } catch (err) {
      stopTimers();
      setIsGenerating(false);
      setLoadingStep("");
      setError(getErrorMessage(err));
    }
  };

  useEffect(() => {
    return () => {
      stopTimers();
    };
  }, []);

  return (
    <main className="relative min-h-screen overflow-hidden bg-zinc-950 px-4 py-8 text-white sm:px-6">
      <div className="absolute inset-0 overflow-hidden">
        <div className="absolute left-[-8rem] top-[-4rem] h-72 w-72 rounded-full bg-purple-900/30 blur-[110px]" />
        <div className="absolute right-[-6rem] top-1/4 h-80 w-80 rounded-full bg-cyan-900/20 blur-[120px]" />
        <div className="absolute bottom-[-8rem] left-1/2 h-80 w-80 -translate-x-1/2 rounded-full bg-fuchsia-950/25 blur-[130px]" />
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_top,_rgba(34,211,238,0.08),_transparent_24%),linear-gradient(180deg,rgba(9,9,11,0.2),rgba(9,9,11,0.92)_65%)]" />
      </div>

      <section className="relative z-10 mx-auto flex min-h-screen w-full max-w-md items-center">
        <div className="w-full rounded-[2rem] border border-white/10 bg-white/5 p-5 shadow-[0_20px_80px_rgba(0,0,0,0.55)] backdrop-blur-2xl sm:p-6">
          <div className="space-y-3">
            <div className="flex items-center justify-between text-[11px] uppercase tracking-[0.32em] text-white/40">
              <span>Creative Engine</span>
              <span className="rounded-full border border-cyan-400/20 bg-cyan-400/10 px-3 py-1 text-cyan-200">
                Live
              </span>
            </div>

            <div className="space-y-2">
              <h1 className="bg-gradient-to-r from-cyan-400 via-sky-300 to-purple-500 bg-clip-text text-3xl font-semibold tracking-[-0.04em] text-transparent sm:text-4xl">
                Micro-Drama Studio
              </h1>
              <p className="max-w-sm text-sm leading-6 text-zinc-400">
                Generate cinematic vertical stories with a dark, next-gen AI
                workflow.
              </p>
            </div>
          </div>

          <div className="mt-6 space-y-4">
            <label className="block space-y-2">
              <span className="text-xs font-medium uppercase tracking-[0.28em] text-white/35">
                Prompt
              </span>
              <input
                type="text"
                value={topic}
                onChange={(event) => setTopic(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !isGenerating) {
                    void handleGenerate();
                  }
                }}
                placeholder="Neon detective chasing memories through a flooded city"
                disabled={isGenerating}
                className="h-14 w-full rounded-2xl border border-white/10 bg-black/40 px-4 text-base text-white placeholder:text-zinc-500 outline-none transition focus:border-cyan-500/50 focus:ring-1 focus:ring-cyan-500/50 disabled:cursor-not-allowed disabled:text-zinc-500"
              />
            </label>

            <button
              type="button"
              onClick={() => void handleGenerate()}
              disabled={isGenerating}
              className="flex h-14 w-full items-center justify-center rounded-2xl bg-gradient-to-r from-cyan-600 to-purple-600 px-5 text-sm font-semibold tracking-[0.18em] text-white uppercase shadow-[0_0_30px_rgba(34,211,238,0.28)] transition-transform duration-200 hover:scale-[1.02] focus:outline-none focus:ring-2 focus:ring-cyan-400/60 disabled:cursor-not-allowed disabled:scale-100 disabled:from-zinc-700 disabled:to-zinc-700 disabled:shadow-none"
            >
              {isGenerating ? "Generating" : "Generate Video"}
            </button>
          </div>

          <div className="mt-5 grid grid-cols-3 gap-3 text-center text-[11px] uppercase tracking-[0.22em] text-white/35">
            <div className="rounded-2xl border border-white/8 bg-black/20 px-3 py-3">
              <p className="text-white/80">9:16</p>
              <p className="mt-1 text-[10px] text-white/30">Vertical</p>
            </div>
            <div className="rounded-2xl border border-white/8 bg-black/20 px-3 py-3">
              <p className="text-white/80">15s</p>
              <p className="mt-1 text-[10px] text-white/30">Duration</p>
            </div>
            <div className="rounded-2xl border border-white/8 bg-black/20 px-3 py-3">
              <p className="text-white/80">AI</p>
              <p className="mt-1 text-[10px] text-white/30">Directed</p>
            </div>
          </div>

          {isGenerating ? (
            <div className="mt-5 rounded-2xl border border-emerald-400/15 bg-black/40 px-4 py-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.04)]">
              <div className="mb-3 flex items-center gap-2 text-[10px] font-medium uppercase tracking-[0.3em] text-emerald-300/70">
                <span className="h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_12px_rgba(74,222,128,0.9)]" />
                System Stream
              </div>
              <div className="font-mono text-sm text-cyan-300">
                <span className="text-emerald-300">&gt; [SYS]</span>{" "}
                {loadingStep}
                <span className="ml-1 inline-block h-4 w-2 translate-y-0.5 animate-pulse bg-cyan-300" />
              </div>
              <p className="mt-3 text-xs leading-5 text-zinc-500">
                Prompt interpretation, shot planning, rendering, and soundtrack
                synthesis are in progress.
              </p>
            </div>
          ) : null}

          {error ? (
            <div className="mt-5 rounded-2xl border border-rose-400/20 bg-rose-950/20 px-4 py-3 text-sm text-rose-200 shadow-[0_0_24px_rgba(244,63,94,0.08)]">
              {error}
            </div>
          ) : null}

          {generatedPrompt ? (
            <div className="mt-6 space-y-3">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-[11px] uppercase tracking-[0.28em] text-white/35">
                    Generated Prompt
                  </p>
                  <h2 className="mt-1 text-lg font-semibold text-white">
                    Director Script
                  </h2>
                </div>
                <span className="rounded-full border border-white/10 bg-white/5 px-3 py-1 text-xs font-medium text-white/70">
                  Saved
                </span>
              </div>

              <div className="rounded-2xl border border-white/10 bg-black/35 p-4 shadow-[inset_0_1px_0_rgba(255,255,255,0.03)]">
                <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words text-sm leading-6 text-zinc-200">
                  {generatedPrompt}
                </pre>
              </div>
            </div>
          ) : null}

          {videoUrl ? (
            <div className="mt-6 space-y-3">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-[11px] uppercase tracking-[0.28em] text-white/35">
                    Output
                  </p>
                  <h2 className="mt-1 text-lg font-semibold text-white">
                    Generated Sequence
                  </h2>
                </div>
                <span className="rounded-full border border-cyan-400/20 bg-cyan-400/10 px-3 py-1 text-xs font-medium text-cyan-200">
                  Ready
                </span>
              </div>

              <div className="overflow-hidden rounded-xl border border-white/10 bg-black shadow-[0_0_40px_rgba(168,85,247,0.15)]">
                <div className="aspect-[9/16] w-full">
                  <video
                    src={videoUrl}
                    controls
                    playsInline
                    className="h-full w-full object-cover"
                  >
                    Your browser does not support the video tag.
                  </video>
                </div>
              </div>
            </div>
          ) : null}
        </div>
      </section>
    </main>
  );
}
