import { useEffect, useState } from "react";
import { getTrialVideos, trialVideoUrl } from "../api/client";

/** Plays the videos recorded with a trial (any *.mp4 in the trial directory). */
export function VideoView({ trialPath }: { trialPath?: string }) {
  const [videos, setVideos] = useState<string[] | null>(null);
  const [active, setActive] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setVideos(null);
    getTrialVideos(trialPath).then((v) => {
      if (cancelled) return;
      setVideos(v);
      setActive(v[0] ?? null);
    });
    return () => {
      cancelled = true;
    };
  }, [trialPath]);

  if (videos === null) {
    return <div className="empty-state video-view__empty">Loading video…</div>;
  }
  if (!active) {
    return <div className="empty-state video-view__empty">No video was recorded with this run.</div>;
  }
  return (
    <div className="video-view">
      {videos.length > 1 && (
        <div className="video-view__tabs">
          {videos.map((v) => (
            <button
              key={v}
              type="button"
              className={`view-tabs__tab ${v === active ? "is-active" : ""}`}
              onClick={() => setActive(v)}
            >
              {v.replace(/\.mp4$/, "")}
            </button>
          ))}
        </div>
      )}
      <video
        key={`${trialPath}/${active}`}
        className="video-view__player"
        src={trialVideoUrl(active, trialPath)}
        controls
        autoPlay
        muted
        playsInline
      />
    </div>
  );
}
