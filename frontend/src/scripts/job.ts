export type Params = {
  negative: string; width: number; height: number; steps: number;
  cfg: number; seed: number | null; batch: number; model: string;
  upscale?: { source: string; index: number; target: "1080p" | "4k" };
};

export type Job = {
  id: string; status: string; prompt: string; params: Params;
  images: string[]; error?: string | null; gen_ms?: number | null;
  created_at?: number; position?: number; step?: number; total?: number;
};

export const isActive = (job: Job) => job.status === "queued" || job.status === "running";

export const thumb = (url: string) => url.replace(/\.webp$/, "_thumb.webp");

/** Image n of a batch is seeded with seed + n; its file name keeps n even when others were filtered out. */
export const seedOf = (job: Job, index: number) =>
  ((job.params.seed ?? 0) + Number(job.images[index].match(/(\d+)\.webp$/)![1])) % 2 ** 32;

/** Merge one SSE payload (snapshot, progress event, or a job row) into the job. */
export function applyEvent(job: Job, data: Record<string, any>): Job {
  for (const key of ["status", "step", "total", "position", "images", "gen_ms", "error", "params"] as const) {
    if (data[key] != null) (job as any)[key] = data[key];
  }
  if (data.seed != null) job.params.seed = data.seed;
  return job;
}

export const targetName = (job: Job) => (job.params.upscale?.target === "4k" ? "4K" : "1080p");

/** The one line under a card: its state, or the film-edge marking once it is done. */
export function label(job: Job): string {
  switch (job.status) {
    case "queued": return job.position ? `Queued · #${job.position}` : "Queued";
    case "running": {
      if (!job.total) return "Starting";
      return job.params.upscale ? `Upscaling · tile ${job.step ?? 0} of ${job.total}` : `Step ${job.step ?? 0} of ${job.total}`;
    }
    case "done": {
      if (job.params.upscale) {
        const parts = [targetName(job), `${job.params.width} × ${job.params.height}`];
        if (job.gen_ms != null) parts.push(`${(job.gen_ms / 1000).toFixed(1)} s`);
        return parts.join(" · ");
      }
      const parts = [`seed ${job.params.seed}`, `${job.params.steps} steps`];
      if (job.gen_ms != null) parts.push(`${(job.gen_ms / 1000).toFixed(1)} s`);
      const n = job.images.length;
      if (n < job.params.batch) parts.unshift(`${n} of ${job.params.batch} images`);
      else if (n > 1) parts.unshift(`${n} images`);
      return parts.join(" · ");
    }
    case "blocked": return "Blocked by content filter";
    case "cancelled": return "Cancelled";
    default: return job.error || "Generation failed";
  }
}
