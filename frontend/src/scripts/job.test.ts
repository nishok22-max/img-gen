// Run: node --test src/scripts/job.test.ts
import assert from "node:assert/strict";
import { test } from "node:test";
import { applyEvent, isActive, label, seedOf, thumb, type Job } from "./job.ts";

const job = (): Job => ({
  id: "j", status: "queued", prompt: "fox", images: [], position: 2,
  params: { negative: "", width: 512, height: 512, steps: 4, cfg: 0, seed: null, batch: 1, model: "sd-turbo" },
});

test("a job moves through queued, running and done", () => {
  const j = job();
  assert.equal(label(j), "Queued · #2");
  applyEvent(j, { type: "started", status: "running", step: 0, total: 4 });
  assert.equal(label(j), "Step 0 of 4");
  assert.ok(isActive(j));
  applyEvent(j, { type: "step", status: "running", step: 3, total: 4 });
  assert.equal(label(j), "Step 3 of 4");
  applyEvent(j, { type: "done", status: "done", images: ["/images/j/0.webp"], seed: 42, gen_ms: 912 });
  assert.equal(label(j), "seed 42 · 4 steps · 0.9 s");
  assert.ok(!isActive(j));
  assert.equal(thumb(j.images[0]), "/images/j/0_thumb.webp");
});

test("end states and missing fields", () => {
  assert.equal(label(applyEvent(job(), { status: "failed", error: "Out of GPU memory" })), "Out of GPU memory");
  assert.equal(label(applyEvent(job(), { status: "failed" })), "Generation failed");
  assert.equal(label(applyEvent(job(), { status: "blocked" })), "Blocked by content filter");
  assert.equal(label(applyEvent(job(), { status: "done", images: ["a", "b"], seed: 7 })), "2 images · seed 7 · 4 steps");
  const j = applyEvent(job(), { status: "running", step: null });
  assert.equal(label(j), "Starting");
});

test("a filtered batch keeps each image's own seed", () => {
  const j = job();
  j.params.batch = 4;
  applyEvent(j, { status: "done", images: ["/images/j/0.webp", "/images/j/2.webp"], seed: 10 });
  assert.equal(label(j), "2 of 4 images · seed 10 · 4 steps");
  assert.equal(seedOf(j, 1), 12);
  j.params.seed = 2 ** 32 - 1;
  assert.equal(seedOf(j, 1), 1);
});

test("upscale jobs show tiles, then the target and size", () => {
  const j = job();
  Object.assign(j.params, { width: 3840, height: 2560, upscale: { source: "s", index: 0, target: "4k" } });
  applyEvent(j, { status: "running", step: 7, total: 70 });
  assert.equal(label(j), "Upscaling · tile 7 of 70");
  applyEvent(j, { status: "done", images: ["/images/j/0.webp"], seed: 3, gen_ms: 18240 });
  assert.equal(label(j), "4K · 3840 × 2560 · 18.2 s");
});
