import { applyEvent, isActive, label, seedOf, thumb, type Job } from "./job.ts";

type Model = { id: string; sizes: [number, number][]; min_steps: number; max_steps: number; default_steps: number };

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const form = $<HTMLFormElement>("form");
const prompt = $<HTMLTextAreaElement>("prompt");
const steps = $<HTMLInputElement>("steps");
const batch = $<HTMLInputElement>("batch");
const seed = $<HTMLInputElement>("seed");
const lock = $<HTMLInputElement>("lock");
const negative = $<HTMLInputElement>("negative");
const error = $("error");
const grid = $<HTMLUListElement>("grid");
const viewer = $<HTMLDialogElement>("viewer");
const template = $<HTMLTemplateElement>("card");

const jobs = new Map<string, Job>();
const cards = new Map<string, HTMLLIElement>();
const streams = new Map<string, EventSource>();
let model: Model;
let next: number | null | undefined;
let open: Job | undefined;
let shown = 0;

async function api(path: string, init?: RequestInit) {
  const response = await fetch(`/api${path}`, {
    ...init, headers: init?.body ? { "content-type": "application/json" } : undefined,
  });
  if (response.status === 204) return null;
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const wait = response.headers.get("retry-after");
    const message = body.message || (response.status === 429 ? "Too many requests" : "Something went wrong");
    throw new Error(wait && response.status === 429 ? `${message}. Try again in ${wait} s.` : message);
  }
  return body;
}

// ---- cards ----

function render(job: Job) {
  let card = cards.get(job.id);
  if (!card) {
    card = (template.content.firstElementChild as HTMLLIElement).cloneNode(true) as HTMLLIElement;
    card.querySelector(".open")!.addEventListener("click", () => show(jobs.get(job.id)!));
    card.querySelector(".act")!.addEventListener("click", () => act(jobs.get(job.id)!));
    card.querySelector(".open")!.ariaLabel = job.prompt;
    cards.set(job.id, card);
  }
  const wasActive = card.dataset.status === "queued" || card.dataset.status === "running";
  card.dataset.status = job.status;
  card.querySelector(".state")!.textContent = label(job);
  (card.querySelector(".open") as HTMLButtonElement).disabled = job.status !== "done";
  const action = card.querySelector(".act") as HTMLButtonElement;
  action.hidden = job.status === "done";
  action.textContent = isActive(job) ? "Cancel" : "Remove";
  const bar = card.querySelector("progress")!;
  bar.hidden = job.status !== "running";
  if (job.total) bar.value = (job.step ?? 0) / job.total;

  const img = card.querySelector("img")!;
  const src = job.images[0] && thumb(job.images[0]);
  if (src && img.getAttribute("src") !== src && !wasActive) {
    img.src = src; // from history: let loading="lazy" decide
    img.hidden = false;
  } else if (src && img.getAttribute("src") !== src) {
    // finished while watched: decode first so the swap is instant
    const next = new Image();
    next.src = src;
    next.decode().catch(() => {}).then(() => { img.src = src; img.hidden = false; });
  }
  $("empty").hidden = jobs.size > 0;
}

function add(job: Job, first: boolean) {
  jobs.set(job.id, job);
  render(job);
  first ? grid.prepend(cards.get(job.id)!) : grid.append(cards.get(job.id)!);
  if (isActive(job)) follow(job.id);
}

function remove(id: string) {
  cards.get(id)?.remove();
  cards.delete(id);
  jobs.delete(id);
  $("empty").hidden = jobs.size > 0;
}

// ---- live progress ----

function follow(id: string) {
  if (streams.has(id)) return;
  const source = new EventSource(`/api/jobs/${id}/events`);
  streams.set(id, source);
  const update = (event: MessageEvent) => {
    const job = jobs.get(id);
    if (!job) return source.close();
    render(applyEvent(job, JSON.parse(event.data)));
    if (!isActive(job)) {
      source.close();
      streams.delete(id);
    }
  };
  for (const type of ["snapshot", "started", "step", "done", "failed", "blocked", "cancelled"]) {
    source.addEventListener(type, update);
  }
}

async function act(job: Job) {
  try {
    if (isActive(job)) await api(`/jobs/${job.id}/cancel`, { method: "POST" });
    else { await api(`/jobs/${job.id}`, { method: "DELETE" }); remove(job.id); }
  } catch { /* finished or already gone */ }
}

// ---- history ----

async function more() {
  if (next === null) return;
  const page = await api(`/jobs?limit=24${next ? `&before=${next}` : ""}`);
  next = page.next;
  for (const job of page.items) if (!jobs.has(job.id)) add(job, false);
  $("empty").hidden = jobs.size > 0;
}

new IntersectionObserver((entries) => {
  if (entries[0].isIntersecting) more().catch(() => {});
}, { rootMargin: "600px" }).observe($("more"));

// ---- form ----

function sizeValue() {
  return (form.querySelector("input[name=size]:checked") as HTMLInputElement).value.split("x").map(Number);
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  error.textContent = "";
  if (!prompt.value.trim()) {
    prompt.focus();
    error.textContent = "Write a prompt first";
    return;
  }
  const [width, height] = sizeValue();
  const params = {
    negative: negative.value.trim(), width, height, steps: steps.valueAsNumber,
    batch: batch.valueAsNumber, model: model.id,
    seed: lock.checked && seed.value ? seed.valueAsNumber : null,
  };
  try {
    const body = JSON.stringify({ prompt: prompt.value, ...params, seed: params.seed ?? undefined });
    const { id, position } = await api("/jobs", { method: "POST", body });
    add({ id, status: "queued", position, prompt: prompt.value.trim(), images: [], params: { ...params, cfg: 0 } }, true);
  } catch (e) {
    error.textContent = (e as Error).message;
  }
});

form.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) form.requestSubmit();
});

const showValue = (input: HTMLInputElement, out: string) => {
  const sync = () => { $(out).textContent = input.value; };
  input.addEventListener("input", sync);
  sync();
};
showValue(steps, "steps-out");
showValue(batch, "batch-out");

function setupModel(m: Model) {
  model = m;
  steps.min = String(m.min_steps);
  steps.max = String(m.max_steps);
  steps.value = String(m.default_steps);
  steps.dispatchEvent(new Event("input"));
  $("sizes").replaceChildren(...m.sizes.map(([w, h], i) => {
    const chip = document.createElement("label");
    chip.className = "chip";
    chip.innerHTML = `<input type="radio" name="size" value="${w}x${h}"${i ? "" : " checked"}> ${w} × ${h}`;
    return chip;
  }));
}

// ---- viewer ----

function show(job: Job, index = 0) {
  open = job;
  shown = index;
  const url = job.images[index];
  const img = $<HTMLImageElement>("viewer-img");
  img.src = url;
  img.alt = job.prompt;
  img.width = job.params.width;
  img.height = job.params.height;
  $("viewer-prompt").textContent = job.prompt;
  const rows: [string, string][] = [
    ["Size", `${job.params.width} × ${job.params.height}`],
    ["Steps", String(job.params.steps)],
    ["Seed", String(seedOf(job, index))],
  ];
  if (job.params.negative) rows.push(["Leave out", job.params.negative]);
  if (job.images.length > 1) rows.push(["Image", `${index + 1} of ${job.images.length}`]);
  $("viewer-meta").replaceChildren(...rows.flatMap(([k, v]) => {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    return [dt, dd];
  }));
  const upscaled = Boolean(job.params.upscale);
  $("upscale").hidden = upscaled;
  $("reuse").hidden = upscaled;
  const download = $<HTMLAnchorElement>("download");
  download.href = url;
  download.download = `imggen-${job.id.slice(0, 8)}-${index}.webp`;
  if (!viewer.open) viewer.showModal();
}

$("close").addEventListener("click", () => viewer.close());

for (const button of $("upscale").querySelectorAll<HTMLButtonElement>("button")) {
  button.addEventListener("click", async () => {
    if (!open) return;
    const index = Number(open.images[shown].match(/(\d+)\.webp$/)![1]);
    try {
      const body = JSON.stringify({ index, target: button.dataset.target });
      const { id, position } = await api(`/jobs/${open.id}/upscale`, { method: "POST", body });
      add({ ...(await api(`/jobs/${id}`)), position }, true);
      flash("Upscale queued");
    } catch (e) {
      flash((e as Error).message);
    }
  });
}

// Light dismiss where closedby="any" is not supported yet.
if (!("closedBy" in HTMLDialogElement.prototype)) {
  let downOutside = false;
  const outside = (e: PointerEvent) => {
    const r = viewer.getBoundingClientRect();
    return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
  };
  viewer.addEventListener("pointerdown", (e) => { downOutside = outside(e); });
  viewer.addEventListener("pointerup", (e) => { if (downOutside && outside(e)) viewer.close(); });
}

// Step through a batch with the arrow keys.
viewer.addEventListener("keydown", (e) => {
  if (!open || open.images.length < 2) return;
  const step = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
  if (step) show(open, (shown + step + open.images.length) % open.images.length);
});
$("viewer-img").addEventListener("click", () => {
  if (open && open.images.length > 1) show(open, (shown + 1) % open.images.length);
});

$("reuse").addEventListener("click", () => {
  if (!open) return;
  const p = open.params;
  prompt.value = open.prompt;
  negative.value = p.negative;
  const size = form.querySelector(`input[name=size][value="${p.width}x${p.height}"]`) as HTMLInputElement | null;
  if (size) size.checked = true;
  steps.value = String(p.steps);
  batch.value = String(p.batch);
  steps.dispatchEvent(new Event("input"));
  batch.dispatchEvent(new Event("input"));
  seed.value = String(seedOf(open, shown));
  lock.checked = true;
  viewer.close();
  prompt.focus();
});

let flashTimer: number | undefined;
function flash(text: string) {
  const status = $("copied");
  status.textContent = text;
  status.classList.add("visible");
  clearTimeout(flashTimer);
  flashTimer = window.setTimeout(() => status.classList.remove("visible"), 2000);
}

$("copy-seed").addEventListener("click", async () => {
  if (!open) return;
  try {
    await navigator.clipboard.writeText(String(seedOf(open, shown)));
    flash("Seed copied");
  } catch {
    flash("Could not copy");
  }
});

$("delete").addEventListener("click", async () => {
  if (!open) return;
  const id = open.id;
  try {
    await api(`/jobs/${id}`, { method: "DELETE" });
    viewer.close();
    remove(id);
  } catch (e) {
    flash((e as Error).message);
  }
});

// ---- worker status ----

async function health() {
  const worker = $("worker");
  const ok = await fetch("/healthz").then((r) => r.ok, () => false);
  worker.dataset.state = ok ? "ready" : "down";
  worker.querySelector("span")!.textContent = ok ? "Worker ready" : "Worker offline";
}

health();
setInterval(health, 10000);
api("/models").then(({ models }) => setupModel(models[0])).catch((e) => { error.textContent = e.message; });
