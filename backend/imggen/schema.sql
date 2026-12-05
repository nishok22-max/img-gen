CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL DEFAULT 'local',
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled', 'blocked')),
    prompt TEXT NOT NULL,
    params TEXT NOT NULL,
    images TEXT,
    error TEXT,
    created_at INTEGER NOT NULL,
    started_at INTEGER,
    finished_at INTEGER,
    gen_ms INTEGER
);

CREATE INDEX IF NOT EXISTS jobs_user_created ON jobs(user_id, created_at DESC);
