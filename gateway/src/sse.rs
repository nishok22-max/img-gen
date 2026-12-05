use std::{convert::Infallible, time::Duration};

use axum::{
    extract::{Path, State},
    http::{HeaderMap, Method, StatusCode},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event, KeepAlive},
    },
};
use futures_util::{Stream, StreamExt};
use serde_json::{Value, json};

use crate::{AppState, DEPENDENCY_TIMEOUT, job_id, not_found, proxy, unavailable};

fn terminal(status: &str) -> bool {
    matches!(status, "done" | "failed" | "blocked" | "cancelled")
}

fn sequence(value: &Value) -> u64 {
    value["sequence"].as_u64().unwrap_or_default()
}

fn snapshot(detail: Value, cached: Option<Value>) -> Value {
    let mut snapshot = match cached {
        Some(cached)
            if !terminal(detail["status"].as_str().unwrap_or_default())
                || detail["status"] == cached["status"] =>
        {
            cached
        }
        _ => detail,
    };
    snapshot["type"] = json!("snapshot");
    snapshot
}

fn relay(
    snapshot: Value,
    messages: impl Stream<Item = Value>,
) -> impl Stream<Item = Result<Event, Infallible>> {
    async_stream::stream! {
        let mut seen = sequence(&snapshot);
        yield Ok(Event::default().event("snapshot").data(snapshot.to_string()));
        if terminal(snapshot["status"].as_str().unwrap_or_default()) {
            return;
        }

        futures_util::pin_mut!(messages);
        while let Some(message) = messages.next().await {
            let Some(kind) = message["type"].as_str() else { continue; };
            if !matches!(kind, "started" | "step" | "done" | "failed" | "blocked" | "cancelled") {
                continue;
            }
            let seq = sequence(&message);
            if seq != 0 && seq <= seen {
                continue;
            }
            seen = seen.max(seq);
            yield Ok(Event::default().event(kind).data(message.to_string()));
            if terminal(kind) {
                return;
            }
        }
    }
}

pub async fn events(
    State(state): State<AppState>,
    Path(raw_id): Path<String>,
    headers: HeaderMap,
) -> Response {
    let Some(id) = job_id(&raw_id) else {
        return not_found();
    };

    // Subscribe before either snapshot read so events during connection setup are buffered.
    let subscription = tokio::time::timeout(DEPENDENCY_TIMEOUT, async {
        let mut pubsub = state.redis.get_async_pubsub().await?;
        pubsub.subscribe(format!("progress:{id}")).await?;
        Ok::<_, redis::RedisError>(pubsub)
    })
    .await;
    let Ok(Ok(pubsub)) = subscription else {
        return unavailable();
    };

    let response = proxy::upstream(&state, Method::GET, &format!("/api/jobs/{id}"), &headers)
        .timeout(DEPENDENCY_TIMEOUT)
        .send()
        .await;
    let Ok(response) = response else {
        return unavailable();
    };
    if response.status() == StatusCode::NOT_FOUND {
        return not_found();
    }
    if !response.status().is_success() {
        return unavailable();
    }
    let Ok(detail) = response.json::<Value>().await else {
        return unavailable();
    };

    let cached = tokio::time::timeout(DEPENDENCY_TIMEOUT, async {
        let mut connection = state.redis.get_multiplexed_async_connection().await?;
        redis::cmd("HGET")
            .arg(format!("job:{id}"))
            .arg("event")
            .query_async::<Option<String>>(&mut connection)
            .await
    })
    .await;
    let cached = match cached {
        Ok(Ok(payload)) => payload.and_then(|value| serde_json::from_str::<Value>(&value).ok()),
        _ => return unavailable(),
    };
    let messages = pubsub.into_on_message().filter_map(|message| async move {
        let payload = message.get_payload::<String>().ok()?;
        serde_json::from_str(&payload).ok()
    });

    Sse::new(relay(snapshot(detail, cached), messages))
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("heartbeat"),
        )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;
    use futures_util::stream;

    #[tokio::test]
    async fn snapshot_precedes_progress_and_stream_closes_at_done() {
        let snapshot = json!({"type": "snapshot", "status": "running", "sequence": 1});
        let messages = stream::iter([
            json!({"type": "started", "sequence": 1}),
            json!({"type": "step", "step": 2, "sequence": 2}),
            json!({"type": "done", "sequence": 3}),
            json!({"type": "step", "step": 3, "sequence": 4}),
        ])
        .chain(stream::pending());
        let body = Sse::new(relay(snapshot, messages))
            .into_response()
            .into_body();
        let bytes = tokio::time::timeout(Duration::from_secs(1), to_bytes(body, 4096))
            .await
            .unwrap()
            .unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        let kinds: Vec<_> = text
            .lines()
            .filter_map(|line| line.strip_prefix("event: "))
            .collect();
        assert_eq!(kinds, ["snapshot", "step", "done"]);
    }

    #[test]
    fn terminal_database_state_overrides_stale_progress() {
        let detail = json!({"status": "done", "images": ["/images/id/0.webp"]});
        let cached = json!({"type": "step", "status": "running", "sequence": 4});
        assert_eq!(snapshot(detail, Some(cached))["status"], "done");
    }
}
