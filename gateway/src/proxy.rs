use std::time::Duration;

use axum::{
    body::{Body, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode, header},
    response::{IntoResponse, Response},
};

use crate::{AppState, DEPENDENCY_TIMEOUT, REQUEST_ID, SECRET_HEADER, problem, unavailable};

const MAX_BODY: usize = 16 * 1024;

pub fn client() -> Result<reqwest::Client, reqwest::Error> {
    reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .connect_timeout(DEPENDENCY_TIMEOUT)
        .build()
}

pub fn upstream(
    state: &AppState,
    method: Method,
    path: &str,
    headers: &HeaderMap,
) -> reqwest::RequestBuilder {
    let mut request = state
        .client
        .request(method, format!("{}{path}", state.upstream))
        .header(SECRET_HEADER, &state.secret);
    for name in [
        header::CONTENT_TYPE,
        header::ACCEPT,
        header::HeaderName::from_static(REQUEST_ID),
    ] {
        if let Some(value) = headers.get(&name) {
            request = request.header(name, value);
        }
    }
    request
}

pub async fn forward(State(state): State<AppState>, request: Request) -> Response {
    let (parts, body) = request.into_parts();
    let bytes = match to_bytes(body, MAX_BODY).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return problem(
                StatusCode::PAYLOAD_TOO_LARGE,
                "body_too_large",
                "Request body exceeds 16 KB",
            );
        }
    };
    let path = parts
        .uri
        .path_and_query()
        .expect("origin-form URI")
        .as_str();
    match upstream(&state, parts.method, path, &parts.headers)
        .body(bytes)
        .send()
        .await
    {
        Ok(response) => {
            let mut result = Response::builder().status(response.status());
            for name in [header::CONTENT_TYPE, header::RETRY_AFTER, header::ALLOW] {
                if let Some(value) = response.headers().get(&name) {
                    result = result.header(name, value);
                }
            }
            result
                .body(Body::from_stream(response.bytes_stream()))
                .expect("validated upstream headers")
        }
        Err(error) => {
            tracing::warn!(%error, "FastAPI proxy request failed");
            unavailable()
        }
    }
}

pub async fn health(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let backend = upstream(&state, Method::GET, "/healthz", &headers)
        .timeout(DEPENDENCY_TIMEOUT)
        .send();
    let worker = tokio::time::timeout(DEPENDENCY_TIMEOUT, async {
        let mut connection = state.redis.get_multiplexed_async_connection().await?;
        redis::cmd("EXISTS")
            .arg("worker:heartbeat")
            .query_async::<bool>(&mut connection)
            .await
    });
    let (backend, worker) = tokio::join!(backend, worker);
    if backend.is_ok_and(|response| response.status().is_success())
        && matches!(worker, Ok(Ok(true)))
    {
        axum::Json(serde_json::json!({"status": "ok"})).into_response()
    } else {
        unavailable()
    }
}
