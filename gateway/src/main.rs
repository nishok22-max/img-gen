mod proxy;
mod sse;

use std::{env, net::SocketAddr, path::PathBuf, time::Duration};

use axum::{
    Json, Router,
    body::Body,
    extract::{Path, Request, State},
    http::{HeaderValue, Method, StatusCode, header},
    middleware::{Next, from_fn},
    response::{IntoResponse, Response},
    routing::{any, get},
};
use serde_json::json;
use tokio_util::io::ReaderStream;
use tower_governor::{GovernorLayer, errors::GovernorError, governor::GovernorConfigBuilder};
use tower_http::{services::ServeDir, set_header::SetResponseHeaderLayer, trace::TraceLayer};
use uuid::Uuid;

const REQUEST_ID: &str = "x-request-id";
const SECRET_HEADER: &str = "x-imggen-gateway-secret";
const DEPENDENCY_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone)]
struct AppState {
    client: reqwest::Client,
    upstream: String,
    secret: HeaderValue,
    redis: redis::Client,
    images: PathBuf,
}

fn problem(status: StatusCode, code: &str, message: &str) -> Response {
    (status, Json(json!({"error": code, "message": message}))).into_response()
}

fn not_found() -> Response {
    problem(StatusCode::NOT_FOUND, "not_found", "Resource not found")
}

fn unavailable() -> Response {
    problem(
        StatusCode::SERVICE_UNAVAILABLE,
        "unavailable",
        "A backend service is unavailable",
    )
}

fn job_id(raw: &str) -> Option<Uuid> {
    let id = Uuid::parse_str(raw).ok()?;
    (id.get_version_num() == 4 && id.to_string().eq_ignore_ascii_case(raw)).then_some(id)
}

fn valid_image_name(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".webp") else {
        return false;
    };
    let index = stem.strip_suffix("_thumb").unwrap_or(stem);
    (1..=2).contains(&index.len()) && index.bytes().all(|byte| byte.is_ascii_digit())
}

async fn image_file(
    State(state): State<AppState>,
    Path((raw_id, name)): Path<(String, String)>,
) -> Response {
    let Some(id) = job_id(&raw_id) else {
        return not_found();
    };
    if !valid_image_name(&name) {
        return not_found();
    }
    let Ok(file) = tokio::fs::File::open(state.images.join(id.to_string()).join(name)).await else {
        return not_found();
    };
    (
        [
            (header::CONTENT_TYPE, "image/webp"),
            (header::CACHE_CONTROL, "public, max-age=31536000, immutable"),
        ],
        Body::from_stream(ReaderStream::new(file)),
    )
        .into_response()
}

async fn request_id(mut request: Request, next: Next) -> Response {
    let id = HeaderValue::from_str(&Uuid::new_v4().to_string()).expect("UUID is a header value");
    request.headers_mut().insert(REQUEST_ID, id.clone());
    let mut response = next.run(request).await;
    response.headers_mut().insert(REQUEST_ID, id);
    response
}

fn router(state: AppState, frontend: PathBuf) -> Router {
    let limit = GovernorConfigBuilder::default()
        .per_second(6)
        .burst_size(3)
        .methods(vec![Method::POST])
        .finish()
        .expect("valid submit quota");
    let limit_layer = GovernorLayer::new(limit).error_handler(|error| match error {
        GovernorError::TooManyRequests { wait_time, .. } => {
            let mut response = problem(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit",
                "Wait before submitting another job",
            );
            response
                .headers_mut()
                .insert(header::RETRY_AFTER, wait_time.max(1).into());
            response
        }
        _ => problem(
            StatusCode::INTERNAL_SERVER_ERROR,
            "internal_error",
            "Could not determine the client address",
        ),
    });

    Router::new()
        .route("/api/jobs", any(proxy::forward).layer(limit_layer))
        .route("/api/jobs/{id}/events", get(sse::events))
        .route("/api/{*path}", any(proxy::forward))
        .route("/images/{id}/{name}", get(image_file))
        .route("/healthz", get(proxy::health))
        .fallback_service(ServeDir::new(frontend))
        .with_state(state)
        .layer(
            TraceLayer::new_for_http().make_span_with(|request: &Request| {
                tracing::info_span!(
                    "http",
                    method = %request.method(),
                    path = %request.uri().path(),
                    request_id = ?request.headers().get(REQUEST_ID),
                )
            }),
        )
        .layer(from_fn(request_id))
        .layer(SetResponseHeaderLayer::if_not_present(
            header::CONTENT_SECURITY_POLICY,
            HeaderValue::from_static("default-src 'self'; img-src 'self'; object-src 'none'; frame-ancestors 'none'"),
        ))
        .layer(SetResponseHeaderLayer::if_not_present(
            header::X_CONTENT_TYPE_OPTIONS,
            HeaderValue::from_static("nosniff"),
        ))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    let env_file = root.join(".env");
    if env_file.is_file() {
        dotenvy::from_path(env_file)?;
    }
    let secret = env::var("IMGGEN_GATEWAY_SECRET").unwrap_or_default();
    if secret.is_empty() {
        return Err("Set IMGGEN_GATEWAY_SECRET in the gateway and FastAPI environments".into());
    }
    let data = env::var_os("IMGGEN_DATA_DIR").map_or_else(|| root.join("data"), PathBuf::from);
    let redis = env::var("IMGGEN_REDIS_URL").unwrap_or_else(|_| "redis://127.0.0.1:6379/0".into());
    let state = AppState {
        client: proxy::client()?,
        upstream: "http://127.0.0.1:8000".into(),
        secret: HeaderValue::from_str(&secret)?,
        redis: redis::Client::open(redis)?,
        images: data.join("images"),
    };
    let listener = tokio::net::TcpListener::bind("127.0.0.1:8080").await?;
    tracing::info!(address = %listener.local_addr()?, "Gateway ready");
    axum::serve(
        listener,
        router(state, root.join("frontend/dist"))
            .into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{body::to_bytes, extract::ConnectInfo};
    use tower::ServiceExt;

    #[test]
    fn accepts_only_webp_image_and_thumbnail_names() {
        for name in ["0.webp", "12.webp", "3_thumb.webp"] {
            assert!(valid_image_name(name), "{name}");
        }
        for name in [
            "",
            ".webp",
            "123.webp",
            "0-thumb.webp",
            "../0.webp",
            "0\\1.webp",
            "0.webp:secret",
            "０.webp",
            "abc.webp",
            "0.WEBP",
            "0_webp",
            "0_thumb_thumb.webp",
        ] {
            assert!(!valid_image_name(name), "{name}");
        }
        assert_eq!(job_id("00000000-0000-1000-8000-000000000000"), None);
        assert!(job_id(&Uuid::new_v4().to_string()).is_some());
    }

    #[tokio::test]
    async fn submit_bucket_limits_the_peer_and_body_limit_returns_json() {
        let state = AppState {
            client: proxy::client().unwrap(),
            upstream: "http://127.0.0.1:8000".into(),
            secret: HeaderValue::from_static("test"),
            redis: redis::Client::open("redis://127.0.0.1/").unwrap(),
            images: PathBuf::new(),
        };
        let app = router(state, PathBuf::new());
        let peer: SocketAddr = "127.0.0.1:40000".parse().unwrap();
        for index in 0..4 {
            let request = Request::post("/api/jobs")
                .extension(ConnectInfo(peer))
                .header(REQUEST_ID, "client-supplied")
                .body(Body::from(vec![b'x'; 16 * 1024 + 1]))
                .unwrap();
            let response = app.clone().oneshot(request).await.unwrap();
            assert_ne!(response.headers()[REQUEST_ID], "client-supplied");
            assert_eq!(
                response.headers()[header::X_CONTENT_TYPE_OPTIONS],
                "nosniff"
            );
            if index == 3 {
                assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
                assert!(response.headers().contains_key(header::RETRY_AFTER));
                let body = to_bytes(response.into_body(), 4096).await.unwrap();
                assert_eq!(
                    serde_json::from_slice::<serde_json::Value>(&body).unwrap()["error"],
                    "rate_limit"
                );
            } else {
                assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
            }
        }
    }
}
