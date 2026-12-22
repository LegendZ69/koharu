//! The HTTP client hosted models go through: rig's own, shared by the process,
//! sending a request that failed for now again, after the wait rig reads from
//! its reply, or a growing one when it names none. rig's own `RetryPolicy`
//! isn't attached: it waits as long as a reply asks, reads no rate-limit
//! reset, and doesn't cover model lists.
//! For a vendor the user signs in to, it also puts the sign-in's current
//! credential on each request, so a long-lived model outlives any one token.

use std::{
    collections::HashMap,
    future::Future,
    hash::{BuildHasher as _, Hasher as _},
    sync::{Arc, LazyLock, Mutex},
    time::{Duration, Instant, SystemTime},
};

use anyhow::{Context, Result};
use backon::{BackoffBuilder, ExponentialBuilder};
use futures::{future::BoxFuture, stream};
use http::{Method, StatusCode, request::Parts};
use rig_core::{
    error::{ErrorReport, FailureClass, ProviderError, RateLimits},
    http_client::{self, BoxedStream, Bytes, HttpClientExt, RequestBody},
};
use rig_reqwest::ReqwestClient;

/// What a vendor the user signs in to puts on each request: the sign-in's
/// credential, refreshed first when it has expired, and whatever else the
/// vendor's endpoint requires of a signed-in request.
pub(crate) trait SignIn: Send + Sync {
    fn authorize<'a>(&'a self, parts: &'a mut Parts) -> BoxFuture<'a, Result<()>>;
}

/// Notification emitted whenever a hosted request waits to retry a transient
/// failure (such as HTTP 429 rate limiting or 5xx overload).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetryNotice {
    /// 1-based retry attempt number, or `0` when pausing for an active shared
    /// per-host rate-limit cooldown before sending.
    pub attempt: u32,
    /// HTTP status code returned by the provider, if any.
    pub status: Option<u16>,
    /// Whether the retry was triggered by rate limiting (HTTP 429 / `RESOURCE_EXHAUSTED`).
    pub rate_limited: bool,
    /// Delay before the next attempt is sent.
    pub wait: Duration,
    /// Provider error description for diagnostics.
    pub reason: String,
}

type RetryObserver = Arc<dyn Fn(RetryNotice) + Send + Sync>;

tokio::task_local! {
    static RETRY_OBSERVER: RetryObserver;
}

/// Runs `future` while notifying `observer` whenever a hosted request within
/// this task backs off to retry.
pub async fn with_retry_observer<F: Future>(
    observer: impl Fn(RetryNotice) + Send + Sync + 'static,
    future: F,
) -> F::Output {
    RETRY_OBSERVER.scope(Arc::new(observer), future).await
}

/// Delivers `notice` to the enclosing task's [`with_retry_observer`], if any.
pub fn notify_retry(notice: RetryNotice) {
    let _ = RETRY_OBSERVER.try_with(|observer| observer(notice));
}

#[derive(Clone, Default)]
pub(crate) struct Http {
    client: ReqwestClient,
    sign_in: Option<Arc<dyn SignIn>>,
    /// Keeps rate-limit retries bounded for interactive auth flows (`sign_in` /
    /// `sign_out`) where the user waits synchronously for a short round-trip.
    bounded_rate_limits: bool,
}

/// A non-429 transient failure (5xx or dropped connection) is retried up to
/// nine times, growing exponentially with jitter up to 30–60 seconds apart.
const REPLY: ExponentialBuilder = ExponentialBuilder::new()
    .with_max_delay(Duration::from_secs(30))
    .with_max_times(9)
    .with_jitter();

/// A retryable HTTP 429 rate limit keeps auto-retrying with jittered
/// exponential backoff (1–2s, 2–4s, …, capped at 30–60s) until capacity
/// recovers or the caller cancels the request.
const RATE_LIMIT: ExponentialBuilder = ExponentialBuilder::new()
    .with_max_delay(Duration::from_secs(30))
    .without_max_times()
    .with_jitter();

/// A model list is asked for four times, as the interface waits for it.
const LIST: ExponentialBuilder = ExponentialBuilder::new().with_jitter();

/// rig's own client, for the requests Koharu makes outside rig.
pub(crate) fn reqwest() -> Result<reqwest::Client> {
    ReqwestClient::default()
        .inner()
        .cloned()
        .context("couldn't build the HTTP client")
}

/// The longest explicit wait honored for non-429 / model-list requests, as
/// OpenAI's Python library has it; a reply asking for more fails immediately.
const LONGEST_WAIT: Duration = Duration::from_secs(120);

/// The longest explicit `Retry-After` / reset wait honored for retryable 429
/// rate limits before treating the quota window as exhausted (e.g. daily cap).
const LONGEST_RATE_LIMIT_WAIT: Duration = Duration::from_secs(300);

/// Shared per-authority (`host[:port]`) rate-limit cooldown so concurrent
/// requests across projects/windows wait together instead of amplifying 429s.
static COOLDOWN: LazyLock<Mutex<HashMap<String, Instant>>> = LazyLock::new(Default::default);

/// Minimum remaining cooldown worth sleeping for (avoids re-sleeping on timer
/// wake-up rounding).
const MIN_COOLDOWN: Duration = Duration::from_millis(50);

/// Upper bound on random stagger added when waking from another request's
/// shared cooldown so concurrent tasks don't collide on the exact millisecond.
const COOLDOWN_STAGGER_MS: u64 = 1000;

fn authority_key(parts: &Parts) -> Option<String> {
    parts
        .uri
        .authority()
        .map(|authority| authority.as_str().to_ascii_lowercase())
}

fn cooldown_wait(authority: &str) -> Option<Duration> {
    let now = Instant::now();
    let mut map = COOLDOWN.lock().unwrap_or_else(|e| e.into_inner());
    let until = *map.get(authority)?;
    match until.checked_duration_since(now) {
        Some(remaining) if remaining >= MIN_COOLDOWN => Some(remaining),
        _ => {
            map.remove(authority);
            None
        }
    }
}

fn record_cooldown(authority: &str, delay: Duration) {
    let until = Instant::now() + delay;
    let mut map = COOLDOWN.lock().unwrap_or_else(|e| e.into_inner());
    map.entry(authority.to_owned())
        .and_modify(|existing| {
            if until > *existing {
                *existing = until;
            }
        })
        .or_insert(until);
}

fn clear_cooldown(authority: &str) {
    let mut map = COOLDOWN.lock().unwrap_or_else(|e| e.into_inner());
    map.remove(authority);
    if map.len() > 32 {
        let now = Instant::now();
        map.retain(|_, until| *until > now);
    }
}

fn jitter_ms(max_ms: u64) -> Duration {
    let random = std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish();
    Duration::from_millis(random % max_ms.max(1))
}

/// Computes the retry delay for a retryable rate-limit [`ErrorReport`] (such as
/// a mid-stream SSE 429 / `RESOURCE_EXHAUSTED` that arrived after HTTP 200),
/// using the same cap and jittered exponential curve as hosted HTTP retries.
/// Returns `None` if `report` is not a retryable rate limit or asks to wait
/// longer than [`LONGEST_RATE_LIMIT_WAIT`].
pub fn rate_limit_wait(report: &ErrorReport, attempt: u32) -> Option<Duration> {
    if !report.is_retryable() || report.failure_class() != FailureClass::RateLimited {
        return None;
    }
    let now = SystemTime::now();
    let asked = report
        .retry_after(now)
        .or_else(|| {
            report
                .provider_response_headers()
                .and_then(|h| reset_headers(h, now))
        })
        .filter(|delay| !delay.is_zero());
    match asked {
        Some(asked) => (asked <= LONGEST_RATE_LIMIT_WAIT).then_some(asked),
        None => {
            let shift = attempt.min(5);
            let base_secs = (1u64 << shift).min(30);
            let base = Duration::from_secs(base_secs);
            Some(base + jitter_ms(base.as_millis() as u64))
        }
    }
}

/// The reply `error` holds, when the vendor answered, as rig reads it.
fn reply(error: &http_client::Error) -> Option<ErrorReport> {
    let http_client::Error::InvalidStatusCodeWithDetails {
        status,
        body,
        headers,
    } = error
    else {
        return None;
    };
    let error =
        http_client::Error::non_success_with_details(*status, headers.clone(), body.clone());
    Some(ProviderError::from(error).report())
}

fn error_status(error: &http_client::Error) -> Option<u16> {
    match error {
        http_client::Error::InvalidStatusCodeWithDetails { status, .. } => Some(status.as_u16()),
        _ => None,
    }
}

/// Whether `error` is a retryable rate limit (HTTP 429 / `RESOURCE_EXHAUSTED`),
/// excluding final quota exhaustion (`insufficient_quota`, `quota_exceeded`,
/// `billing_hard_limit_reached`) which rig marks non-retryable.
fn is_rate_limited(error: &http_client::Error) -> bool {
    reply(error).is_some_and(|report| {
        report.is_retryable() && report.failure_class() == FailureClass::RateLimited
    })
}

/// Whether a request that failed with `error` may pass sent again: a reply rig
/// calls retryable, or a connection lost before one. A server that couldn't be
/// reached, such as a local one that isn't running, isn't tried again.
fn retryable(error: &http_client::Error) -> bool {
    if let Some(reply) = reply(error) {
        return reply.is_retryable();
    }
    let http_client::Error::Transient(source) = error else {
        return false;
    };
    !source
        .downcast_ref::<reqwest::Error>()
        .is_some_and(reqwest::Error::is_connect)
}

/// The wait before a request that failed with `error` is sent again: what its
/// reply asks for, else until a spent allowance resets, else `backoff`'s.
/// `None`, once `backoff` runs out or the wait is too long, sends it no more.
fn wait(
    error: &http_client::Error,
    backoff: Option<Duration>,
    longest_wait: Duration,
) -> Option<Duration> {
    let backoff = backoff?;
    let now = SystemTime::now();
    let asked = reply(error)
        .and_then(|reply| reply.retry_after(now))
        .or_else(|| reset(error, now))
        .filter(|wait| !wait.is_zero());
    match asked {
        Some(asked) => (asked <= longest_wait).then_some(asked),
        None => Some(backoff),
    }
}

/// How long after `now` the allowances `headers` say are spent reset.
/// OpenRouter's say so in place of a wait.
fn reset_headers(headers: &http::HeaderMap, now: SystemTime) -> Option<Duration> {
    let limits = RateLimits::from_headers(headers, now);
    [limits.requests, limits.tokens]
        .into_iter()
        .flatten()
        .filter(|allowance| allowance.remaining == 0)
        .filter_map(|allowance| allowance.resets_in)
        .max()
}

/// How long after `now` the allowances `error`'s rate-limit headers say are
/// spent reset. OpenRouter's say so in place of a wait.
fn reset(error: &http_client::Error, now: SystemTime) -> Option<Duration> {
    reset_headers(error.non_success_headers()?, now)
}

impl Http {
    /// A client whose requests carry `sign_in`'s credential.
    pub(crate) fn signed_in(sign_in: impl SignIn + 'static) -> Self {
        Self {
            client: ReqwestClient::default(),
            sign_in: Some(Arc::new(sign_in)),
            bounded_rate_limits: false,
        }
    }

    /// A client for interactive sign-in / sign-out flows whose 429 retries stay
    /// bounded instead of waiting indefinitely.
    pub(crate) fn auth() -> Self {
        Self {
            client: ReqwestClient::default(),
            sign_in: None,
            bounded_rate_limits: true,
        }
    }

    /// `parts` as the sign-in authorizes them.
    #[allow(clippy::result_large_err)]
    pub(crate) async fn authorized(&self, mut parts: Parts) -> http_client::Result<Parts> {
        if let Some(sign_in) = &self.sign_in {
            sign_in
                .authorize(&mut parts)
                .await
                .map_err(http_client::Error::permanent)?;
        }
        Ok(parts)
    }

    fn send_with(
        &self,
        request: http::Request<RequestBody>,
        list_backoff: ExponentialBuilder,
        reply_backoff: ExponentialBuilder,
        rate_limit_backoff: ExponentialBuilder,
    ) -> impl Future<Output = http_client::Result<http::Response<BoxedStream>>> + Send + 'static
    {
        let http = self.clone();
        let (parts, body) = request.into_parts();
        let is_get = parts.method == Method::GET;
        let authority = (!is_get).then(|| authority_key(&parts)).flatten();
        let bounded_rate_limits = is_get || http.bounded_rate_limits;
        async move {
            let mut list_or_reply = if is_get { list_backoff } else { reply_backoff }.build();
            let mut rate_limit = if bounded_rate_limits {
                if is_get { list_backoff } else { reply_backoff }
            } else {
                rate_limit_backoff
            }
            .build();
            let mut attempt: u32 = 0;

            let sent = loop {
                if let Some(host) = authority.as_deref()
                    && let Some(remaining) = cooldown_wait(host)
                {
                    let delay = remaining + jitter_ms(COOLDOWN_STAGGER_MS);
                    tracing::warn!(
                        attempt,
                        "rate limit cooldown active for {host}; waiting {delay:?}"
                    );
                    notify_retry(RetryNotice {
                        attempt,
                        status: Some(StatusCode::TOO_MANY_REQUESTS.as_u16()),
                        rate_limited: true,
                        wait: delay,
                        reason: format!("rate limit cooldown for {host}"),
                    });
                    tokio::time::sleep(delay).await;
                }

                let attempt_result = async {
                    let parts = http.authorized(parts.clone()).await?;
                    let request = http::Request::from_parts(parts, body.clone());
                    http_client::reject_non_success(http.client.send(request).await?).await
                }
                .await;

                match attempt_result {
                    Ok(response) => {
                        if let Some(host) = authority.as_deref() {
                            clear_cooldown(host);
                        }
                        break Ok(response);
                    }
                    Err(error) => {
                        if !retryable(&error) {
                            break Err(error);
                        }
                        let rate_limited = is_rate_limited(&error);
                        let next_backoff = if rate_limited {
                            rate_limit.next()
                        } else {
                            list_or_reply.next()
                        };
                        let longest_wait = if rate_limited && !bounded_rate_limits {
                            LONGEST_RATE_LIMIT_WAIT
                        } else {
                            LONGEST_WAIT
                        };
                        let Some(delay) = wait(&error, next_backoff, longest_wait) else {
                            break Err(error);
                        };
                        attempt = attempt.saturating_add(1);
                        if rate_limited && let Some(host) = authority.as_deref() {
                            record_cooldown(host, delay);
                        }
                        let status = error_status(&error);
                        tracing::warn!(
                            attempt,
                            status,
                            rate_limited,
                            "{error}; asking again in {delay:?}"
                        );
                        notify_retry(RetryNotice {
                            attempt,
                            status,
                            rate_limited,
                            wait: delay,
                            reason: error.to_string(),
                        });
                        tokio::time::sleep(delay).await;
                    }
                }
            };

            let Err(http_client::Error::InvalidStatusCodeWithDetails {
                status,
                body,
                headers,
            }) = sent
            else {
                return sent;
            };
            let body: BoxedStream = Box::pin(stream::iter([Ok(Bytes::from(body))]));
            let mut response = http::Response::new(body);
            *response.status_mut() = status;
            *response.headers_mut() = headers;
            Ok(response)
        }
    }
}

impl HttpClientExt for Http {
    /// `request` as the sign-in authorizes it, sent again while it fails for
    /// now. A reply that failed for good comes back a reply, its body read
    /// to the text of its error, for rig to read as it reads any other.
    fn send(
        &self,
        request: http::Request<RequestBody>,
    ) -> impl Future<Output = http_client::Result<http::Response<BoxedStream>>> + Send + 'static
    {
        self.send_with(request, LIST, REPLY, RATE_LIMIT)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use http::header::AUTHORIZATION;
    use tokio::{
        io::{AsyncReadExt as _, AsyncWriteExt as _},
        net::TcpListener,
    };

    use super::*;

    async fn spawn_server(
        handler: impl Fn(usize) -> (u16, Vec<(&'static str, String)>, String) + Send + Sync + 'static,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handler = Arc::new(handler);
        let calls = Arc::new(AtomicUsize::new(0));
        tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let handler = Arc::clone(&handler);
                let call = calls.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let _ = stream.read(&mut buf).await;
                    let (status, headers, body) = handler(call);
                    let reason = match status {
                        200 => "OK",
                        429 => "Too Many Requests",
                        503 => "Service Unavailable",
                        _ => "Error",
                    };
                    let mut raw = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
                        body.len()
                    );
                    for (name, value) in headers {
                        raw.push_str(&format!("{name}: {value}\r\n"));
                    }
                    raw.push_str("\r\n");
                    raw.push_str(&body);
                    let _ = stream.write_all(raw.as_bytes()).await;
                });
            }
        });
        format!("http://{addr}")
    }

    const FAST_LIST: ExponentialBuilder = ExponentialBuilder::new()
        .with_min_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(2))
        .with_max_times(3);
    const FAST_REPLY: ExponentialBuilder = ExponentialBuilder::new()
        .with_min_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(2))
        .with_max_times(9);
    const FAST_RATE_LIMIT: ExponentialBuilder = ExponentialBuilder::new()
        .with_min_delay(Duration::from_millis(1))
        .with_max_delay(Duration::from_millis(2))
        .without_max_times();

    #[tokio::test]
    async fn another_providers_request_is_left_alone() {
        let (parts, ()) = http::Request::post("https://example.com")
            .header(AUTHORIZATION, "Bearer key")
            .body(())
            .unwrap()
            .into_parts();
        let parts = Http::default().authorized(parts).await.unwrap();
        assert_eq!(parts.headers[AUTHORIZATION], "Bearer key");
    }

    #[tokio::test]
    async fn vertex_429_auto_retries_beyond_nine_attempts_and_notifies_observer() {
        let vertex_429 = r#"{"error":{"code":429,"message":"Resource exhausted. Please try again later.","status":"RESOURCE_EXHAUSTED"}}"#;
        let base = spawn_server(move |call| {
            if call < 12 {
                (429, Vec::new(), vertex_429.to_owned())
            } else {
                (200, Vec::new(), r#"{"ok":true}"#.to_owned())
            }
        })
        .await;
        let notices = Arc::new(Mutex::new(Vec::new()));
        let recorded = Arc::clone(&notices);
        let request = http::Request::post(format!("{base}/v1/models:generateContent"))
            .body(RequestBody::Bytes(Bytes::from_static(b"{}")))
            .unwrap();
        let response = with_retry_observer(
            move |notice| {
                recorded.lock().unwrap().push(notice);
            },
            Http::default().send_with(request, FAST_LIST, FAST_REPLY, FAST_RATE_LIMIT),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let notices = notices.lock().unwrap();
        assert_eq!(notices.len(), 12);
        assert!(
            notices
                .iter()
                .all(|n| n.rate_limited && n.status == Some(429))
        );
        assert_eq!(notices.first().unwrap().attempt, 1);
        assert_eq!(notices.last().unwrap().attempt, 12);
    }

    #[tokio::test]
    async fn permanent_quota_429_and_excessive_retry_after_fail_immediately() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let base = spawn_server(move |_| {
            seen.fetch_add(1, Ordering::SeqCst);
            (
                429,
                Vec::new(),
                r#"{"error":{"code":"insufficient_quota","message":"You exceeded your current quota."}}"#.to_owned(),
            )
        })
        .await;
        let request = http::Request::post(format!("{base}/v1/chat/completions"))
            .body(RequestBody::Bytes(Bytes::from_static(b"{}")))
            .unwrap();
        let response = Http::default()
            .send_with(request, FAST_LIST, FAST_REPLY, FAST_RATE_LIMIT)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let long_calls = Arc::new(AtomicUsize::new(0));
        let long_seen = Arc::clone(&long_calls);
        let long_base = spawn_server(move |_| {
            long_seen.fetch_add(1, Ordering::SeqCst);
            (
                429,
                vec![("Retry-After", "3600".to_owned())],
                r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"daily quota"}}"#
                    .to_owned(),
            )
        })
        .await;
        let request = http::Request::post(format!("{long_base}/v1/models:generateContent"))
            .body(RequestBody::Bytes(Bytes::from_static(b"{}")))
            .unwrap();
        let response = Http::default()
            .send_with(request, FAST_LIST, FAST_REPLY, FAST_RATE_LIMIT)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(long_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn get_requests_stay_bounded_on_429() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let base = spawn_server(move |_| {
            seen.fetch_add(1, Ordering::SeqCst);
            (
                429,
                Vec::new(),
                r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}"#.to_owned(),
            )
        })
        .await;
        let request = http::Request::get(format!("{base}/v1beta/models"))
            .body(RequestBody::Bytes(Bytes::new()))
            .unwrap();
        let response = Http::default()
            .send_with(request, FAST_LIST, FAST_REPLY, FAST_RATE_LIMIT)
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
        assert_eq!(calls.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn rate_limit_wait_honors_retry_after_and_rejects_final_or_excessive_waits() {
        let retryable = ProviderError::from_http_response(
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"slow down"}}"#,
        )
        .report();
        let delay = rate_limit_wait(&retryable, 0).expect("retryable 429 waits");
        assert!(delay >= Duration::from_secs(1) && delay < Duration::from_secs(2));

        let capped = rate_limit_wait(&retryable, 10).expect("capped backoff");
        assert!(capped >= Duration::from_secs(30) && capped < Duration::from_secs(60));

        let final_quota = ProviderError::from_http_response(
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":"insufficient_quota","message":"out of credit"}}"#,
        )
        .report();
        assert_eq!(rate_limit_wait(&final_quota, 0), None);

        let mut headers = http::HeaderMap::new();
        headers.insert("retry-after", "600".parse().unwrap());
        let too_long = ProviderError::from_http_response(
            StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}"#,
        )
        .with_response_headers(Some(headers))
        .report();
        assert_eq!(rate_limit_wait(&too_long, 0), None);
    }

    #[test]
    fn shared_host_cooldown_tracks_longest_window_and_clears_on_success() {
        let host = "cooldown-unit-test.invalid:443";
        clear_cooldown(host);
        assert_eq!(cooldown_wait(host), None);

        record_cooldown(host, Duration::from_secs(5));
        let first = cooldown_wait(host).expect("active cooldown");
        assert!(first <= Duration::from_secs(5) && first >= Duration::from_secs(4));

        // A shorter cooldown never shrinks an existing longer cooldown.
        record_cooldown(host, Duration::from_secs(1));
        assert!(cooldown_wait(host).expect("kept longer cooldown") >= Duration::from_secs(4));

        // A longer cooldown extends it.
        record_cooldown(host, Duration::from_secs(10));
        assert!(cooldown_wait(host).expect("extended cooldown") >= Duration::from_secs(9));

        clear_cooldown(host);
        assert_eq!(cooldown_wait(host), None);
    }
}
