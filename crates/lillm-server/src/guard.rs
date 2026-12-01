use std::collections::HashSet;
use std::sync::Mutex;
use std::time::Instant;

use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri, header, uri::Authority};
use axum::middleware::Next;
use axum::response::Response;

use crate::errors::{ApiError, ApiResult};
use crate::{ServerConfig, ServerError};

pub(crate) const MAX_BODY: usize = 64 * 1024;
const BURST: f64 = 128.0;
const REQUESTS_PER_SECOND: f64 = 32.0;

pub(crate) struct Guard {
    hosts: HashSet<String>,
    https_origins: HashSet<String>,
    rate: Mutex<Bucket>,
}

struct Bucket {
    credits: f64,
    last: Instant,
}

impl Guard {
    pub(crate) fn new(config: &ServerConfig) -> Result<Self, ServerError> {
        if !config.bind.ip().is_loopback() {
            return Err(ServerError::Config("bind address must be loopback"));
        }
        let port = config.bind.port();
        let mut hosts = HashSet::from([config.bind.to_string(), format!("localhost:{port}")]);
        if port == 80 {
            hosts.extend([config.bind.ip().to_string(), "localhost".into()]);
        }
        for host in &config.allowed_hosts {
            let normal = authority(host).ok_or(ServerError::Config(
                "allowed_hosts requires exact HTTP authorities",
            ))?;
            hosts.insert(normal);
        }
        let mut https_origins = HashSet::new();
        for text in &config.allowed_origins {
            let (scheme, host) =
                origin(text).ok_or(ServerError::Config("invalid allowed HTTPS origin"))?;
            if scheme != "https" || !hosts.contains(&host) {
                return Err(ServerError::Config(
                    "allowed_origins must be HTTPS and explicitly match allowed_hosts",
                ));
            }
            https_origins.insert(host);
        }
        Ok(Self {
            hosts,
            https_origins,
            rate: Mutex::new(Bucket {
                credits: BURST,
                last: Instant::now(),
            }),
        })
    }

    fn take(&self) -> ApiResult<()> {
        let mut bucket = self.rate.lock().map_err(ApiError::internal)?;
        let now = Instant::now();
        bucket.credits = (bucket.credits
            + now.duration_since(bucket.last).as_secs_f64() * REQUESTS_PER_SECOND)
            .min(BURST);
        bucket.last = now;
        if bucket.credits < 1.0 {
            return Err(ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit",
                "Request rate limit exceeded",
            ));
        }
        bucket.credits -= 1.0;
        Ok(())
    }
}

fn authority(value: &str) -> Option<String> {
    let host: Authority = value.parse().ok()?;
    if value.contains(['@', '*', '%', ','])
        || (host.port().is_some() && host.port_u16().is_none())
        || host.host().is_empty()
    {
        return None;
    }
    Some(value.to_ascii_lowercase())
}

fn origin(value: &str) -> Option<(&'static str, String)> {
    let (scheme, host) = value.split_once("://")?;
    if host.contains(['/', '?', '#']) {
        return None;
    }
    let scheme = match scheme {
        "http" => "http",
        "https" => "https",
        _ => return None,
    };
    Some((scheme, authority(host)?))
}

pub(crate) fn single<'a>(headers: &'a HeaderMap, name: &str) -> ApiResult<Option<&'a str>> {
    let mut values = headers.get_all(name).iter();
    let value = values
        .next()
        .map(HeaderValue::to_str)
        .transpose()
        .map_err(|_| ApiError::bad("Invalid request header"))?;
    if values.next().is_some() {
        return Err(ApiError::bad("Duplicate request header"));
    }
    Ok(value)
}

fn validate_target(guard: &Guard, headers: &HeaderMap, uri: &Uri) -> ApiResult<()> {
    let host = single(headers, "host")?
        .and_then(authority)
        .ok_or_else(|| ApiError::bad("A valid Host header is required"))?;
    if !guard.hosts.contains(&host) || uri.authority().is_some() || uri.scheme().is_some() {
        return Err(ApiError::new(
            StatusCode::MISDIRECTED_REQUEST,
            "host_denied",
            "Host is not allowed",
        ));
    }
    let same_origin = |text| {
        origin(text).is_some_and(|(scheme, origin_host)| {
            origin_host == host && (scheme == "http" || guard.https_origins.contains(&host))
        })
    };
    if single(headers, "origin")?.is_some_and(|text| !same_origin(text))
        || single(headers, "sec-fetch-site")?
            .is_some_and(|value| matches!(value, "cross-site" | "same-site"))
    {
        return Err(ApiError::new(
            StatusCode::FORBIDDEN,
            "origin_denied",
            "Cross-origin requests are not allowed",
        ));
    }
    Ok(())
}

pub(crate) async fn validate(
    State(state): State<crate::State>,
    request: Request,
    next: Next,
) -> ApiResult<Response> {
    validate_target(&state.guard, request.headers(), request.uri())?;
    if request
        .uri()
        .path_and_query()
        .is_some_and(|value| value.as_str().len() > 4096)
    {
        return Err(ApiError::new(
            StatusCode::URI_TOO_LONG,
            "uri_limit",
            "Request target is too long",
        ));
    }
    if request.uri().path() == "/api" || request.uri().path().starts_with("/api/") {
        state.guard.take()?;
        if single(request.headers(), "content-length")?
            .is_some_and(|value| value.parse::<usize>().is_ok_and(|bytes| bytes > MAX_BODY))
        {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "body_limit",
                "Request body exceeds the allowed size",
            ));
        }
    }
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(
        header::REFERRER_POLICY,
        HeaderValue::from_static("no-referrer"),
    );
    headers
        .entry(header::CACHE_CONTROL)
        .or_insert(HeaderValue::from_static("no-store"));
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    Ok(response)
}
