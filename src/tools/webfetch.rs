use std::net::{IpAddr, ToSocketAddrs};
use std::time::Duration;

use futures::StreamExt;
use regex::Regex;

const MAX_BYTES: usize = 2 * 1024 * 1024;
const MAX_CHARS: usize = 60_000;

/// Fetch a URL and return readable text, markdown-ish text, or raw HTML.
pub async fn webfetch(
    url: &str,
    format: Option<&str>,
    timeout_secs: Option<u64>,
) -> Result<String, String> {
    let url = url.trim();
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return Err("url must start with http:// or https://".into());
    }
    let parsed = reqwest::Url::parse(url).map_err(|e| format!("invalid url: {e}"))?;
    if is_private_url(&parsed) {
        let msg = "refusing to fetch a private/loopback address \
                   (set TERMX_ALLOW_PRIVATE_NET=1 to override)";
        return Err(msg.into());
    }
    let to = Duration::from_secs(timeout_secs.unwrap_or(30).clamp(1, 120));
    let ua = concat!("termx/", env!("CARGO_PKG_VERSION"));
    let client = reqwest::Client::builder()
        .timeout(to)
        .user_agent(ua)
        .build()
        .map_err(|e| format!("failed to build http client: {e}"))?;
    let resp = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("request failed: {e}"))?;
    let status = resp.status();
    let ct_hdr = resp.headers().get(reqwest::header::CONTENT_TYPE);
    let ct = ct_hdr
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    if let Some(host) = resp.url().host_str() {
        let redir = format!("{}://{host}/", resp.url().scheme());
        if reqwest::Url::parse(&redir).is_ok_and(|u| is_private_url(&u)) {
            return Err("refusing to follow a redirect to a private address".into());
        }
    }
    let (mut bytes, mut stream) = (Vec::new(), resp.bytes_stream());
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("failed to read body: {e}"))?;
        if bytes.len() + chunk.len() > MAX_BYTES {
            return Err(format!("response too large (limit {MAX_BYTES} bytes)"));
        }
        bytes.extend_from_slice(&chunk);
    }
    let body = String::from_utf8_lossy(&bytes).into_owned();
    if !status.is_success() {
        let head = crate::ui::truncate(&body, 2000);
        return Err(format!("HTTP {status} for {url}\n{head}"));
    }
    let content = match format.unwrap_or("markdown") {
        "html" => body,
        "text" => strip_html(&body),
        _ if ct.contains("html") => strip_html(&body),
        _ => body,
    };
    let clean = crate::ui::truncate(&collapse_blank_lines(&content), MAX_CHARS);
    Ok(format!("Fetched {url} ({status})\n\n{clean}"))
}

fn is_private_url(url: &reqwest::Url) -> bool {
    if std::env::var("TERMX_ALLOW_PRIVATE_NET").ok().as_deref() == Some("1") {
        return false;
    }
    let Some(host) = url.host_str() else {
        return false;
    };
    let h = host.trim_matches(['[', ']']).to_lowercase();
    let local = matches!(h.as_str(), "localhost" | "::1" | "0.0.0.0")
        || h.ends_with(".localhost")
        || h.ends_with(".local");
    if local {
        return true;
    }
    if let Ok(ip) = h.parse::<IpAddr>() {
        return private_ip(ip);
    }
    let port = url.port_or_known_default().unwrap_or(80);
    (h.as_str(), port)
        .to_socket_addrs()
        .is_ok_and(|mut a| a.any(|x| private_ip(x.ip())))
}

fn private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            v.is_loopback()
                || v.is_private()
                || v.is_link_local()
                || v.is_unspecified()
                || v.is_broadcast()
        }
        IpAddr::V6(v) => {
            let s = v.segments()[0];
            v.is_loopback()
                || v.is_unspecified()
                || (s & 0xfe00) == 0xfc00
                || (s & 0xffc0) == 0xfe80
        }
    }
}

fn strip_html(html: &str) -> String {
    let re = |p| Regex::new(p).unwrap();
    let skip = concat!(
        r"(?is)<script.*?</script>|<style.*?</style>",
        r"|<noscript.*?</noscript>|<svg.*?</svg>"
    );
    let s = re(skip).replace_all(html, " ");
    let t = re(r"(?s)<[^>]+>").replace_all(&s, " ");
    let ent = r"&(nbsp|amp|lt|gt|quot|#39|apos|mdash|ndash|hellip);";
    let e = re(ent).replace_all(&t, |c: &regex::Captures| {
        match &c[1] {
            "nbsp" => " ",
            "amp" => "&",
            "lt" => "<",
            "gt" => ">",
            "quot" => "\"",
            "#39" | "apos" => "'",
            "mdash" => "—",
            "ndash" => "–",
            "hellip" => "…",
            _ => &c[0],
        }
        .to_string()
    });
    re(r"[ \t]+").replace_all(&e, " ").into_owned()
}

fn collapse_blank_lines(text: &str) -> String {
    let (mut out, mut blank) = (Vec::new(), 0usize);
    for line in text.lines().map(str::trim) {
        blank = if line.is_empty() { blank + 1 } else { 0 };
        if blank <= 1 {
            out.push(line);
        }
    }
    out.join("\n").trim().to_string()
}
