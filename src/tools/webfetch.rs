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
        return Err("url must start with http:// or https://".to_string());
    }
    let parsed = reqwest::Url::parse(url).map_err(|e| format!("invalid url: {}", e))?;
    if is_private_url(&parsed) {
        return Err(
            "refusing to fetch a private/loopback address (set TERMX_ALLOW_PRIVATE_NET=1 to override)"
                .to_string(),
        );
    }
    let seconds = timeout_secs.unwrap_or(30).clamp(1, 120);
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(seconds))
        .user_agent(concat!("termx/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| format!("failed to build http client: {}", e))?;

    let response = client
        .get(url)
        .send()
        .await
        .map_err(|e| format!("request failed: {}", e))?;
    let status = response.status();
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();

    if let Some(final_url) = response.url().host_str() {
        let check = reqwest::Url::parse(&format!("{}://{}/", response.url().scheme(), final_url));
        if check.as_ref().is_ok_and(is_private_url) {
            return Err("refusing to follow a redirect to a private address".to_string());
        }
    }
    let mut bytes: Vec<u8> = Vec::new();
    let mut stream = response.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("failed to read body: {}", e))?;
        if bytes.len() + chunk.len() > MAX_BYTES {
            return Err(format!("response too large (limit {} bytes)", MAX_BYTES));
        }
        bytes.extend_from_slice(&chunk);
    }
    let body = String::from_utf8_lossy(&bytes).to_string();

    if !status.is_success() {
        return Err(format!(
            "HTTP {} for {}\n{}",
            status,
            url,
            crate::ui::truncate(&body, 2000)
        ));
    }

    let format = format.unwrap_or("markdown");
    let content = match format {
        "html" => body,
        "text" => strip_html(&body),
        _ => {
            if content_type.contains("html") {
                strip_html(&body)
            } else {
                body
            }
        }
    };

    let content = collapse_blank_lines(&content);
    Ok(format!(
        "Fetched {} ({})\n\n{}",
        url,
        status,
        crate::ui::truncate(&content, MAX_CHARS)
    ))
}

fn is_private_url(url: &reqwest::Url) -> bool {
    if std::env::var("TERMX_ALLOW_PRIVATE_NET").ok().as_deref() == Some("1") {
        return false;
    }
    let Some(host) = url.host_str() else {
        return false;
    };
    let host = host.trim_matches(['[', ']']).to_lowercase();
    if host == "localhost"
        || host.ends_with(".localhost")
        || host.ends_with(".local")
        || host == "::1"
        || host == "0.0.0.0"
    {
        return true;
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        return private_ip(ip);
    }
    let port = url.port_or_known_default().unwrap_or(80);
    if let Ok(addrs) = (host.as_str(), port).to_socket_addrs() {
        for addr in addrs {
            if private_ip(addr.ip()) {
                return true;
            }
        }
    }
    false
}

fn private_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
        }
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                || (v6.segments()[0] & 0xfe00) == 0xfc00
                || (v6.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

fn strip_html(html: &str) -> String {
    let scripts = Regex::new(
        r"(?is)<script.*?</script>|<style.*?</style>|<noscript.*?</noscript>|<svg.*?</svg>",
    )
    .unwrap();
    let text = scripts.replace_all(html, " ");
    let tags = Regex::new(r"(?s)<[^>]+>").unwrap();
    let text = tags.replace_all(&text, " ");
    let entities = Regex::new(r"&(nbsp|amp|lt|gt|quot|#39|apos|mdash|ndash|hellip);").unwrap();
    let text = entities.replace_all(&text, |caps: &regex::Captures| match &caps[1] {
        "nbsp" => " ".to_string(),
        "amp" => "&".to_string(),
        "lt" => "<".to_string(),
        "gt" => ">".to_string(),
        "quot" | "#39" | "apos" => if &caps[1] == "#39" || &caps[1] == "apos" {
            "'"
        } else {
            "\""
        }
        .to_string(),
        "mdash" => "—".to_string(),
        "ndash" => "–".to_string(),
        "hellip" => "…".to_string(),
        _ => caps[0].to_string(),
    });
    let spaces = Regex::new(r"[ \t]+").unwrap();
    spaces.replace_all(&text, " ").to_string()
}

fn collapse_blank_lines(text: &str) -> String {
    let lines: Vec<&str> = text.lines().map(|l| l.trim()).collect();
    let mut out: Vec<&str> = Vec::new();
    let mut blank = 0;
    for line in lines {
        if line.is_empty() {
            blank += 1;
            if blank > 1 {
                continue;
            }
        } else {
            blank = 0;
        }
        out.push(line);
    }
    out.join("\n").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_private_hosts() {
        for url in [
            "http://127.0.0.1/x",
            "http://localhost/x",
            "http://10.0.0.1/x",
            "http://192.168.1.1/x",
            "http://169.254.1.1/x",
        ] {
            let parsed = reqwest::Url::parse(url).unwrap();
            assert!(is_private_url(&parsed), "{url} should be private");
        }
        let public = reqwest::Url::parse("https://example.com/x").unwrap();
        assert!(!is_private_url(&public));
    }

    #[test]
    fn strips_html() {
        let text =
            strip_html("<html><style>x{}</style><h1>Hello &amp; bye</h1><p>World</p></html>");
        assert!(text.contains("Hello & bye"));
        assert!(!text.contains("<h1>"));
        assert!(!text.contains("x{}"));
    }

    #[test]
    fn blank_lines_collapse() {
        assert_eq!(collapse_blank_lines("a\n\n\n\nb"), "a\n\nb");
    }
}
