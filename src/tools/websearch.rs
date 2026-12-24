use regex::Regex;

use crate::ui::truncate;

const MAX_HTML_BYTES: usize = 2 * 1024 * 1024;

/// Search DuckDuckGo's HTML endpoint (no API key required).
pub async fn websearch(query: &str, max_results: Option<u64>) -> Result<String, String> {
    let query = query.trim();
    if query.is_empty() {
        return Err("query is required".into());
    }
    let limit = max_results.unwrap_or(8).clamp(1, 20) as usize;
    let url = format!(
        "https://html.duckduckgo.com/html/?q={}",
        percent_encode(query)
    );
    let ua = concat!(
        "Mozilla/5.0 (compatible; termx/",
        env!("CARGO_PKG_VERSION"),
        ")"
    );
    let to = std::time::Duration::from_secs(25);
    let client = reqwest::Client::builder()
        .timeout(to)
        .user_agent(ua)
        .build()
        .map_err(|e| format!("failed to build http client: {e}"))?;
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("search request failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("search returned HTTP {}", resp.status()));
    }
    let bytes = resp
        .bytes()
        .await
        .map_err(|e| format!("failed to read search response: {e}"))?;
    if bytes.len() > MAX_HTML_BYTES {
        return Err("search response was unexpectedly large".into());
    }
    let results = parse_results(&String::from_utf8_lossy(&bytes), limit);
    if results.is_empty() {
        return Ok(format!("No search results for '{query}'."));
    }
    let mut out = format!("Search results for '{query}':\n");
    for (i, (title, url, snippet)) in results.iter().enumerate() {
        out.push_str(&format!("\n{}. {title}\n   {url}\n", i + 1));
        if !snippet.is_empty() {
            out.push_str(&format!("   {}\n", truncate(snippet, 240)));
        }
    }
    Ok(out)
}

fn parse_results(html: &str, limit: usize) -> Vec<(String, String, String)> {
    let (mut res, mut cur) = (Vec::new(), None::<(String, String)>);
    let mut snip = String::new();
    let href_re = Regex::new(r#"href\s*=\s*"([^"]*)""#).unwrap();
    let text_re = Regex::new(r"(?is)>(.*?)</a>").unwrap();
    let cap = |re: &Regex, l: &str| {
        re.captures(l)?
            .get(1)
            .map(|m| m.as_str().trim().to_string())
    };
    for line in html.lines().map(str::trim) {
        if line.contains("result__a") && line.contains("href=") {
            if let Some((t, u)) = cur.take() {
                res.push((t, u, std::mem::take(&mut snip)));
                if res.len() >= limit {
                    return res;
                }
            }
            if let (Some(h), Some(t)) = (cap(&href_re, line), cap(&text_re, line)) {
                cur = Some((clean(&t), decode_ddg_url(&h)));
            }
        } else if line.contains("result__snippet")
            && cur.is_some()
            && let Some(t) = cap(&text_re, line)
        {
            if !snip.is_empty() {
                snip.push(' ');
            }
            snip.push_str(&clean(&t));
        }
    }
    if let Some((t, u)) = cur {
        res.push((t, u, snip));
    }
    res.truncate(limit);
    res
}

fn decode_ddg_url(href: &str) -> String {
    let href = href.trim();
    if let Some((_, rest)) = href.split_once("uddg=") {
        return percent_decode(rest.split('&').next().unwrap_or(rest));
    }
    href.strip_prefix("//")
        .map_or_else(|| href.into(), |r| format!("https://{r}"))
}

fn clean(text: &str) -> String {
    let re = Regex::new(r"(?s)<[^>]+>").unwrap();
    let mut out = re.replace_all(text, " ").into_owned();
    let ents = [
        ("&amp;", "&"),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", "\""),
        ("&#x27;", "'"),
        ("&#39;", "'"),
        ("&nbsp;", " "),
    ];
    for (f, t) in ents {
        out = out.replace(f, t);
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.bytes() {
        match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn percent_decode(input: &str) -> String {
    let (bytes, mut out, mut i) = (input.as_bytes(), Vec::with_capacity(input.len()), 0);
    let hex = |b: u8| (b as char).to_digit(16).map(|d| d as u8);
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2]))
        {
            out.push(h * 16 + l);
            i += 3;
        } else {
            out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}
