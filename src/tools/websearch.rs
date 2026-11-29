use regex::Regex;

use crate::ui::truncate;

const MAX_HTML_BYTES: usize = 2 * 1024 * 1024;

/// Search DuckDuckGo's HTML endpoint (no API key required).
pub async fn websearch(query: &str, max_results: Option<u64>) -> Result<String, String> {
    let query = query.trim();
    if query.is_empty() {
        return Err("query is required".to_string());
    }
    let limit = max_results.unwrap_or(8).clamp(1, 20) as usize;
    let encoded = percent_encode(query);
    let url = format!("https://html.duckduckgo.com/html/?q={}", encoded);
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(25))
        .user_agent(concat!(
            "Mozilla/5.0 (compatible; termx/",
            env!("CARGO_PKG_VERSION"),
            ")"
        ))
        .build()
        .map_err(|e| format!("failed to build http client: {}", e))?;
    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("search request failed: {}", e))?;
    if !response.status().is_success() {
        return Err(format!("search returned HTTP {}", response.status()));
    }
    let bytes = response
        .bytes()
        .await
        .map_err(|e| format!("failed to read search response: {}", e))?;
    if bytes.len() > MAX_HTML_BYTES {
        return Err("search response was unexpectedly large".to_string());
    }
    let html = String::from_utf8_lossy(&bytes);
    let results = parse_results(&html, limit);
    if results.is_empty() {
        return Ok(format!("No search results for '{}'.", query));
    }
    let mut out = format!("Search results for '{}':\n", query);
    for (index, (title, url, snippet)) in results.iter().enumerate() {
        out.push_str(&format!("\n{}. {}\n   {}\n", index + 1, title, url));
        if !snippet.is_empty() {
            out.push_str(&format!("   {}\n", truncate(snippet, 240)));
        }
    }
    Ok(out)
}

fn parse_results(html: &str, limit: usize) -> Vec<(String, String, String)> {
    let mut results: Vec<(String, String, String)> = Vec::new();
    let mut current: Option<(String, String)> = None;
    let mut snippet = String::new();

    for line in html.lines() {
        let line = line.trim();
        if line.contains("result__a") && line.contains("href=") {
            if let Some((title, url)) = current.take() {
                results.push((title, url, std::mem::take(&mut snippet)));
                if results.len() >= limit {
                    return results;
                }
            }
            let href = extract_attr(line, "href");
            let title = extract_anchor_text(line);
            if let (Some(href), Some(title)) = (href, title) {
                current = Some((clean(&title), decode_ddg_url(&href)));
            }
        } else if line.contains("result__snippet")
            && current.is_some()
            && let Some(text) = extract_anchor_text(line)
        {
            if !snippet.is_empty() {
                snippet.push(' ');
            }
            snippet.push_str(&clean(&text));
        }
    }
    if let Some((title, url)) = current {
        results.push((title, url, snippet));
    }
    results.truncate(limit);
    results
}

fn extract_attr(line: &str, attr: &str) -> Option<String> {
    let pattern = format!(r#"{}\s*=\s*"([^"]*)""#, regex::escape(attr));
    Regex::new(&pattern)
        .ok()?
        .captures(line)
        .and_then(|c| c.get(1).map(|m| m.as_str().to_string()))
}

fn extract_anchor_text(line: &str) -> Option<String> {
    let re = Regex::new(r"(?is)>(.*?)</a>").ok()?;
    re.captures(line)
        .and_then(|c| c.get(1).map(|m| m.as_str().trim().to_string()))
}

fn decode_ddg_url(href: &str) -> String {
    let href = href.trim();
    if let Some(pos) = href.find("uddg=") {
        let encoded = &href[pos + 5..];
        let encoded = encoded.split('&').next().unwrap_or(encoded);
        return percent_decode(encoded);
    }
    if let Some(rest) = href.strip_prefix("//") {
        return format!("https://{}", rest);
    }
    href.to_string()
}

fn clean(text: &str) -> String {
    let tags = Regex::new(r"(?s)<[^>]+>").unwrap();
    let text = tags.replace_all(text, " ");
    let entities = [
        ("&amp;", "&"),
        ("&lt;", "<"),
        ("&gt;", ">"),
        ("&quot;", "\""),
        ("&#x27;", "'"),
        ("&#39;", "'"),
        ("&nbsp;", " "),
    ];
    let mut out = text.to_string();
    for (from, to) in entities {
        out = out.replace(from, to);
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn percent_encode(input: &str) -> String {
    let mut out = String::new();
    for byte in input.as_bytes() {
        match *byte {
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*byte as char)
            }
            b' ' => out.push('+'),
            other => out.push_str(&format!("%{:02X}", other)),
        }
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(high), Some(low)) = (hex(bytes[i + 1]), hex(bytes[i + 2]))
        {
            out.push(high * 16 + low);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).to_string()
}

fn hex(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_results() {
        let html = r##"
        <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&amp;rut=x">Example <b>Title</b></a>
        <a class="result__snippet" href="#">A useful snippet.</a>
        <a rel="nofollow" class="result__a" href="https://rust-lang.org/">Rust</a>
        "##;
        let results = parse_results(html, 8);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, "Example Title");
        assert_eq!(results[0].1, "https://example.com/a?b=1");
        assert_eq!(results[0].2, "A useful snippet.");
        assert_eq!(results[1].1, "https://rust-lang.org/");
    }

    #[test]
    fn encoding_round_trips() {
        let input = "rust async & agent";
        assert_eq!(percent_decode(&percent_encode(input)), input);
    }
}
