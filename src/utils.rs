/// Clip a string to `max` characters (never splits a UTF-8 code point).
pub fn clip(s: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max).collect();
    out.push_str("… [truncated]");
    out
}

/// Clip a string keeping both head (~35%) and tail (~65%) so errors and stack
/// traces at the end are preserved. Always UTF-8 safe.
pub fn clip_head_tail(s: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    let total_chars = s.chars().count();
    if total_chars <= max {
        return s.to_string();
    }
    if max < 80 {
        return clip(s, max);
    }

    let head_budget = (max * 35) / 100;
    let tail_budget = max.saturating_sub(head_budget);

    let mut head_end = s
        .char_indices()
        .nth(head_budget)
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    let tail_start_char = total_chars.saturating_sub(tail_budget);
    let mut tail_start = s
        .char_indices()
        .nth(tail_start_char)
        .map(|(i, _)| i)
        .unwrap_or(0);

    // Snap cleanly to nearby line boundaries when doing so keeps most of each slice.
    let head_slice = &s[..head_end];
    if let Some(nl) = head_slice.rfind('\n')
        && head_slice[nl..].chars().count() <= head_budget / 3
    {
        head_end = nl;
    }

    let tail_slice = &s[tail_start..];
    if let Some(nl) = tail_slice.find('\n')
        && tail_slice[..nl].chars().count() <= tail_budget / 3
    {
        tail_start = tail_start + nl + 1;
    }

    if head_end >= tail_start {
        return s.to_string();
    }

    let omitted = s[head_end..tail_start].chars().count();
    let head = s[..head_end].trim_end_matches('\n');
    let tail = s[tail_start..].trim_start_matches('\n');
    format!("{}\n… [truncated {} chars] …\n{}", head, omitted, tail)
}

fn clip_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out.push('…');
    out
}

pub fn display_diff_side_by_side(old_str: &str, new_str: &str) {
    let old_lines: Vec<&str> = old_str.lines().collect();
    let new_lines: Vec<&str> = new_str.lines().collect();
    let max_lines = old_lines.len().max(new_lines.len()).min(12);
    let left_width = old_lines
        .iter()
        .map(|l| l.chars().count())
        .max()
        .unwrap_or(0)
        .clamp(3, 60);

    println!("\x1b[36m╭─ changes\x1b[0m");
    for i in 0..max_lines {
        let old = old_lines.get(i).copied().unwrap_or("");
        let new = new_lines.get(i).copied().unwrap_or("");
        if old == new {
            println!("\x1b[90m│ {}\x1b[0m", clip_chars(old, left_width));
        } else {
            if !old.is_empty() {
                println!("\x1b[31m- {}\x1b[0m", clip_chars(old, left_width));
            }
            if !new.is_empty() {
                println!("\x1b[32m+ {}\x1b[0m", clip_chars(new, left_width));
            }
        }
    }
    if old_lines.len() > max_lines || new_lines.len() > max_lines {
        println!("\x1b[90m│ … (truncated)\x1b[0m");
    }
    println!("\x1b[36m╰─\x1b[0m");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_is_utf8_safe() {
        let text = "héllo wörld";
        let clipped = clip(text, 3);
        assert!(clipped.starts_with("hél"));
        assert!(clipped.contains("truncated"));
    }

    #[test]
    fn clip_head_tail_leaves_short_string_unchanged() {
        let text = "short output";
        assert_eq!(clip_head_tail(text, 100), text);
        assert_eq!(clip_head_tail(text, 0), "");
    }

    #[test]
    fn clip_head_tail_keeps_head_and_tail() {
        let mut lines = Vec::new();
        lines.push("HEADER LINE START".to_string());
        for i in 0..80 {
            lines.push(format!("middle line {} padding text here", i));
        }
        lines.push("FINAL ERROR: assertion failed".to_string());
        let text = lines.join("\n");

        let clipped = clip_head_tail(&text, 200);
        assert!(clipped.contains("HEADER LINE START"));
        assert!(clipped.contains("FINAL ERROR: assertion failed"));
        assert!(clipped.contains("… [truncated "));
        assert!(clipped.contains(" chars] …"));
    }

    #[test]
    fn clip_head_tail_is_utf8_safe() {
        let text = "héllo wörld 🚀 ".repeat(40);
        let clipped = clip_head_tail(&text, 120);
        assert!(clipped.starts_with("héllo"));
        assert!(clipped.contains("truncated"));
        assert!(clipped.ends_with("🚀 "));
    }
}
