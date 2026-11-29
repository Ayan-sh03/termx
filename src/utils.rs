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
}
