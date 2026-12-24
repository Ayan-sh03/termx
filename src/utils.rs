/// Clip a string to `max` characters (never splits a UTF-8 code point).
pub fn clip(s: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    if s.chars().count() <= max {
        return s.into();
    }
    let head: String = s.chars().take(max).collect();
    format!("{head}… [truncated]")
}

/// Clip keeping ~35% head and ~65% tail so trailing errors survive (UTF-8 safe).
pub fn clip_head_tail(s: &str, max: usize) -> String {
    let total = s.chars().count();
    if max == 0 {
        return String::new();
    }
    if total <= max {
        return s.into();
    }
    if max < 80 {
        return clip(s, max);
    }
    let hb = (max * 35) / 100;
    let tb = max - hb;
    let idx = |n| s.char_indices().nth(n).map_or(s.len(), |(i, _)| i);
    let (mut he, mut ts) = (idx(hb), idx(total - tb));
    let near = |sub: &str, b: usize| sub.chars().count() <= b / 3;
    if let Some(nl) = s[..he].rfind('\n').filter(|&i| near(&s[i..he], hb)) {
        he = nl;
    }
    if let Some(nl) = s[ts..].find('\n').filter(|&i| near(&s[ts..ts + i], tb)) {
        ts += nl + 1;
    }
    if he >= ts {
        return s.into();
    }
    let h = s[..he].trim_end_matches('\n');
    let t = s[ts..].trim_start_matches('\n');
    let mid = s[he..ts].chars().count();
    format!("{h}\n… [truncated {mid} chars] …\n{t}")
}

pub fn display_diff_side_by_side(old_str: &str, new_str: &str) {
    let (ol, nl): (Vec<_>, Vec<_>) = (old_str.lines().collect(), new_str.lines().collect());
    let n = ol.len().max(nl.len()).min(12);
    let w = ol
        .iter()
        .map(|l| l.chars().count())
        .max()
        .unwrap_or(0)
        .clamp(3, 60);
    let cut = |s: &str| {
        if s.chars().count() <= w {
            return s.into();
        }
        format!("{}…", s.chars().take(w - 1).collect::<String>())
    };
    println!("\x1b[36m╭─ changes\x1b[0m");
    for i in 0..n {
        let o = ol.get(i).copied().unwrap_or("");
        let nw = nl.get(i).copied().unwrap_or("");
        if o == nw {
            println!("\x1b[90m│ {}\x1b[0m", cut(o));
            continue;
        }
        for (t, s) in [("\x1b[31m- ", o), ("\x1b[32m+ ", nw)] {
            if !s.is_empty() {
                println!("{t}{}\x1b[0m", cut(s));
            }
        }
    }
    if ol.len() > n || nl.len() > n {
        println!("\x1b[90m│ … (truncated)\x1b[0m");
    }
    println!("\x1b[36m╰─\x1b[0m");
}
