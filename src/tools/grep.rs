use std::fs;
use std::path::Path;

use regex::RegexBuilder;
use walkdir::WalkDir;

use crate::permissions::glob_match;
use crate::tools::is_skipped;

const MAX_FILE_SIZE: u64 = 2 * 1024 * 1024;
const DEFAULT_MAX_RESULTS: usize = 200;

pub struct GrepOptions<'a> {
    pub pattern: &'a str,
    pub path: &'a str,
    pub include: Option<&'a str>,
    pub case_sensitive: Option<bool>,
    pub fixed_strings: bool,
    pub max_results: Option<usize>,
}

/// Recursive regex search with optional include glob.
pub fn grep(opts: GrepOptions<'_>) -> Result<String, String> {
    let pat = if opts.fixed_strings {
        regex::escape(opts.pattern)
    } else {
        opts.pattern.into()
    };
    let mut rb = RegexBuilder::new(&pat);
    rb.case_insensitive(!opts.case_sensitive.unwrap_or(true));
    let re = rb.build().map_err(|e| format!("invalid regex: {e}"))?;
    let root = if opts.path.trim().is_empty() {
        "."
    } else {
        opts.path
    };
    let root_path = Path::new(root);
    if !root_path.exists() {
        return Err(format!("path does not exist: {root}"));
    }
    let inc = opts.include.unwrap_or("").trim();
    let limit = opts
        .max_results
        .unwrap_or(DEFAULT_MAX_RESULTS)
        .clamp(1, 5000);
    let (mut hits, mut scanned) = (Vec::new(), 0usize);
    let walk = WalkDir::new(root_path).follow_links(false).into_iter();
    'walk: for entry in walk.filter_entry(|e| !is_skipped(e.path())).flatten() {
        let too_big = entry.metadata().is_ok_and(|m| m.len() > MAX_FILE_SIZE);
        if !entry.file_type().is_file() || too_big {
            continue;
        }
        let path = entry.path();
        if !inc.is_empty() {
            let rel = path.strip_prefix(root_path).unwrap_or(path);
            let rel = rel.to_string_lossy().replace('\\', "/");
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !glob_match(inc, &rel) && !glob_match(inc, name) {
                continue;
            }
        }
        let Ok(text) = fs::read_to_string(path) else {
            continue;
        };
        scanned += 1;
        for (idx, line) in text.lines().enumerate() {
            if re.is_match(line) {
                let s = crate::ui::truncate(line.trim_end(), 300);
                hits.push(format!("{}:{}:{s}", path.display(), idx + 1));
                if hits.len() >= limit {
                    break 'walk;
                }
            }
        }
    }
    if hits.is_empty() {
        Ok(format!(
            "No matches for '{}' in {root} ({scanned} files scanned)",
            opts.pattern
        ))
    } else {
        let (n, body) = (hits.len(), hits.join("\n"));
        Ok(format!(
            "{n} match(es) across {scanned} scanned file(s):\n{body}"
        ))
    }
}

/// Backwards-compatible helper used by the original `search_in_files` tool.
pub fn search_in_files(
    pattern: &str,
    path: &str,
    case_sensitive: Option<bool>,
) -> Result<String, String> {
    let out = grep(GrepOptions {
        pattern,
        path,
        include: None,
        case_sensitive,
        fixed_strings: false,
        max_results: Some(DEFAULT_MAX_RESULTS),
    })?;
    if out.starts_with("No matches") {
        Err(out)
    } else {
        Ok(out)
    }
}
