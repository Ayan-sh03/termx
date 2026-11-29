use std::fs;
use std::path::Path;

use regex::{Regex, RegexBuilder};
use walkdir::WalkDir;

use crate::permissions::glob_match;

const MAX_FILE_SIZE: u64 = 2 * 1024 * 1024;
const DEFAULT_MAX_RESULTS: usize = 200;
const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".termx",
    ".venv",
    "__pycache__",
];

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
    let mut pattern = opts.pattern.to_string();
    if opts.fixed_strings {
        pattern = regex::escape(&pattern);
    }
    let re: Regex = RegexBuilder::new(&pattern)
        .case_insensitive(!opts.case_sensitive.unwrap_or(true))
        .build()
        .map_err(|e| format!("invalid regex: {}", e))?;

    let root = if opts.path.trim().is_empty() {
        "."
    } else {
        opts.path
    };
    let root_path = Path::new(root);
    if !root_path.exists() {
        return Err(format!("path does not exist: {}", root));
    }
    let include = opts.include.unwrap_or("").trim();
    let limit = opts
        .max_results
        .unwrap_or(DEFAULT_MAX_RESULTS)
        .clamp(1, 5000);

    let mut hits: Vec<String> = Vec::new();
    let mut scanned = 0usize;

    for entry in WalkDir::new(root_path)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| !is_skipped(e.path()))
    {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        if !entry.file_type().is_file() {
            continue;
        }
        let path = entry.path();
        if let Ok(meta) = entry.metadata()
            && meta.len() > MAX_FILE_SIZE
        {
            continue;
        }
        if !include.is_empty() {
            let rel = path
                .strip_prefix(root_path)
                .unwrap_or(path)
                .to_string_lossy()
                .replace('\\', "/");
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !glob_match(include, &rel) && !glob_match(include, name) {
                continue;
            }
        }
        let text = match fs::read_to_string(path) {
            Ok(t) => t,
            Err(_) => continue,
        };
        scanned += 1;
        for (idx, line) in text.lines().enumerate() {
            if re.is_match(line) {
                hits.push(format!(
                    "{}:{}:{}",
                    path.display(),
                    idx + 1,
                    crate::ui::truncate(line.trim_end(), 300)
                ));
                if hits.len() >= limit {
                    break;
                }
            }
        }
        if hits.len() >= limit {
            break;
        }
    }

    if hits.is_empty() {
        Ok(format!(
            "No matches for '{}' in {} ({} files scanned)",
            opts.pattern, root, scanned
        ))
    } else {
        Ok(format!(
            "{} match(es) across {} scanned file(s):\n{}",
            hits.len(),
            scanned,
            hits.join("\n")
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

fn is_skipped(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(|n| SKIP_DIRS.contains(&n))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn finds_matches() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("a.rs"), "fn main() {}\n// needle\n").unwrap();
        fs::write(dir.path().join("b.txt"), "needle\n").unwrap();
        let out = grep(GrepOptions {
            pattern: "needle",
            path: dir.path().to_str().unwrap(),
            include: Some("*.rs"),
            case_sensitive: Some(true),
            fixed_strings: false,
            max_results: None,
        })
        .unwrap();
        assert!(out.contains("a.rs:2"));
        assert!(!out.contains("b.txt"));
    }

    #[test]
    fn fixed_strings_escape_regex() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("a.txt"), "a.b\n").unwrap();
        let out = grep(GrepOptions {
            pattern: "a.b",
            path: dir.path().to_str().unwrap(),
            include: None,
            case_sensitive: Some(true),
            fixed_strings: true,
            max_results: None,
        })
        .unwrap();
        assert!(out.contains("a.txt:1"));
    }
}
