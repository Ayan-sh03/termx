use std::path::{Path, PathBuf};

use walkdir::WalkDir;

use crate::permissions::glob_match;

const MAX_RESULTS: usize = 2000;
const SKIP_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    ".termx",
    ".venv",
    "__pycache__",
];

/// Find files/directories matching a glob pattern.
///
/// Supports `*`, `?` and `**`. Patterns without a slash are
/// matched against the file name as well as the full relative path.
pub fn glob_files(pattern: &str, path: &str) -> Result<String, String> {
    let pattern = pattern.trim();
    if pattern.is_empty() {
        return Err("pattern is required".to_string());
    }
    let root = if path.trim().is_empty() { "." } else { path };
    let root_path = Path::new(root);
    if !root_path.exists() {
        return Err(format!("path does not exist: {}", root));
    }

    let normalized = pattern.trim_start_matches("./");
    let want_dirs = normalized.ends_with('/');
    let normalized = normalized.trim_end_matches('/');
    let basename_only = !normalized.contains('/');

    let mut matches: Vec<String> = Vec::new();
    for entry in WalkDir::new(root_path)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| !is_skipped(e.path()))
    {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        if entry.depth() == 0 {
            continue;
        }
        let is_dir = entry.file_type().is_dir();
        if want_dirs != is_dir {
            continue;
        }
        let rel = entry.path().strip_prefix(root_path).unwrap_or(entry.path());
        let rel_str = path_to_slash(rel);
        let name = entry.file_name().to_string_lossy().to_string();
        let without_prefix = normalized.strip_prefix("**/");
        let hit = glob_match(normalized, &rel_str)
            || without_prefix.is_some_and(|pattern| glob_match(pattern, &rel_str))
            || (basename_only && glob_match(normalized, &name));
        if hit {
            let display = path_to_slash(entry.path());
            matches.push(if is_dir {
                format!("{}/", display)
            } else {
                display
            });
            if matches.len() >= MAX_RESULTS {
                break;
            }
        }
    }

    matches.sort();
    if matches.is_empty() {
        Ok(format!("No files matched '{}' in {}", pattern, root))
    } else {
        Ok(format!(
            "{} match(es):\n{}",
            matches.len(),
            matches.join("\n")
        ))
    }
}

fn is_skipped(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(|n| SKIP_DIRS.contains(&n))
        .unwrap_or(false)
}

fn path_to_slash(path: &Path) -> String {
    path.components()
        .map(|c| c.as_os_str().to_string_lossy().to_string())
        .collect::<Vec<_>>()
        .join("/")
}

#[allow(dead_code)]
fn _unused(_: PathBuf) {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn finds_nested_rust_files() {
        let dir = TempDir::new().unwrap();
        fs::create_dir(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/main.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("root.rs"), "fn main() {}").unwrap();
        fs::write(dir.path().join("README.md"), "hi").unwrap();
        let out = glob_files("**/*.rs", dir.path().to_str().unwrap()).unwrap();
        assert!(out.contains("main.rs"));
        assert!(out.contains("root.rs"));
        assert!(!out.contains("README.md"));
    }

    #[test]
    fn basename_patterns_match() {
        let dir = TempDir::new().unwrap();
        fs::create_dir(dir.path().join("a")).unwrap();
        fs::write(dir.path().join("a/x.txt"), "").unwrap();
        let out = glob_files("*.txt", dir.path().to_str().unwrap()).unwrap();
        assert!(out.contains("x.txt"));
    }
}
