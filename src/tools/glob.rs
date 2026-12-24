use std::path::Path;

use walkdir::WalkDir;

use crate::permissions::glob_match;
use crate::tools::is_skipped;

const MAX_RESULTS: usize = 2000;

/// Find files/directories matching a glob pattern (`*`, `?`, `**`).
/// Patterns without a slash match against both the file name and relative path.
pub fn glob_files(pattern: &str, path: &str) -> Result<String, String> {
    let pattern = pattern.trim();
    if pattern.is_empty() {
        return Err("pattern is required".into());
    }
    let root = if path.trim().is_empty() { "." } else { path };
    let root_path = Path::new(root);
    if !root_path.exists() {
        return Err(format!("path does not exist: {root}"));
    }
    let norm = pattern.trim_start_matches("./");
    let (want_dirs, norm) = (norm.ends_with('/'), norm.trim_end_matches('/'));
    let (basename_only, no_prefix) = (!norm.contains('/'), norm.strip_prefix("**/"));
    let to_slash = |p: &Path| {
        let cs = p
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned());
        cs.collect::<Vec<_>>().join("/")
    };
    let mut matches = Vec::new();
    let walk = WalkDir::new(root_path).follow_links(false).into_iter();
    for entry in walk.filter_entry(|e| !is_skipped(e.path())).flatten() {
        let is_dir = entry.file_type().is_dir();
        if entry.depth() == 0 || want_dirs != is_dir {
            continue;
        }
        let rel = to_slash(entry.path().strip_prefix(root_path).unwrap_or(entry.path()));
        let name = entry.file_name().to_string_lossy();
        let hit = glob_match(norm, &rel)
            || no_prefix.is_some_and(|p| glob_match(p, &rel))
            || (basename_only && glob_match(norm, &name));
        if hit {
            let d = to_slash(entry.path());
            matches.push(if is_dir { format!("{d}/") } else { d });
            if matches.len() >= MAX_RESULTS {
                break;
            }
        }
    }
    matches.sort();
    if matches.is_empty() {
        Ok(format!("No files matched '{pattern}' in {root}"))
    } else {
        Ok(format!(
            "{} match(es):\n{}",
            matches.len(),
            matches.join("\n")
        ))
    }
}
