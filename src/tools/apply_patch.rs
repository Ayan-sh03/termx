use std::fs;
use std::path::Path;

/// Apply an OpenAI/Codex-style patch:
///
/// ```text
/// *** Begin Patch
/// *** Add File: a.txt
/// +hello
/// *** Update File: b.txt
/// @@
/// -old
/// +new
/// *** Delete File: c.txt
/// *** End Patch
/// ```
pub fn apply_patch(patch: &str) -> Result<String, String> {
    let mut lines = patch.lines().peekable();
    let mut summary: Vec<String> = Vec::new();
    let mut saw_action = false;

    while let Some(line) = lines.next() {
        let line = line.trim_end();
        if line.is_empty()
            || line == "*** Begin Patch"
            || line == "*** End Patch"
            || line.starts_with("*** Begin Patch")
        {
            continue;
        }
        if let Some(path) = line.strip_prefix("*** Add File:") {
            saw_action = true;
            let path = path.trim();
            let content = collect_added(&mut lines)?;
            if let Some(parent) = Path::new(path).parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
            }
            fs::write(path, content).map_err(|e| format!("failed to write '{}': {}", path, e))?;
            summary.push(format!("added {}", path));
        } else if let Some(path) = line.strip_prefix("*** Delete File:") {
            saw_action = true;
            let path = path.trim();
            fs::remove_file(path).map_err(|e| format!("failed to delete '{}': {}", path, e))?;
            summary.push(format!("deleted {}", path));
        } else if let Some(path) = line.strip_prefix("*** Update File:") {
            saw_action = true;
            let path = path.trim();
            let hunks = collect_hunks(&mut lines)?;
            let original = fs::read_to_string(path)
                .map_err(|e| format!("failed to read '{}': {}", path, e))?;
            let mut updated = original.clone();
            for (old, new) in &hunks {
                if old.is_empty() {
                    return Err(format!(
                        "patch for '{}' has a hunk with no removed lines; include context lines",
                        path
                    ));
                }
                if !updated.contains(old) {
                    return Err(format!(
                        "patch context not found in '{}'. Re-read the file and regenerate the patch.\nMissing hunk:\n{}",
                        path, old
                    ));
                }
                updated = updated.replacen(old, new, 1);
            }
            fs::write(path, updated).map_err(|e| format!("failed to write '{}': {}", path, e))?;
            summary.push(format!("updated {} ({} hunk(s))", path, hunks.len()));
        } else if line.starts_with("*** Move to:") {
            return Err("*** Move to is not supported; use Delete File + Add File".to_string());
        } else {
            return Err(format!("unexpected patch line: '{}'", line));
        }
    }

    if !saw_action {
        return Err("patch contained no Add/Update/Delete actions".to_string());
    }
    Ok(format!("Applied patch:\n- {}", summary.join("\n- ")))
}

/// Paths touched by a patch (used for read-before-write checks and snapshots).
pub fn affected_paths(patch: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in patch.lines() {
        for prefix in ["*** Add File:", "*** Update File:", "*** Delete File:"] {
            if let Some(path) = line.trim_start().strip_prefix(prefix) {
                let path = path.trim();
                if !path.is_empty() && !paths.iter().any(|p| p == path) {
                    paths.push(path.to_string());
                }
            }
        }
    }
    paths
}

fn collect_added(lines: &mut std::iter::Peekable<std::str::Lines<'_>>) -> Result<String, String> {
    let mut content = String::new();
    while let Some(next) = lines.peek() {
        if next.trim_end().starts_with("*** ") {
            break;
        }
        let line = lines.next().unwrap();
        let line = line.trim_end();
        if let Some(rest) = line.strip_prefix('+') {
            content.push_str(rest);
        } else if line.is_empty() {
            // keep blank lines
        } else {
            return Err(format!(
                "added file content must start with '+': '{}'",
                line
            ));
        }
        content.push('\n');
    }
    Ok(content)
}

fn collect_hunks(
    lines: &mut std::iter::Peekable<std::str::Lines<'_>>,
) -> Result<Vec<(String, String)>, String> {
    let mut hunks: Vec<(String, String)> = Vec::new();
    let mut old = String::new();
    let mut new = String::new();
    let mut in_hunk = false;

    while let Some(next) = lines.peek() {
        if next.trim_end().starts_with("*** ") {
            break;
        }
        let line = lines.next().unwrap();
        let line = line.trim_end();
        if line.starts_with("@@") {
            if in_hunk && (!old.is_empty() || !new.is_empty()) {
                hunks.push((std::mem::take(&mut old), std::mem::take(&mut new)));
            }
            in_hunk = true;
            continue;
        }
        if line == "\\ No newline at end of file" {
            continue;
        }
        in_hunk = true;
        if let Some(rest) = line.strip_prefix('-') {
            old.push_str(rest);
            old.push('\n');
        } else if let Some(rest) = line.strip_prefix('+') {
            new.push_str(rest);
            new.push('\n');
        } else if let Some(rest) = line.strip_prefix(' ') {
            old.push_str(rest);
            old.push('\n');
            new.push_str(rest);
            new.push('\n');
        } else if line.is_empty() {
            old.push('\n');
            new.push('\n');
        } else {
            return Err(format!("unexpected patch line: '{}'", line));
        }
    }
    if in_hunk && (!old.is_empty() || !new.is_empty()) {
        hunks.push((old, new));
    }
    if hunks.is_empty() {
        return Err("update hunk contained no changes".to_string());
    }
    Ok(hunks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn add_update_delete() {
        let dir = TempDir::new().unwrap();
        let a = dir.path().join("a.txt");
        let b = dir.path().join("b.txt");
        fs::write(&b, "old line\nkeep\n").unwrap();

        let patch = format!(
            "*** Begin Patch\n*** Add File: {}\n+hello\n+world\n*** Update File: {}\n@@\n-old line\n+new line\n*** End Patch",
            a.display(),
            b.display()
        );
        apply_patch(&patch).unwrap();
        assert_eq!(fs::read_to_string(&a).unwrap(), "hello\nworld\n");
        assert_eq!(fs::read_to_string(&b).unwrap(), "new line\nkeep\n");

        let delete = format!(
            "*** Begin Patch\n*** Delete File: {}\n*** End Patch",
            a.display()
        );
        apply_patch(&delete).unwrap();
        assert!(!a.exists());
    }

    #[test]
    fn multiple_hunks_and_affected_paths() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("multi.txt");
        fs::write(&file, "one\ntwo\nthree\n").unwrap();
        let patch = format!(
            "*** Begin Patch\n*** Update File: {}\n@@\n-one\n+ONE\n@@\n-three\n+THREE\n*** End Patch",
            file.display()
        );
        assert_eq!(affected_paths(&patch), vec![file.display().to_string()]);
        apply_patch(&patch).unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "ONE\ntwo\nTHREE\n");
    }

    #[test]
    fn missing_context_errors() {
        let dir = TempDir::new().unwrap();
        let b = dir.path().join("b.txt");
        fs::write(&b, "nothing here\n").unwrap();
        let patch = format!(
            "*** Begin Patch\n*** Update File: {}\n@@\n-missing\n+new\n*** End Patch",
            b.display()
        );
        assert!(apply_patch(&patch).is_err());
    }
}
