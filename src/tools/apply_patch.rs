use std::fs;
use std::iter::Peekable;
use std::path::Path;
use std::str::Lines;

pub(crate) const PATCH_PREFIXES: &[&str] =
    &["*** Add File:", "*** Update File:", "*** Delete File:"];

/// Apply an OpenAI/Codex-style patch (`Begin Patch` / `Add`/`Update`/`Delete File`).
pub fn apply_patch(patch: &str) -> Result<String, String> {
    let (mut lines, mut summary) = (patch.lines().peekable(), Vec::new());
    while let Some(raw) = lines.next() {
        let line = raw.trim_end();
        if line.is_empty() || line == "*** End Patch" || line.starts_with("*** Begin Patch") {
            continue;
        }
        if let Some(path) = line.strip_prefix("*** Add File:").map(str::trim) {
            let content = collect_added(&mut lines)?;
            if let Some(p) = Path::new(path)
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
            {
                let err = |e| format!("failed to create {}: {e}", p.display());
                fs::create_dir_all(p).map_err(err)?;
            }
            fs::write(path, content).map_err(|e| format!("failed to write '{path}': {e}"))?;
            summary.push(format!("added {path}"));
        } else if let Some(path) = line.strip_prefix("*** Delete File:").map(str::trim) {
            fs::remove_file(path).map_err(|e| format!("failed to delete '{path}': {e}"))?;
            summary.push(format!("deleted {path}"));
        } else if let Some(path) = line.strip_prefix("*** Update File:").map(str::trim) {
            let hunks = collect_hunks(&mut lines)?;
            let mut txt =
                fs::read_to_string(path).map_err(|e| format!("failed to read '{path}': {e}"))?;
            for (old, new) in &hunks {
                if old.is_empty() {
                    let m = "has a hunk with no removed lines; include context lines";
                    return Err(format!("patch for '{path}' {m}"));
                }
                if !txt.contains(old) {
                    let m = "Re-read the file and regenerate the patch.";
                    return Err(format!(
                        "patch context not found in '{path}'. {m}\nMissing hunk:\n{old}"
                    ));
                }
                txt = txt.replacen(old, new, 1);
            }
            fs::write(path, txt).map_err(|e| format!("failed to write '{path}': {e}"))?;
            summary.push(format!("updated {path} ({} hunk(s))", hunks.len()));
        } else if line.starts_with("*** Move to:") {
            return Err("*** Move to is not supported; use Delete File + Add File".into());
        } else {
            return Err(format!("unexpected patch line: '{line}'"));
        }
    }
    if summary.is_empty() {
        return Err("patch contained no Add/Update/Delete actions".into());
    }
    Ok(format!("Applied patch:\n- {}", summary.join("\n- ")))
}

/// Paths touched by a patch (used for read-before-write checks and snapshots).
pub fn affected_paths(patch: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in patch.lines().map(str::trim_start) {
        let hit = PATCH_PREFIXES.iter().find_map(|pfx| line.strip_prefix(pfx));
        if let Some(p) = hit.map(str::trim).filter(|p| !p.is_empty())
            && !paths.iter().any(|e| e == p)
        {
            paths.push(p.to_string());
        }
    }
    paths
}

fn collect_added(lines: &mut Peekable<Lines<'_>>) -> Result<String, String> {
    let mut content = String::new();
    while lines
        .peek()
        .is_some_and(|n| !n.trim_end().starts_with("*** "))
    {
        let line = lines.next().unwrap().trim_end();
        if let Some(rest) = line.strip_prefix('+') {
            content.push_str(rest);
        } else if !line.is_empty() {
            return Err(format!("added file content must start with '+': '{line}'"));
        }
        content.push('\n');
    }
    Ok(content)
}

fn collect_hunks(lines: &mut Peekable<Lines<'_>>) -> Result<Vec<(String, String)>, String> {
    let (mut hunks, mut in_hunk) = (Vec::new(), false);
    let (mut old, mut new) = (String::new(), String::new());
    while lines
        .peek()
        .is_some_and(|n| !n.trim_end().starts_with("*** "))
    {
        let line = lines.next().unwrap().trim_end();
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
        if let Some(r) = line.strip_prefix('-') {
            old.push_str(r);
            old.push('\n');
        } else if let Some(r) = line.strip_prefix('+') {
            new.push_str(r);
            new.push('\n');
        } else if let Some(r) = line.strip_prefix(' ') {
            for s in [&mut old, &mut new] {
                s.push_str(r);
                s.push('\n');
            }
        } else if line.is_empty() {
            old.push('\n');
            new.push('\n');
        } else {
            return Err(format!("unexpected patch line: '{line}'"));
        }
    }
    if in_hunk && (!old.is_empty() || !new.is_empty()) {
        hunks.push((old, new));
    }
    if hunks.is_empty() {
        return Err("update hunk contained no changes".into());
    }
    Ok(hunks)
}
