use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct SkillInfo {
    pub id: String,
    pub description: String,
    pub path: PathBuf,
}

/// Directories searched for `SKILL.md` files, in priority order.
pub fn search_dirs(project_root: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![
        project_root.join(".termx/skills"),
        project_root.join(".agents/skills"),
    ];
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join(".config/termx/skills"));
    }
    dirs
}

pub fn list(project_root: &Path) -> Vec<SkillInfo> {
    let (mut skills, mut seen) = (Vec::new(), HashSet::new());
    for dir in search_dirs(project_root) {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        paths.sort();
        for e in paths {
            let (id, path) = if e.is_dir() {
                let n = e.file_name().map(|n| n.to_string_lossy().into_owned());
                (n.unwrap_or_default(), e.join("SKILL.md"))
            } else if e.extension().and_then(|x| x.to_str()) == Some("md") {
                let n = e.file_stem().map(|n| n.to_string_lossy().into_owned());
                (n.unwrap_or_default(), e)
            } else {
                continue;
            };
            let Ok(m) = fs::symlink_metadata(&path) else {
                continue;
            };
            let bad = !m.is_file() || m.file_type().is_symlink() || m.len() > 200_000;
            if bad || !seen.insert(id.clone()) {
                continue;
            }
            let raw = fs::read_to_string(&path).ok();
            let description = raw.map(|t| frontmatter_description(&t)).unwrap_or_default();
            skills.push(SkillInfo {
                id,
                description,
                path,
            });
        }
    }
    skills
}

pub fn load(project_root: &Path, id: &str) -> Result<String, String> {
    let id = id.trim();
    let ch_ok = |c: char| c.is_ascii_alphanumeric() || "-_.".contains(c);
    if id.is_empty() || id.contains("..") || !id.chars().all(ch_ok) {
        return Err("invalid skill id".into());
    }
    for dir in search_dirs(project_root) {
        for cand in [dir.join(id).join("SKILL.md"), dir.join(format!("{id}.md"))] {
            if cand.is_file() {
                let p = cand.display();
                let txt =
                    fs::read_to_string(&cand).map_err(|e| format!("failed to read {p}: {e}"))?;
                let body = strip_frontmatter(&txt);
                return Ok(format!("Skill '{id}' from {p}\n\n{}", body.trim()));
            }
        }
    }
    let avail: Vec<_> = list(project_root).into_iter().map(|s| s.id).collect();
    if avail.is_empty() {
        Err(format!("skill '{id}' not found (no skills available)"))
    } else {
        let joined = avail.join(", ");
        Err(format!("skill '{id}' not found; available: {joined}"))
    }
}

pub fn strip_frontmatter(text: &str) -> String {
    let rest = text.strip_prefix("---");
    let body = rest.and_then(|r| r.find("\n---").map(|e| r[e + 4..].trim_start_matches('\n')));
    body.unwrap_or(text).to_string()
}

fn frontmatter_description(text: &str) -> String {
    let mut in_front = false;
    for line in text.lines() {
        if line.trim() == "---" {
            if in_front {
                break;
            }
            in_front = true;
        } else if in_front && let Some(v) = line.strip_prefix("description:") {
            return v.trim().trim_matches(['"', '\'']).into();
        }
    }
    let body = strip_frontmatter(text);
    let line = body
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'));
    line.unwrap_or("").chars().take(120).collect()
}
