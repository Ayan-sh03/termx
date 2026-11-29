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
        project_root.join(".termx").join("skills"),
        project_root.join(".agents").join("skills"),
    ];
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(
            PathBuf::from(home)
                .join(".config")
                .join("termx")
                .join("skills"),
        );
    }
    dirs
}

pub fn list(project_root: &Path) -> Vec<SkillInfo> {
    let mut skills = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for dir in search_dirs(project_root) {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        entries.sort();
        for entry in entries {
            let (id, path) = if entry.is_dir() {
                let path = entry.join("SKILL.md");
                let id = entry
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                (id, path)
            } else if entry.extension().and_then(|e| e.to_str()) == Some("md") {
                let id = entry
                    .file_stem()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                (id, entry.clone())
            } else {
                continue;
            };
            let Ok(meta) = fs::symlink_metadata(&path) else {
                continue;
            };
            if !meta.is_file()
                || meta.file_type().is_symlink()
                || meta.len() > 200_000
                || !seen.insert(id.clone())
            {
                continue;
            }
            let description = fs::read_to_string(&path)
                .ok()
                .map(|text| frontmatter_description(&text))
                .unwrap_or_default();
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
    if id.is_empty()
        || !id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
        || id.contains("..")
    {
        return Err("invalid skill id".to_string());
    }
    for dir in search_dirs(project_root) {
        for candidate in [
            dir.join(id).join("SKILL.md"),
            dir.join(format!("{}.md", id)),
        ] {
            if candidate.is_file() {
                let text = fs::read_to_string(&candidate)
                    .map_err(|e| format!("failed to read {}: {}", candidate.display(), e))?;
                let body = strip_frontmatter(&text);
                return Ok(format!(
                    "Skill '{}' from {}\n\n{}",
                    id,
                    candidate.display(),
                    body.trim()
                ));
            }
        }
    }
    let available = list(project_root)
        .into_iter()
        .map(|s| s.id)
        .collect::<Vec<_>>();
    if available.is_empty() {
        Err(format!("skill '{}' not found (no skills available)", id))
    } else {
        Err(format!(
            "skill '{}' not found; available: {}",
            id,
            available.join(", ")
        ))
    }
}

pub fn strip_frontmatter(text: &str) -> String {
    if let Some(rest) = text.strip_prefix("---")
        && let Some(end) = rest.find("\n---")
    {
        return rest[end + 4..].trim_start_matches('\n').to_string();
    }
    text.to_string()
}

fn frontmatter_description(text: &str) -> String {
    let mut in_front = false;
    for line in text.lines() {
        if line.trim() == "---" {
            if in_front {
                break;
            }
            in_front = true;
            continue;
        }
        if in_front && let Some(value) = line.strip_prefix("description:") {
            return value
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .to_string();
        }
    }
    // Fall back to the first heading/line of the body.
    strip_frontmatter(text)
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .unwrap_or("")
        .chars()
        .take(120)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn loads_skill_and_description() {
        let dir = TempDir::new().unwrap();
        let skill_dir = dir.path().join(".termx").join("skills").join("review");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: review\ndescription: Review code carefully\n---\n\nDo the review.\n",
        )
        .unwrap();
        let list = list(dir.path());
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].description, "Review code carefully");
        let body = load(dir.path(), "review").unwrap();
        assert!(body.contains("Do the review."));
        assert!(!body.contains("description:"));
    }

    #[test]
    fn rejects_traversal() {
        let dir = TempDir::new().unwrap();
        assert!(load(dir.path(), "../secret").is_err());
    }
}
