use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use crate::permissions::PermissionMode;

#[derive(Clone, Debug)]
pub struct CustomAgent {
    pub name: String,
    pub description: String,
    pub system_prompt: String,
    pub permission: Option<PermissionMode>,
    pub tools: Option<Vec<String>>,
    pub profile: Option<String>,
    pub model: Option<String>,
    pub path: PathBuf,
}

/// Directories searched for custom agent markdown files.
pub fn search_dirs(project_root: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![project_root.join(".termx").join("agents")];
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(
            PathBuf::from(home)
                .join(".config")
                .join("termx")
                .join("agents"),
        );
    }
    dirs
}

pub fn list(project_root: &Path) -> Vec<CustomAgent> {
    let mut agents = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for dir in search_dirs(project_root) {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        entries.sort();
        for path in entries {
            if path.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let Some(name) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if !valid_name(name) || !seen.insert(name.to_string()) {
                continue;
            }
            if let Ok(agent) = load_file(&path, name) {
                agents.push(agent);
            }
        }
    }
    agents
}

pub fn load(project_root: &Path, name: &str) -> Result<CustomAgent, String> {
    if !valid_name(name) {
        return Err(format!("invalid agent name '{}'", name));
    }
    for dir in search_dirs(project_root) {
        let path = dir.join(format!("{}.md", name));
        if path.is_file() {
            return load_file(&path, name);
        }
    }
    let available = list(project_root)
        .into_iter()
        .map(|a| a.name)
        .collect::<Vec<_>>();
    if available.is_empty() {
        Err(format!(
            "unknown subagent '{}' (no custom agents found)",
            name
        ))
    } else {
        Err(format!(
            "unknown subagent '{}'; custom agents: {}",
            name,
            available.join(", ")
        ))
    }
}

fn load_file(path: &Path, name: &str) -> Result<CustomAgent, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("failed to stat {}: {}", path.display(), e))?;
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 200_000 {
        return Err(format!(
            "agent file is not a regular, reasonably sized file: {}",
            path.display()
        ));
    }
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {}", path.display(), e))?;
    let (meta, body) = parse_frontmatter(&text);
    let description = meta
        .get("description")
        .cloned()
        .unwrap_or_else(|| first_line(&body));
    let permission = meta
        .get("permission")
        .or_else(|| meta.get("permission-mode"))
        .or_else(|| meta.get("mode"))
        .and_then(|value| PermissionMode::parse(value));
    let tools = meta.get("tools").map(|value| {
        value
            .split([',', ' '])
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && s != "*")
            .collect::<Vec<_>>()
    });
    let tools = tools.filter(|list| !list.is_empty());
    let profile = meta
        .get("profile")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let model = meta
        .get("model")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    if body.trim().is_empty() {
        return Err(format!("agent '{}' has an empty system prompt", name));
    }
    Ok(CustomAgent {
        name: name.to_string(),
        description,
        system_prompt: body.trim().to_string(),
        permission,
        tools,
        profile,
        model,
        path: path.to_path_buf(),
    })
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && !name.contains("..")
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

fn first_line(body: &str) -> String {
    body.lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'))
        .unwrap_or("custom agent")
        .chars()
        .take(120)
        .collect()
}

fn parse_frontmatter(text: &str) -> (HashMap<String, String>, String) {
    let mut meta = HashMap::new();
    let trimmed = text.trim_start();
    if let Some(rest) = trimmed.strip_prefix("---")
        && let Some(end) = rest.find("\n---")
    {
        let header = &rest[..end];
        for line in header.lines() {
            if let Some((key, value)) = line.split_once(':') {
                meta.insert(
                    key.trim().to_lowercase(),
                    value
                        .trim()
                        .trim_matches('"')
                        .trim_matches('\'')
                        .to_string(),
                );
            }
        }
        let body = rest[end + 4..].trim_start_matches('\n').to_string();
        return (meta, body);
    }
    (meta, text.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn loads_custom_agent() {
        let dir = TempDir::new().unwrap();
        let agents = dir.path().join(".termx").join("agents");
        fs::create_dir_all(&agents).unwrap();
        fs::write(
            agents.join("reviewer.md"),
            "---\ndescription: Review code\npermission-mode: readonly\ntools: read_file, grep\nprofile: oracle\nmodel: claude-sonnet-4-5\n---\n\nYou review code.\n",
        )
        .unwrap();
        let list = list(dir.path());
        assert_eq!(list.len(), 1);
        let agent = load(dir.path(), "reviewer").unwrap();
        assert_eq!(agent.description, "Review code");
        assert_eq!(agent.permission, Some(PermissionMode::ReadOnly));
        assert_eq!(
            agent.tools,
            Some(vec!["read_file".to_string(), "grep".to_string()])
        );
        assert_eq!(agent.profile.as_deref(), Some("oracle"));
        assert_eq!(agent.model.as_deref(), Some("claude-sonnet-4-5"));
        assert!(agent.system_prompt.contains("You review code."));
    }

    #[test]
    fn empty_profile_and_model_become_none() {
        let dir = TempDir::new().unwrap();
        let agents = dir.path().join(".termx").join("agents");
        fs::create_dir_all(&agents).unwrap();
        fs::write(
            agents.join("helper.md"),
            "---\ndescription: Helper\nprofile: \"\"\nmodel:   \n---\n\nYou help.\n",
        )
        .unwrap();
        let agent = load(dir.path(), "helper").unwrap();
        assert_eq!(agent.profile, None);
        assert_eq!(agent.model, None);
    }

    #[test]
    fn rejects_traversal_names() {
        let dir = TempDir::new().unwrap();
        assert!(load(dir.path(), "../x").is_err());
    }
}
