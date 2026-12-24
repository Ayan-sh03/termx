use std::collections::{HashMap, HashSet};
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
    let mut dirs = vec![project_root.join(".termx/agents")];
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join(".config/termx/agents"));
    }
    dirs
}

pub fn list(project_root: &Path) -> Vec<CustomAgent> {
    let (mut agents, mut seen) = (Vec::new(), HashSet::<String>::new());
    for dir in search_dirs(project_root) {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        let mut paths: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        paths.sort();
        for p in paths {
            if p.extension().and_then(|e| e.to_str()) != Some("md") {
                continue;
            }
            let Some(name) = p.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            if valid_name(name)
                && seen.insert(name.into())
                && let Ok(a) = load_file(&p, name)
            {
                agents.push(a);
            }
        }
    }
    agents
}

pub fn load(project_root: &Path, name: &str) -> Result<CustomAgent, String> {
    if !valid_name(name) {
        return Err(format!("invalid agent name '{name}'"));
    }
    for dir in search_dirs(project_root) {
        let path = dir.join(format!("{name}.md"));
        if path.is_file() {
            return load_file(&path, name);
        }
    }
    let avail: Vec<_> = list(project_root).into_iter().map(|a| a.name).collect();
    if avail.is_empty() {
        Err(format!(
            "unknown subagent '{name}' (no custom agents found)"
        ))
    } else {
        let joined = avail.join(", ");
        Err(format!(
            "unknown subagent '{name}'; custom agents: {joined}"
        ))
    }
}

fn load_file(path: &Path, name: &str) -> Result<CustomAgent, String> {
    let p = path.display();
    let meta = fs::symlink_metadata(path).map_err(|e| format!("failed to stat {p}: {e}"))?;
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > 200_000 {
        return Err(format!(
            "agent file is not a regular, reasonably sized file: {p}"
        ));
    }
    let text = fs::read_to_string(path).map_err(|e| format!("failed to read {p}: {e}"))?;
    let (fm, body) = parse_frontmatter(&text);
    let body = body.trim();
    if body.is_empty() {
        return Err(format!("agent '{name}' has an empty system prompt"));
    }
    let ne = |k: &str| {
        fm.get(k)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let tools = fm
        .get("tools")
        .map(|v| {
            let parts = v.split([',', ' ']).map(str::trim);
            parts
                .filter(|s| !s.is_empty() && *s != "*")
                .map(String::from)
                .collect::<Vec<_>>()
        })
        .filter(|l| !l.is_empty());
    let perm_keys = ["permission", "permission-mode", "mode"];
    let permission = perm_keys
        .iter()
        .find_map(|k| fm.get(*k))
        .and_then(|v| PermissionMode::parse(v));
    let description = fm
        .get("description")
        .cloned()
        .unwrap_or_else(|| first_line(body));
    Ok(CustomAgent {
        name: name.into(),
        description,
        system_prompt: body.into(),
        permission,
        tools,
        profile: ne("profile"),
        model: ne("model"),
        path: path.to_path_buf(),
    })
}

fn valid_name(name: &str) -> bool {
    let ok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_');
    !name.is_empty() && !name.contains("..") && name.chars().all(ok)
}

fn first_line(body: &str) -> String {
    let line = body
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty() && !l.starts_with('#'));
    line.unwrap_or("custom agent").chars().take(120).collect()
}

fn parse_frontmatter(text: &str) -> (HashMap<String, String>, String) {
    let mut meta = HashMap::new();
    let Some(rest) = text.trim_start().strip_prefix("---") else {
        return (meta, text.into());
    };
    let Some(end) = rest.find("\n---") else {
        return (meta, text.into());
    };
    for (k, v) in rest[..end].lines().filter_map(|l| l.split_once(':')) {
        let val = v.trim().trim_matches(['"', '\'']).into();
        meta.insert(k.trim().to_lowercase(), val);
    }
    (meta, rest[end + 4..].trim_start_matches('\n').into())
}
