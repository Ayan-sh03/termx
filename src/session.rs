use std::collections::HashSet;
use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::Utc;

use crate::types::Message;
pub use crate::types::Session;

/// Ensure every assistant tool_call has a corresponding tool message.
///
/// Runs after an interrupted turn (Ctrl+C, crash, resume) so the next request
/// always has a valid message sequence.
pub fn repair_tool_calls(session: &mut Session) {
    let mut out: Vec<Message> = Vec::with_capacity(session.messages.len());
    let mut iter = std::mem::take(&mut session.messages).into_iter().peekable();

    while let Some(message) = iter.next() {
        let expected: Vec<String> = message
            .tool_calls
            .as_ref()
            .map(|calls| calls.iter().map(|c| c.id.clone()).collect())
            .unwrap_or_default();
        out.push(message);

        if expected.is_empty() {
            continue;
        }

        let mut seen: HashSet<String> = HashSet::new();
        while let Some(next) = iter.peek() {
            if next.role != "tool" {
                break;
            }
            let next = iter.next().unwrap();
            if let Some(id) = &next.tool_call_id {
                seen.insert(id.clone());
            }
            out.push(next);
        }
        for id in expected {
            if !seen.contains(&id) {
                out.push(Message::tool_result(
                    id,
                    "[interrupted: no result was recorded for this tool call]",
                ));
            }
        }
    }
    session.messages = out;
}

/// Root directory for all termx state (sessions, snapshots, logs).
pub fn home_dir() -> PathBuf {
    env::var("TERMX_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| crate::config::project_root().join(".termx"))
}

/// Lightweight session description used by `--list-sessions` and `/sessions`.
#[derive(Clone, Debug)]
pub struct SessionMeta {
    pub id: String,
    pub title: String,
    pub model: String,
    pub cwd: String,
    pub messages: usize,
    pub updated_at: chrono::DateTime<Utc>,
    pub parent_id: Option<String>,
}

impl Session {
    pub fn new(title: Option<&str>, model: Option<&str>) -> Session {
        let cwd = env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| ".".to_string());
        Session::new_with_cwd(title, model, cwd)
    }

    /// Append one message. The first user message becomes an automatic title.
    pub fn add_message(&mut self, msg: Message) {
        if self.title.is_none()
            && msg.role == "user"
            && let Some(content) = &msg.content
        {
            let title: String = content
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .chars()
                .take(60)
                .collect();
            if !title.is_empty() {
                self.title = Some(title);
            }
        }
        self.messages.push(msg);
        self.updated_at = Utc::now();
    }

    pub fn replace_messages(&mut self, messages: Vec<Message>) {
        self.messages = messages;
        self.updated_at = Utc::now();
    }

    pub fn set_title(&mut self, title: Option<&str>) {
        self.title = title.map(|s| s.to_string());
        self.updated_at = Utc::now();
    }

    pub fn set_model(&mut self, model: Option<&str>) {
        self.model = model.map(|s| s.to_string());
        self.updated_at = Utc::now();
    }

    /// Persist to the default project session store.
    pub fn save_session(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        SessionStore::new().save(self)?;
        Ok(())
    }

    pub fn message_chars(&self) -> usize {
        self.messages
            .iter()
            .map(|m| {
                m.content.as_deref().map(str::len).unwrap_or(0)
                    + m.tool_calls
                        .as_ref()
                        .map(|calls| {
                            calls
                                .iter()
                                .map(|c| c.function.name.len() + c.function.arguments.len())
                                .sum::<usize>()
                        })
                        .unwrap_or(0)
            })
            .sum()
    }

    /// Render the session as a Markdown transcript.
    pub fn markdown(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "# {}\n\n- Session: `{}`\n- Model: `{}`\n- Created: {}\n- Updated: {}\n\n",
            self.title.as_deref().unwrap_or("Untitled session"),
            self.id,
            self.model.as_deref().unwrap_or("default"),
            self.created_at.to_rfc3339(),
            self.updated_at.to_rfc3339(),
        ));
        if let Some(summary) = &self.summary {
            out.push_str(&format!("## Summary\n\n{}\n\n", summary));
        }
        for msg in &self.messages {
            if msg.role == "system" {
                continue;
            }
            out.push_str(&format!("## {}\n\n", capitalize(&msg.role)));
            if let Some(content) = &msg.content
                && !content.trim().is_empty()
            {
                out.push_str(content);
                out.push_str("\n\n");
            }
            if let Some(calls) = &msg.tool_calls {
                for call in calls {
                    out.push_str(&format!(
                        "**tool call** `{}`\n\n```json\n{}\n```\n\n",
                        call.function.name, call.function.arguments
                    ));
                }
            }
        }
        out
    }

    pub fn export_markdown(&self, path: &Path) -> Result<()> {
        let markdown = self.markdown();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, markdown)
            .with_context(|| format!("failed to write transcript to {}", path.display()))?;
        Ok(())
    }
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

/// Filesystem-backed session store. Layout: `<home>/sessions/<id>.json`.
fn safe_session_id(id: &str) -> bool {
    !id.is_empty()
        && !id.contains('/')
        && !id.contains('\\')
        && !id.contains("..")
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

#[derive(Clone, Debug)]
pub struct SessionStore {
    dir: PathBuf,
}

impl Default for SessionStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SessionStore {
    pub fn new() -> Self {
        Self {
            dir: home_dir().join("sessions"),
        }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn ensure_dir(&self) -> Result<()> {
        fs::create_dir_all(&self.dir)
            .with_context(|| format!("failed to create {}", self.dir.display()))
    }

    pub fn save(&self, session: &mut Session) -> Result<PathBuf> {
        if !safe_session_id(&session.id) {
            anyhow::bail!("refusing to save session with invalid id '{}'", session.id);
        }
        self.ensure_dir()?;
        session.updated_at = Utc::now();
        let path = self.dir.join(format!("{}.json", session.id));
        let tmp = self.dir.join(format!("{}.json.tmp", session.id));
        let data = serde_json::to_vec_pretty(session)?;
        let mut options = fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options
            .open(&tmp)
            .with_context(|| format!("failed to write {}", tmp.display()))?;
        file.write_all(&data)
            .with_context(|| format!("failed to write {}", tmp.display()))?;
        drop(file);
        fs::rename(&tmp, &path).with_context(|| format!("failed to commit {}", path.display()))?;
        Ok(path)
    }

    pub fn load(&self, needle: &str) -> Result<Session> {
        let needle = needle.trim();
        if needle.is_empty() {
            anyhow::bail!("empty session id");
        }
        if !safe_session_id(needle) {
            anyhow::bail!("invalid session id '{}'", needle);
        }
        // Exact id first.
        let exact = self.dir.join(format!("{}.json", needle));
        if exact.exists() {
            return Self::read(&exact);
        }
        // Then unique prefix, newest first.
        let mut matches: Vec<PathBuf> = self
            .list_paths()
            .into_iter()
            .filter(|p| {
                p.file_stem()
                    .and_then(|s| s.to_str())
                    .map(|s| s.starts_with(needle))
                    .unwrap_or(false)
            })
            .collect();
        match matches.len() {
            0 => {
                // Legacy location used by older termx versions.
                let legacy = crate::config::project_root()
                    .join("sessions")
                    .join(format!("{}.json", needle));
                if legacy.exists() {
                    return Self::read(&legacy);
                }
                anyhow::bail!("session '{}' not found", needle)
            }
            1 => {
                let path = matches.remove(0);
                Self::read(&path)
            }
            _ => {
                matches.sort();
                anyhow::bail!(
                    "session id '{}' is ambiguous (matches {}); use more characters",
                    needle,
                    matches.len()
                )
            }
        }
    }

    pub fn load_latest(&self) -> Result<Session> {
        let latest = self
            .latest()
            .ok_or_else(|| anyhow::anyhow!("no saved sessions found"))?;
        self.load(&latest.id)
    }

    fn read(path: &Path) -> Result<Session> {
        let data = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        let session: Session = serde_json::from_slice(&data)
            .with_context(|| format!("invalid session file {}", path.display()))?;
        if !safe_session_id(&session.id) {
            anyhow::bail!("session file {} has an invalid id", path.display());
        }
        Ok(session)
    }

    fn list_paths(&self) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        let mut seen = HashSet::new();
        let legacy = crate::config::project_root().join("sessions");
        let dirs = if legacy == self.dir {
            vec![self.dir.clone()]
        } else {
            vec![self.dir.clone(), legacy]
        };
        for dir in dirs {
            if let Ok(entries) = fs::read_dir(&dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) != Some("json") {
                        continue;
                    }
                    let key = path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_default();
                    if seen.insert(key) {
                        paths.push(path);
                    }
                }
            }
        }
        paths
    }

    pub fn list(&self) -> Vec<SessionMeta> {
        let mut metas: Vec<SessionMeta> = self
            .list_paths()
            .into_iter()
            .filter_map(|path| {
                let session = Self::read(&path).ok()?;
                Some(SessionMeta {
                    id: session.id,
                    title: session
                        .title
                        .unwrap_or_else(|| "Untitled session".to_string()),
                    model: session.model.unwrap_or_else(|| "default".to_string()),
                    cwd: session.cwd,
                    messages: session.messages.len(),
                    updated_at: session.updated_at,
                    parent_id: session.parent_id,
                })
            })
            .collect();
        metas.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        metas
    }

    pub fn latest(&self) -> Option<SessionMeta> {
        self.list()
            .into_iter()
            .find(|meta| meta.parent_id.is_none())
    }

    pub fn delete(&self, id: &str) -> bool {
        if !safe_session_id(id) {
            return false;
        }
        let path = self.dir.join(format!("{}.json", id));
        let legacy = crate::config::project_root()
            .join("sessions")
            .join(format!("{}.json", id));
        fs::remove_file(path).is_ok() || fs::remove_file(legacy).is_ok()
    }
}
