use crate::config::project_root;
pub use crate::types::Session;
use crate::types::{Message, ToolCall};
use anyhow::{Context, Result, bail, ensure};
use chrono::Utc;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::{env, fmt::Write as _, fs, io::Write as _};

/// Ensure every assistant tool_call has a corresponding tool message.
pub fn repair_tool_calls(session: &mut Session) {
    const MISS: &str = "[interrupted: no result was recorded for this tool call]";
    let mut out = Vec::with_capacity(session.messages.len());
    let mut it = std::mem::take(&mut session.messages).into_iter().peekable();
    while let Some(msg) = it.next() {
        let calls = msg.tool_calls.iter().flatten();
        let ids: Vec<_> = calls.map(|c| c.id.clone()).collect();
        out.push(msg);
        if ids.is_empty() {
            continue;
        }
        let mut seen = HashSet::new();
        while let Some(n) = it.next_if(|n| n.role == "tool") {
            seen.extend(n.tool_call_id.clone());
            out.push(n);
        }
        for id in ids.into_iter().filter(|id| !seen.contains(id)) {
            out.push(Message::tool_result(id, MISS));
        }
    }
    session.messages = out;
}
pub fn home_dir() -> PathBuf {
    env::var("TERMX_HOME").map_or_else(|_| project_root().join(".termx"), PathBuf::from)
}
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
        let cwd = env::current_dir().map_or_else(|_| ".".into(), |p| p.display().to_string());
        Session::new_with_cwd(title, model, cwd)
    }
    pub fn add_message(&mut self, msg: Message) {
        if self.title.is_none() && msg.role == "user" {
            let c = msg.content.as_deref().unwrap_or("");
            let first = c.lines().next().unwrap_or("").trim();
            let t: String = first.chars().take(60).collect();
            if !t.is_empty() {
                self.title = Some(t);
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
        self.title = title.map(Into::into);
        self.updated_at = Utc::now();
    }
    pub fn set_model(&mut self, model: Option<&str>) {
        self.model = model.map(Into::into);
        self.updated_at = Utc::now();
    }
    pub fn save_session(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        SessionStore::new().save(self)?;
        Ok(())
    }
    pub fn message_chars(&self) -> usize {
        let cl = |c: &ToolCall| c.function.name.len() + c.function.arguments.len();
        let cs = |m: &Message| m.tool_calls.iter().flatten().map(cl).sum::<usize>();
        let ml = |m: &Message| m.content.as_deref().map_or(0, str::len) + cs(m);
        self.messages.iter().map(ml).sum()
    }
    pub fn markdown(&self) -> String {
        let t = self.title.as_deref().unwrap_or("Untitled session");
        let m = self.model.as_deref().unwrap_or("default");
        let (c, u) = (self.created_at.to_rfc3339(), self.updated_at.to_rfc3339());
        let mut out = format!("# {t}\n\n- Session: `{}`\n- Model: `{m}`\n", self.id);
        let _ = write!(out, "- Created: {c}\n- Updated: {u}\n\n");
        let sum = self.summary.as_deref();
        let _ = sum.map(|s| write!(out, "## Summary\n\n{s}\n\n"));
        for msg in self.messages.iter().filter(|m| m.role != "system") {
            let mut ch = msg.role.chars();
            let h = ch.next().map(|c| c.to_uppercase().to_string());
            let _ = write!(out, "## {}{}\n\n", h.unwrap_or_default(), ch.as_str());
            let body = msg.content.as_deref().filter(|c| !c.trim().is_empty());
            let _ = body.map(|c| write!(out, "{c}\n\n"));
            for c in msg.tool_calls.iter().flatten() {
                let (n, a) = (&c.function.name, &c.function.arguments);
                let _ = write!(out, "**tool call** `{n}`\n\n```json\n{a}\n```\n\n");
            }
        }
        out
    }
    pub fn export_markdown(&self, path: &Path) -> Result<()> {
        if let Some(d) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(d)?;
        }
        let err = || format!("failed to write transcript to {}", path.display());
        fs::write(path, self.markdown()).with_context(err)
    }
}
fn safe_session_id(id: &str) -> bool {
    let ok = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_');
    !id.is_empty() && !id.contains("..") && id.bytes().all(ok)
}
fn legacy_dir() -> PathBuf {
    project_root().join("sessions")
}

#[derive(Clone, Debug)]
pub struct SessionStore(PathBuf);
impl Default for SessionStore {
    fn default() -> Self {
        Self::new()
    }
}
impl SessionStore {
    pub fn new() -> Self {
        Self(home_dir().join("sessions"))
    }
    pub fn dir(&self) -> &Path {
        &self.0
    }
    pub fn save(&self, session: &mut Session) -> Result<PathBuf> {
        let (id, d) = (&session.id, &self.0);
        let ok = safe_session_id(id);
        ensure!(ok, "refusing to save session with invalid id '{id}'");
        fs::create_dir_all(d).with_context(|| format!("failed to create {}", d.display()))?;
        session.updated_at = Utc::now();
        let path = d.join(format!("{id}.json"));
        let data = serde_json::to_vec_pretty(session)?;
        let tmp = path.with_extension("json.tmp");
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut opts, 0o600);
        let io = opts.open(&tmp).and_then(|mut f| f.write_all(&data));
        io.with_context(|| format!("failed to write {}", tmp.display()))?;
        fs::rename(&tmp, &path).with_context(|| format!("failed to commit {}", path.display()))?;
        Ok(path)
    }
    pub fn load(&self, needle: &str) -> Result<Session> {
        let id = needle.trim();
        ensure!(!id.is_empty(), "empty session id");
        ensure!(safe_session_id(id), "invalid session id '{id}'");
        let exact = self.0.join(format!("{id}.json"));
        if exact.exists() {
            return Self::read(&exact);
        }
        let ok = |p: &PathBuf| {
            p.file_stem()
                .and_then(|x| x.to_str())
                .unwrap_or("")
                .starts_with(id)
        };
        let hits: Vec<_> = self.list_paths().into_iter().filter(ok).collect();
        let (leg, n) = (legacy_dir().join(format!("{id}.json")), hits.len());
        match hits.as_slice() {
            [] if leg.exists() => Self::read(&leg),
            [] => bail!("session '{id}' not found"),
            [one] => Self::read(one),
            _ => bail!("session id '{id}' is ambiguous (matches {n}); use more characters"),
        }
    }
    pub fn load_latest(&self) -> Result<Session> {
        self.load(&self.latest().context("no saved sessions found")?.id)
    }
    fn read(path: &Path) -> Result<Session> {
        let p = path.display();
        let data = fs::read(path).with_context(|| format!("failed to read {p}"))?;
        let res = serde_json::from_slice::<Session>(&data);
        let s = res.with_context(|| format!("invalid session file {p}"))?;
        ensure!(safe_session_id(&s.id), "session file {p} has an invalid id");
        Ok(s)
    }
    fn list_paths(&self) -> Vec<PathBuf> {
        let (mut paths, mut seen) = (Vec::new(), HashSet::new());
        for d in [&self.0, &legacy_dir()] {
            for e in fs::read_dir(d).into_iter().flatten().flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "json") && seen.insert(e.file_name()) {
                    paths.push(p);
                }
            }
        }
        paths
    }
    pub fn list(&self) -> Vec<SessionMeta> {
        let to_meta = |p: PathBuf| {
            let s = Self::read(&p).ok()?;
            let title = s.title.unwrap_or_else(|| "Untitled session".into());
            let model = s.model.unwrap_or_else(|| "default".into());
            Some(SessionMeta {
                id: s.id,
                title,
                model,
                cwd: s.cwd,
                messages: s.messages.len(),
                updated_at: s.updated_at,
                parent_id: s.parent_id,
            })
        };
        let mut metas: Vec<_> = self.list_paths().into_iter().filter_map(to_meta).collect();
        metas.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
        metas
    }
    pub fn latest(&self) -> Option<SessionMeta> {
        self.list().into_iter().find(|m| m.parent_id.is_none())
    }
    pub fn delete(&self, id: &str) -> bool {
        let rm = |d: &Path| fs::remove_file(d.join(format!("{id}.json"))).is_ok();
        safe_session_id(id) && (rm(&self.0) || rm(&legacy_dir()))
    }
}
