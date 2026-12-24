use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::session::home_dir;

const MAX_SNAPSHOT_BYTES: u64 = 1_000_000;
const MAX_BATCHES: usize = 50;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FileChange {
    pub path: String,
    pub before: Option<String>,
    pub after: Option<String>,
    #[serde(default)]
    pub skipped: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Batch {
    pub id: String,
    pub created_at: String,
    pub files: Vec<FileChange>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct SnapshotIndex {
    undo: Vec<Batch>,
    redo: Vec<Batch>,
}

/// File snapshots for `/undo` and `/redo`. One directory per session.
pub struct SnapshotStore {
    root: PathBuf,
    project_root: PathBuf,
    current: Vec<FileChange>,
    index: SnapshotIndex,
}

impl SnapshotStore {
    pub fn new(session_id: &str) -> Self {
        let root = home_dir().join("snapshots").join(session_id);
        Self::with_project(root, crate::config::project_root())
    }
    #[cfg(test)]
    pub fn with_root(_session_id: &str, root: PathBuf) -> Self {
        let p = root
            .parent()
            .map_or_else(|| root.clone(), Path::to_path_buf);
        Self::with_project(root, p)
    }
    fn with_project(root: PathBuf, project_root: PathBuf) -> Self {
        let raw = fs::read_to_string(root.join("index.json")).ok();
        let index = raw
            .and_then(|d| serde_json::from_str(&d).ok())
            .unwrap_or_default();
        Self {
            root,
            project_root,
            current: Vec::new(),
            index,
        }
    }
    /// Record the pre-edit contents of a file.
    pub fn begin(&mut self, path: &str) {
        let path = crate::agent::normalize_path(path);
        if !within(&self.project_root, &path) || self.current.iter().any(|f| f.path == path) {
            return;
        }
        let skipped = fs::metadata(&path).is_ok_and(|m| m.len() > MAX_SNAPSHOT_BYTES);
        let before = (!skipped).then(|| fs::read_to_string(&path).ok()).flatten();
        self.current.push(FileChange {
            path,
            before,
            after: None,
            skipped,
        });
    }
    /// Finish the current edit batch and persist it.
    pub fn commit(&mut self) {
        if self.current.is_empty() {
            return;
        }
        let mut files = std::mem::take(&mut self.current);
        for f in files.iter_mut().filter(|f| !f.skipped) {
            f.after = fs::read_to_string(&f.path).ok();
        }
        let id = uuid::Uuid::new_v4().to_string();
        let created_at = chrono::Utc::now().to_rfc3339();
        self.index.undo.push(Batch {
            id,
            created_at,
            files,
        });
        if self.index.undo.len() > MAX_BATCHES {
            self.index.undo.remove(0);
        }
        self.index.redo.clear();
        self.save();
    }
    pub fn undo(&mut self) -> Result<Vec<String>> {
        self.step(true)
    }
    pub fn redo(&mut self) -> Result<Vec<String>> {
        self.step(false)
    }
    fn stack(&mut self, undo: bool) -> &mut Vec<Batch> {
        if undo {
            &mut self.index.undo
        } else {
            &mut self.index.redo
        }
    }
    fn step(&mut self, undo: bool) -> Result<Vec<String>> {
        let op = if undo { "undo" } else { "redo" };
        let batch = self
            .stack(undo)
            .pop()
            .ok_or_else(|| anyhow::anyhow!("nothing to {op}"))?;
        let res = self.apply(&batch, undo);
        self.stack(undo != res.is_ok()).push(batch);
        if res.is_ok() {
            self.save();
        }
        res
    }
    fn apply(&self, batch: &Batch, before: bool) -> Result<Vec<String>> {
        let mut paths = Vec::new();
        for f in &batch.files {
            if f.skipped || !within(&self.project_root, &f.path) {
                continue;
            }
            let p = Path::new(&f.path);
            let txt = if before { &f.before } else { &f.after };
            if let Some(text) = txt {
                if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                    fs::create_dir_all(d).ok();
                }
                let msg = format!("failed to restore {}", p.display());
                fs::write(p, text).context(msg)?;
            } else {
                let _ = fs::remove_file(p);
            }
            paths.push(f.path.clone());
        }
        Ok(paths)
    }
    fn save(&self) {
        if fs::create_dir_all(&self.root).is_err() {
            return;
        }
        let Ok(data) = serde_json::to_vec_pretty(&self.index) else {
            return;
        };
        let (target, tmp) = (
            self.root.join("index.json"),
            self.root.join("index.json.tmp"),
        );
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        if let Ok(mut f) = opts.open(&tmp)
            && f.write_all(&data).is_ok()
        {
            drop(f);
            let _ = fs::rename(tmp, target);
        }
    }
}

fn within(root: &Path, path: &str) -> bool {
    let mut r = crate::agent::normalize_path(&root.display().to_string());
    let mut p = crate::agent::normalize_path(path);
    if let (Ok(cr), Ok(cp)) = (fs::canonicalize(&r), fs::canonicalize(&p)) {
        (r, p) = (cr.display().to_string(), cp.display().to_string());
    }
    p == r || p.starts_with(&format!("{r}/"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn undo_redo_smoke() {
        let d = tempfile::TempDir::new().unwrap();
        let f = d.path().join("a.txt");
        fs::write(&f, "a").unwrap();
        let mut s = SnapshotStore::with_root("t", d.path().join("s"));
        s.begin(f.to_str().unwrap());
        fs::write(&f, "b").unwrap();
        s.commit();
        assert!(s.undo().is_ok() && fs::read_to_string(&f).unwrap() == "a");
        assert!(s.redo().is_ok() && fs::read_to_string(&f).unwrap() == "b");
    }
}
