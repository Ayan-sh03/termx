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
        Self::with_project(
            home_dir().join("snapshots").join(session_id),
            crate::config::project_root(),
        )
    }

    #[cfg(test)]
    pub fn with_root(_session_id: &str, root: PathBuf) -> Self {
        let project_root = root
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| root.clone());
        Self::with_project(root, project_root)
    }

    fn with_project(root: PathBuf, project_root: PathBuf) -> Self {
        let index = fs::read_to_string(root.join("index.json"))
            .ok()
            .and_then(|data| serde_json::from_str(&data).ok())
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
        if !within(&self.project_root, &path) {
            return;
        }
        if self.current.iter().any(|f| f.path == path) {
            return;
        }
        let meta = fs::metadata(&path);
        let skipped = meta.map(|m| m.len() > MAX_SNAPSHOT_BYTES).unwrap_or(false);
        let before = if skipped {
            None
        } else {
            fs::read_to_string(&path).ok()
        };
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
        for file in files.iter_mut() {
            if file.skipped {
                continue;
            }
            file.after = fs::read_to_string(&file.path).ok();
        }
        self.index.undo.push(Batch {
            id: uuid::Uuid::new_v4().to_string(),
            created_at: chrono::Utc::now().to_rfc3339(),
            files,
        });
        if self.index.undo.len() > MAX_BATCHES {
            self.index.undo.remove(0);
        }
        self.index.redo.clear();
        self.save();
    }

    pub fn undo(&mut self) -> Result<Vec<String>> {
        let batch = self
            .index
            .undo
            .pop()
            .ok_or_else(|| anyhow::anyhow!("nothing to undo"))?;
        match self.apply(&batch, true) {
            Ok(paths) => {
                self.index.redo.push(batch);
                self.save();
                Ok(paths)
            }
            Err(err) => {
                self.index.undo.push(batch);
                Err(err)
            }
        }
    }

    pub fn redo(&mut self) -> Result<Vec<String>> {
        let batch = self
            .index
            .redo
            .pop()
            .ok_or_else(|| anyhow::anyhow!("nothing to redo"))?;
        match self.apply(&batch, false) {
            Ok(paths) => {
                self.index.undo.push(batch);
                self.save();
                Ok(paths)
            }
            Err(err) => {
                self.index.redo.push(batch);
                Err(err)
            }
        }
    }

    fn apply(&self, batch: &Batch, before: bool) -> Result<Vec<String>> {
        let mut paths = Vec::new();
        for file in &batch.files {
            if file.skipped || !within(&self.project_root, &file.path) {
                continue;
            }
            let content = if before {
                file.before.clone()
            } else {
                file.after.clone()
            };
            let path = Path::new(&file.path);
            match content {
                Some(text) => {
                    if let Some(parent) = path.parent()
                        && !parent.as_os_str().is_empty()
                    {
                        fs::create_dir_all(parent).ok();
                    }
                    fs::write(path, text)
                        .with_context(|| format!("failed to restore {}", path.display()))?;
                }
                None => {
                    let _ = fs::remove_file(path);
                }
            }
            paths.push(file.path.clone());
        }
        Ok(paths)
    }

    fn save(&self) {
        if fs::create_dir_all(&self.root).is_err() {
            return;
        }
        if let Ok(data) = serde_json::to_vec_pretty(&self.index) {
            let target = self.root.join("index.json");
            let tmp = self.root.join("index.json.tmp");
            let mut options = fs::OpenOptions::new();
            options.write(true).create(true).truncate(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.mode(0o600);
            }
            if let Ok(mut file) = options.open(&tmp)
                && file.write_all(&data).is_ok()
            {
                drop(file);
                let _ = fs::rename(tmp, target);
            }
        }
    }
}

fn within(root: &Path, path: &str) -> bool {
    let root = crate::agent::normalize_path(&root.display().to_string());
    let path = crate::agent::normalize_path(path);
    if let (Ok(root), Ok(path)) = (std::fs::canonicalize(&root), std::fs::canonicalize(&path)) {
        let root = root.display().to_string();
        let path = path.display().to_string();
        return path == root || path.starts_with(&format!("{}/", root));
    }
    path == root || path.starts_with(&format!("{}/", root))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn undo_redo_restores_files() {
        let dir = TempDir::new().unwrap();
        let root = dir.path().join("snapshots");
        let file = dir.path().join("a.txt");
        fs::write(&file, "before\n").unwrap();
        let mut store = SnapshotStore::with_root("test", root);
        store.begin(file.to_str().unwrap());
        fs::write(&file, "after\n").unwrap();
        store.commit();

        store.undo().unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "before\n");
        store.redo().unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "after\n");
    }

    #[test]
    fn undo_skips_paths_outside_project() {
        let project = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let target = outside.path().join("secret.txt");
        fs::write(&target, "do not touch\n").unwrap();
        let root = project.path().join("snapshots");
        let mut store = SnapshotStore::with_project(root, project.path().to_path_buf());
        store.index.undo.push(Batch {
            id: "bad".to_string(),
            created_at: "now".to_string(),
            files: vec![FileChange {
                path: target.display().to_string(),
                before: Some("clobbered\n".to_string()),
                after: None,
                skipped: false,
            }],
        });
        store.undo().unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "do not touch\n");
    }

    #[test]
    fn undo_recreates_and_removes_new_files() {
        let dir = TempDir::new().unwrap();
        let root = dir.path().join("snapshots");
        let file = dir.path().join("new.txt");
        let mut store = SnapshotStore::with_root("test2", root);
        store.begin(file.to_str().unwrap());
        fs::write(&file, "created\n").unwrap();
        store.commit();
        store.undo().unwrap();
        assert!(!file.exists());
        store.redo().unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), "created\n");
    }
}
