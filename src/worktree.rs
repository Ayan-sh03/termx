use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use uuid::Uuid;

const MAX_SLUG_LEN: usize = 24;
const WORKTREE_REL_DIR: &str = ".termx/worktrees";
const BRANCH_PREFIX: &str = "termx/";

/// A git worktree created for an isolated agent task.
#[derive(Clone, Debug)]
pub struct Worktree {
    pub path: PathBuf,
    pub branch: String,
    pub repo_root: PathBuf,
}

/// Summary metadata for an existing git worktree.
#[derive(Clone, Debug)]
pub struct WorktreeInfo {
    pub path: PathBuf,
    pub branch: String,
    pub head: String,
}

impl Worktree {
    /// Create a git worktree under `.termx/worktrees/<slug>-<id>` on `termx/<slug>-<id>`.
    pub fn create(repo_root: &Path, label: &str) -> Result<Self, String> {
        let root = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
        let id = &Uuid::new_v4().simple().to_string()[..6];
        let name = format!("{}-{id}", sanitize_slug(label));
        let branch = format!("{BRANCH_PREFIX}{name}");
        let parent = root.join(WORKTREE_REL_DIR);
        let mk_err = |e| {
            format!(
                "failed to create worktree directory '{}': {e}",
                parent.display()
            )
        };
        fs::create_dir_all(&parent).map_err(mk_err)?;
        let path = parent.join(&name);
        let p = path.to_string_lossy();
        let args = ["worktree", "add", "-b", &branch, &p];
        run_git(&root, &args, "git worktree add")?;
        let path = fs::canonicalize(&path).unwrap_or(path);
        Ok(Self {
            path,
            branch,
            repo_root: root,
        })
    }
    /// Return a combined `git status --short` and `git diff --stat` summary.
    pub fn diff_summary(&self) -> String {
        let st = run_git(&self.path, &["status", "--short"], "git").unwrap_or_default();
        let df = run_git(&self.path, &["diff", "--stat"], "git").unwrap_or_default();
        match (st.trim_end(), df.trim_end()) {
            ("", "") => String::new(),
            (s, "") | ("", s) => s.into(),
            (s, d) => format!("{s}\n{d}"),
        }
    }
    /// Return `true` if the worktree has uncommitted changes or commits ahead of `HEAD`.
    pub fn has_changes(&self) -> bool {
        let st = run_git(&self.path, &["status", "--porcelain"], "git");
        if st.is_ok_and(|s| !s.trim().is_empty()) {
            return true;
        }
        let rng = format!("HEAD..{}", self.branch);
        let rev = run_git(&self.repo_root, &["rev-list", "--count", &rng], "git");
        rev.ok()
            .and_then(|o| o.trim().parse::<usize>().ok())
            .is_some_and(|n| n > 0)
    }
    /// Force-remove this worktree and optionally delete its branch.
    pub fn cleanup(&self, delete_branch: bool) -> Result<(), String> {
        let p = self.path.to_string_lossy();
        let rm = ["worktree", "remove", "--force", &p];
        run_git(&self.repo_root, &rm, "git worktree remove")?;
        if delete_branch {
            let del = ["branch", "-D", &self.branch];
            run_git(&self.repo_root, &del, "git branch -D")?;
        }
        Ok(())
    }
}

/// List all worktrees known to the git repository at `repo_root`.
pub fn list_worktrees(repo_root: &Path) -> Vec<WorktreeInfo> {
    let args = ["worktree", "list", "--porcelain"];
    let Ok(out) = run_git(repo_root, &args, "git") else {
        return Vec::new();
    };
    let (mut list, mut path) = (Vec::new(), None::<PathBuf>);
    let (mut head, mut branch) = (String::new(), String::new());
    let mut flush = |p: &mut Option<PathBuf>, b: &mut String, h: &mut String| {
        if let Some(path) = p.take() {
            let (branch, head) = (std::mem::take(b), std::mem::take(h));
            list.push(WorktreeInfo { path, branch, head });
        }
    };
    for line in out.lines() {
        if line.trim().is_empty() {
            flush(&mut path, &mut branch, &mut head);
        } else if let Some(r) = line.strip_prefix("worktree ") {
            flush(&mut path, &mut branch, &mut head);
            path = Some(r.into());
        } else if let Some(r) = line.strip_prefix("HEAD ") {
            head = r.into();
        } else if let Some(r) = line.strip_prefix("branch ") {
            branch = r.strip_prefix("refs/heads/").unwrap_or(r).into();
        }
    }
    flush(&mut path, &mut branch, &mut head);
    list
}

fn sanitize_slug(label: &str) -> String {
    let (mut slug, mut dash) = (String::new(), false);
    for ch in label.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            dash = false;
        } else if !slug.is_empty() && !dash {
            slug.push('-');
            dash = true;
        }
        if slug.len() >= MAX_SLUG_LEN {
            break;
        }
    }
    let t = slug.trim_matches('-');
    if t.is_empty() { "task" } else { t }.into()
}

fn run_git(dir: &Path, args: &[&str], label: &str) -> Result<String, String> {
    let mut cmd = Command::new("git");
    cmd.arg("-C").arg(dir).args(args);
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run {label}: {e}"))?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("{label} failed: {}", err.trim()));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}
