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
    /// Create a new git worktree under `.termx/worktrees/<slug>-<id>` on branch
    /// `termx/<slug>-<id>`.
    pub fn create(repo_root: &Path, label: &str) -> Result<Self, String> {
        let root = fs::canonicalize(repo_root).unwrap_or_else(|_| repo_root.to_path_buf());
        let slug = sanitize_slug(label);
        let id = short_hex_id();
        let name = format!("{slug}-{id}");
        let branch = format!("{BRANCH_PREFIX}{name}");
        let parent = root.join(WORKTREE_REL_DIR);
        fs::create_dir_all(&parent).map_err(|e| {
            format!(
                "failed to create worktree directory '{}': {e}",
                parent.display()
            )
        })?;
        let path = parent.join(&name);

        let output = Command::new("git")
            .arg("-C")
            .arg(&root)
            .args(["worktree", "add", "-b", &branch])
            .arg(&path)
            .output()
            .map_err(|e| format!("failed to run git worktree add: {e}"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("git worktree add failed: {}", stderr.trim()));
        }

        let canonical_path = fs::canonicalize(&path).unwrap_or(path);
        Ok(Self {
            path: canonical_path,
            branch,
            repo_root: root,
        })
    }

    /// Return a combined `git status --short` and `git diff --stat` summary for
    /// this worktree.
    pub fn diff_summary(&self) -> String {
        let status = run_git_stdout(&self.path, &["status", "--short"]).unwrap_or_default();
        let stat = run_git_stdout(&self.path, &["diff", "--stat"]).unwrap_or_default();

        let status = status.trim_end();
        let stat = stat.trim_end();
        match (status.is_empty(), stat.is_empty()) {
            (true, true) => String::new(),
            (false, true) => status.to_string(),
            (true, false) => stat.to_string(),
            (false, false) => format!("{status}\n{stat}"),
        }
    }

    /// Return `true` if the worktree has uncommitted changes or commits ahead of
    /// the repository's current `HEAD`.
    pub fn has_changes(&self) -> bool {
        if let Some(status) = run_git_stdout(&self.path, &["status", "--porcelain"])
            && !status.trim().is_empty()
        {
            return true;
        }

        let range = format!("HEAD..{}", self.branch);
        run_git_stdout(&self.repo_root, &["rev-list", "--count", &range])
            .and_then(|out| out.trim().parse::<usize>().ok())
            .is_some_and(|count| count > 0)
    }

    /// Remove this worktree forcefully and optionally delete its branch.
    pub fn cleanup(&self, delete_branch: bool) -> Result<(), String> {
        let remove = Command::new("git")
            .arg("-C")
            .arg(&self.repo_root)
            .args(["worktree", "remove", "--force"])
            .arg(&self.path)
            .output()
            .map_err(|e| format!("failed to run git worktree remove: {e}"))?;

        if !remove.status.success() {
            let stderr = String::from_utf8_lossy(&remove.stderr);
            return Err(format!("git worktree remove failed: {}", stderr.trim()));
        }

        if delete_branch {
            let del = Command::new("git")
                .arg("-C")
                .arg(&self.repo_root)
                .args(["branch", "-D", &self.branch])
                .output()
                .map_err(|e| format!("failed to run git branch -D: {e}"))?;

            if !del.status.success() {
                let stderr = String::from_utf8_lossy(&del.stderr);
                return Err(format!("git branch -D failed: {}", stderr.trim()));
            }
        }

        Ok(())
    }
}

/// List all worktrees known to the git repository at `repo_root`.
pub fn list_worktrees(repo_root: &Path) -> Vec<WorktreeInfo> {
    let Some(output) = run_git_stdout(repo_root, &["worktree", "list", "--porcelain"]) else {
        return Vec::new();
    };
    parse_worktree_list(&output)
}

fn parse_worktree_list(porcelain: &str) -> Vec<WorktreeInfo> {
    let mut entries = Vec::new();
    let mut path: Option<PathBuf> = None;
    let mut head = String::new();
    let mut branch = String::new();

    for line in porcelain.lines() {
        if line.trim().is_empty() {
            if let Some(p) = path.take() {
                entries.push(WorktreeInfo {
                    path: p,
                    branch: std::mem::take(&mut branch),
                    head: std::mem::take(&mut head),
                });
            }
            continue;
        }

        if let Some(rest) = line.strip_prefix("worktree ") {
            if let Some(p) = path.take() {
                entries.push(WorktreeInfo {
                    path: p,
                    branch: std::mem::take(&mut branch),
                    head: std::mem::take(&mut head),
                });
            }
            path = Some(PathBuf::from(rest));
        } else if let Some(rest) = line.strip_prefix("HEAD ") {
            head = rest.to_string();
        } else if let Some(rest) = line.strip_prefix("branch ") {
            branch = rest.strip_prefix("refs/heads/").unwrap_or(rest).to_string();
        }
    }

    if let Some(p) = path.take() {
        entries.push(WorktreeInfo {
            path: p,
            branch,
            head,
        });
    }

    entries
}

fn sanitize_slug(label: &str) -> String {
    let mut slug = String::new();
    let mut prev_dash = false;

    for ch in label.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !slug.is_empty() && !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
        if slug.len() >= MAX_SLUG_LEN {
            break;
        }
    }

    let trimmed = slug.trim_matches('-');
    if trimmed.is_empty() {
        "task".to_string()
    } else {
        trimmed.to_string()
    }
}

fn short_hex_id() -> String {
    Uuid::new_v4().simple().to_string()[..6].to_string()
}

fn run_git_stdout(dir: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Stdio;
    use tempfile::TempDir;

    fn git(dir: &Path, args: &[&str]) {
        let status = Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("git command should run");
        assert!(status.success(), "git {args:?} failed");
    }

    fn init_temp_repo() -> TempDir {
        let dir = TempDir::new().expect("create tempdir");
        git(dir.path(), &["init", "-b", "main"]);
        git(dir.path(), &["config", "user.email", "test@example.com"]);
        git(dir.path(), &["config", "user.name", "Test User"]);
        fs::write(dir.path().join("README.md"), "hello\n").expect("write README");
        git(dir.path(), &["add", "README.md"]);
        git(dir.path(), &["commit", "-m", "initial commit"]);
        dir
    }

    #[test]
    fn sanitize_slug_formats_and_truncates() {
        assert_eq!(sanitize_slug("Fix Auth / Bug #42!"), "fix-auth-bug-42");
        assert_eq!(sanitize_slug("   ---   "), "task");
        let long = sanitize_slug("a-very-long-label-that-exceeds-twenty-four-characters");
        assert!(long.len() <= MAX_SLUG_LEN);
        assert!(!long.ends_with('-'));
    }

    #[test]
    fn worktree_lifecycle_create_edit_list_cleanup() {
        let repo = init_temp_repo();
        let wt = Worktree::create(repo.path(), "My Feature Task").expect("create worktree");

        assert!(wt.path.exists());
        assert!(wt.branch.starts_with("termx/my-feature-task-"));
        assert!(!wt.has_changes());
        assert!(wt.diff_summary().is_empty());

        // Main repo stays clean while editing inside the worktree.
        fs::write(wt.path.join("README.md"), "hello worktree\n").expect("edit worktree file");
        fs::write(wt.path.join("extra.txt"), "new file\n").expect("create extra file");

        assert_eq!(
            fs::read_to_string(repo.path().join("README.md")).unwrap(),
            "hello\n"
        );
        assert!(wt.has_changes());

        let summary = wt.diff_summary();
        assert!(summary.contains("README.md"));
        assert!(summary.contains("extra.txt"));

        let listed = list_worktrees(repo.path());
        assert!(listed.iter().any(|info| info.branch == wt.branch));
        assert!(listed.iter().any(|info| info.path == wt.path));

        // Commit inside worktree and verify has_changes stays true when clean.
        git(&wt.path, &["add", "."]);
        git(&wt.path, &["commit", "-m", "worktree commit"]);
        assert!(wt.has_changes());

        wt.cleanup(true).expect("cleanup worktree");
        assert!(!wt.path.exists());
        let listed_after = list_worktrees(repo.path());
        assert!(!listed_after.iter().any(|info| info.branch == wt.branch));
    }
}
