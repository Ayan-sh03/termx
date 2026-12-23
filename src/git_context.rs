use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use wait_timeout::ChildExt;

const GIT_TIMEOUT: Duration = Duration::from_millis(500);
const MAX_DIRTY_FILES: usize = 8;

struct GitStatusSummary {
    staged: usize,
    modified: usize,
    untracked: usize,
    files: Vec<String>,
}

/// Collect a compact markdown summary of the repository's git state for prompt injection.
///
/// Returns `None` if `project_root` is not inside a git repository, `git` is unavailable,
/// or commands fail/time out.
pub fn collect_git_context(project_root: &Path) -> Option<String> {
    if !is_git_repo(project_root) {
        return None;
    }

    let branch = run_git(project_root, &["rev-parse", "--abbrev-ref", "HEAD"])
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let status = run_git(project_root, &["status", "--porcelain"]).map(|s| parse_status(&s));
    let commits = run_git(project_root, &["log", "-n", "3", "--oneline"]).map(|s| {
        s.lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .take(3)
            .map(ToOwned::to_owned)
            .collect::<Vec<String>>()
    });

    if branch.is_none() && status.is_none() && commits.as_ref().is_none_or(Vec::is_empty) {
        return None;
    }

    let mut lines = vec!["# Git context".to_string()];

    if let Some(branch) = branch {
        lines.push(format!("- Branch: {}", branch));
    }

    if let Some(summary) = status {
        lines.push(format!("- Status: {}", format_status(&summary)));
    }

    if let Some(commits) = commits.filter(|c| !c.is_empty()) {
        lines.push("- Recent commits:".to_string());
        for commit in commits {
            lines.push(format!("  - {}", commit));
        }
    }

    Some(lines.join("\n"))
}

fn is_git_repo(project_root: &Path) -> bool {
    if project_root.join(".git").exists() {
        return true;
    }
    run_git(project_root, &["rev-parse", "--is-inside-work-tree"])
        .is_some_and(|out| out.trim() == "true")
}

fn run_git(project_root: &Path, args: &[&str]) -> Option<String> {
    let mut child = Command::new("git")
        .args(args)
        .current_dir(project_root)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let status = match child.wait_timeout(GIT_TIMEOUT) {
        Ok(Some(status)) => status,
        Ok(None) | Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
    };

    if !status.success() {
        return None;
    }

    let mut output = String::new();
    let mut stdout = child.stdout.take()?;
    stdout.read_to_string(&mut output).ok()?;
    Some(output)
}

fn parse_status(porcelain: &str) -> GitStatusSummary {
    let mut summary = GitStatusSummary {
        staged: 0,
        modified: 0,
        untracked: 0,
        files: Vec::new(),
    };

    for line in porcelain.lines() {
        if line.len() < 4 {
            continue;
        }
        let mut chars = line.chars();
        let x = chars.next().unwrap_or(' ');
        let y = chars.next().unwrap_or(' ');
        let Some(path) = line.get(3..).map(str::trim) else {
            continue;
        };

        if x == '?' && y == '?' {
            summary.untracked += 1;
        } else {
            if x != ' ' {
                summary.staged += 1;
            }
            if y != ' ' {
                summary.modified += 1;
            }
        }

        if !path.is_empty() {
            summary.files.push(path.to_string());
        }
    }

    summary
}

fn format_status(summary: &GitStatusSummary) -> String {
    let mut counts = Vec::new();
    if summary.staged > 0 {
        counts.push(format!("{} staged", summary.staged));
    }
    if summary.modified > 0 {
        counts.push(format!("{} modified", summary.modified));
    }
    if summary.untracked > 0 {
        counts.push(format!("{} untracked", summary.untracked));
    }

    if counts.is_empty() {
        return "clean".to_string();
    }

    if summary.files.is_empty() {
        return counts.join(", ");
    }

    let shown: Vec<&str> = summary
        .files
        .iter()
        .take(MAX_DIRTY_FILES)
        .map(String::as_str)
        .collect();
    let suffix = if summary.files.len() > MAX_DIRTY_FILES {
        ", ..."
    } else {
        ""
    };
    format!("{} ({}{})", counts.join(", "), shown.join(", "), suffix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn git(dir: &Path, args: &[&str]) {
        let status = Command::new("git")
            .args(args)
            .current_dir(dir)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("git command should run");
        assert!(status.success(), "git {:?} failed", args);
    }

    #[test]
    fn non_git_tempdir_returns_none() {
        let dir = TempDir::new().expect("create tempdir");
        assert!(collect_git_context(dir.path()).is_none());
    }

    #[test]
    fn initialized_repo_returns_branch_status_and_commit() {
        let dir = TempDir::new().expect("create tempdir");
        git(dir.path(), &["init", "-b", "main"]);
        git(dir.path(), &["config", "user.email", "test@example.com"]);
        git(dir.path(), &["config", "user.name", "Test User"]);

        let tracked = dir.path().join("hello.txt");
        fs::write(&tracked, "hello\n").expect("write tracked file");
        git(dir.path(), &["add", "hello.txt"]);
        git(dir.path(), &["commit", "-m", "initial commit"]);

        fs::write(&tracked, "hello world\n").expect("modify tracked file");
        fs::write(dir.path().join("new.txt"), "new\n").expect("write untracked file");

        let context = collect_git_context(dir.path()).expect("git context should be present");
        assert!(context.contains("# Git context"));
        assert!(context.contains("- Branch: main"));
        assert!(context.contains("1 modified"));
        assert!(context.contains("1 untracked"));
        assert!(context.contains("hello.txt"));
        assert!(context.contains("new.txt"));
        assert!(context.contains("initial commit"));
    }
}
