use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Duration;

use wait_timeout::ChildExt;

const GIT_TIMEOUT: Duration = Duration::from_millis(500);
const MAX_DIRTY_FILES: usize = 8;

#[derive(Default)]
struct GitStatusSummary {
    staged: usize,
    modified: usize,
    untracked: usize,
    files: Vec<String>,
}

/// Collect a compact markdown summary of the repository's git state for prompt injection.
pub fn collect_git_context(project_root: &Path) -> Option<String> {
    if !is_git_repo(project_root) {
        return None;
    }
    let b = run_git(project_root, &["rev-parse", "--abbrev-ref", "HEAD"]);
    let branch = b.map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let status = run_git(project_root, &["status", "--porcelain"]).map(|s| parse_status(&s));
    let log = run_git(project_root, &["log", "-n", "3", "--oneline"]).unwrap_or_default();
    let commits: Vec<String> = log
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(3)
        .map(Into::into)
        .collect();
    if branch.is_none() && status.is_none() && commits.is_empty() {
        return None;
    }
    let mut lines = vec!["# Git context".to_string()];
    if let Some(b) = branch {
        lines.push(format!("- Branch: {b}"));
    }
    if let Some(s) = status {
        lines.push(format!("- Status: {}", format_status(&s)));
    }
    if !commits.is_empty() {
        lines.push("- Recent commits:".into());
        lines.extend(commits.into_iter().map(|c| format!("  - {c}")));
    }
    Some(lines.join("\n"))
}

fn is_git_repo(root: &Path) -> bool {
    let chk = || run_git(root, &["rev-parse", "--is-inside-work-tree"]);
    root.join(".git").exists() || chk().is_some_and(|o| o.trim() == "true")
}

fn run_git(root: &Path, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new("git");
    cmd.args(args).current_dir(root);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut child = cmd.spawn().ok()?;
    let Ok(Some(status)) = child.wait_timeout(GIT_TIMEOUT) else {
        let _ = (child.kill(), child.wait());
        return None;
    };
    if !status.success() {
        return None;
    }
    let mut out = String::new();
    child.stdout.take()?.read_to_string(&mut out).ok()?;
    Some(out)
}

fn parse_status(porcelain: &str) -> GitStatusSummary {
    let mut s = GitStatusSummary::default();
    for line in porcelain.lines().filter(|l| l.len() >= 4) {
        let mut ch = line.chars();
        match (ch.next().unwrap_or(' '), ch.next().unwrap_or(' ')) {
            ('?', '?') => s.untracked += 1,
            (x, y) => {
                s.staged += usize::from(x != ' ');
                s.modified += usize::from(y != ' ');
            }
        }
        if let Some(p) = line.get(3..).map(str::trim).filter(|p| !p.is_empty()) {
            s.files.push(p.into());
        }
    }
    s
}

fn format_status(s: &GitStatusSummary) -> String {
    let pairs = [
        (s.staged, "staged"),
        (s.modified, "modified"),
        (s.untracked, "untracked"),
    ];
    let counts: Vec<_> = pairs
        .into_iter()
        .filter(|(n, _)| *n > 0)
        .map(|(n, l)| format!("{n} {l}"))
        .collect();
    if counts.is_empty() {
        return "clean".into();
    }
    if s.files.is_empty() {
        return counts.join(", ");
    }
    let shown: Vec<&str> = s
        .files
        .iter()
        .take(MAX_DIRTY_FILES)
        .map(String::as_str)
        .collect();
    let suffix = if s.files.len() > MAX_DIRTY_FILES {
        ", ..."
    } else {
        ""
    };
    format!("{} ({}{suffix})", counts.join(", "), shown.join(", "))
}
