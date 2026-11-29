use std::io::Read;
use std::process::Stdio;

use regex::Regex;

use tokio::process::Command;
use tokio::time::{Duration, timeout};

pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
pub const MAX_TIMEOUT_SECS: u64 = 600;
pub const MAX_OUTPUT_CHARS: usize = 30_000;

const DEFAULT_DENIED: &[&str] = &["sudo", "su", "mkfs", "dd", "shutdown", "reboot", "halt"];

/// Start a shell command in the background, writing output to a log file.
pub fn bash_background(command: &str, denied_extra: &[String]) -> Result<String, String> {
    let command = command.trim();
    if command.is_empty() {
        return Err("empty command".to_string());
    }
    check_denied(command, denied_extra)?;
    bash_background_to(command, &crate::session::home_dir().join("logs"))
}

fn bash_background_to(command: &str, logs: &std::path::Path) -> Result<String, String> {
    std::fs::create_dir_all(logs)
        .map_err(|e| format!("failed to create {}: {}", logs.display(), e))?;
    let log_path = logs.join(format!("bg-{}.log", uuid::Uuid::new_v4()));
    let log = std::fs::File::create(&log_path)
        .map_err(|e| format!("failed to create {}: {}", log_path.display(), e))?;
    let stderr = log
        .try_clone()
        .map_err(|e| format!("failed to clone log handle: {}", e))?;
    let mut child = std::process::Command::new("sh")
        .arg("-c")
        .arg(command)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(stderr))
        .spawn()
        .map_err(|e| format!("failed to spawn command: {}", e))?;
    let pid = child.id();
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(format!(
        "Started background command (pid {}) — output: {}\nUse read_file to inspect the log.",
        pid,
        log_path.display()
    ))
}

/// Run a shell command with a hard timeout.
///
/// Returns stdout on success, and stderr (plus stdout) on failure. Both
/// streams are combined for the observation so the model can see everything.
pub async fn bash(
    command: &str,
    timeout_secs: Option<u64>,
    denied_extra: &[String],
) -> Result<String, String> {
    let command = command.trim();
    if command.is_empty() {
        return Err("empty command".to_string());
    }

    check_denied(command, denied_extra)?;

    let seconds = timeout_secs
        .unwrap_or(DEFAULT_TIMEOUT_SECS)
        .clamp(1, MAX_TIMEOUT_SECS);

    let preferred = crate::session::home_dir().join("logs");
    let logs = if std::fs::create_dir_all(&preferred).is_ok() {
        preferred
    } else {
        let fallback = std::env::temp_dir().join("termx-logs");
        std::fs::create_dir_all(&fallback)
            .map_err(|e| format!("failed to create log directory: {}", e))?;
        fallback
    };
    let id = uuid::Uuid::new_v4();
    let out_path = logs.join(format!("cmd-{}.out", id));
    let err_path = logs.join(format!("cmd-{}.err", id));
    let out_file = std::fs::File::create(&out_path)
        .map_err(|e| format!("failed to create {}: {}", out_path.display(), e))?;
    let err_file = std::fs::File::create(&err_path)
        .map_err(|e| format!("failed to create {}: {}", err_path.display(), e))?;

    let mut child = Command::new("sh")
        .arg("-c")
        .arg(command)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file))
        .kill_on_drop(true)
        .spawn()
        .map_err(|e| format!("failed to spawn command: {}", e))?;

    let read_output = || {
        let stdout = read_limited(&out_path);
        let stderr = read_limited(&err_path);
        combine(&stdout, &stderr)
    };

    match timeout(Duration::from_secs(seconds), child.wait()).await {
        Ok(Ok(status)) => {
            let combined = read_output();
            let _ = std::fs::remove_file(&out_path);
            let _ = std::fs::remove_file(&err_path);
            if status.success() {
                Ok(truncate_output(&combined))
            } else {
                let code = status
                    .code()
                    .map(|c| c.to_string())
                    .unwrap_or_else(|| "signal".to_string());
                Err(truncate_output(&format!(
                    "command failed with exit code {}\n{}",
                    code, combined
                )))
            }
        }
        Ok(Err(err)) => {
            let _ = std::fs::remove_file(&out_path);
            let _ = std::fs::remove_file(&err_path);
            Err(format!("failed to wait for command: {}", err))
        }
        Err(_) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            let combined = read_output();
            let _ = std::fs::remove_file(&out_path);
            let _ = std::fs::remove_file(&err_path);
            Err(truncate_output(&format!(
                "command timed out after {}s and was killed: {}\n{}",
                seconds,
                crate::ui::truncate(command, 160),
                combined
            )))
        }
    }
}

pub(crate) fn check_denied(command: &str, denied_extra: &[String]) -> Result<(), String> {
    let first = command.split_whitespace().next().unwrap_or("");
    let name = first.rsplit('/').next().unwrap_or(first);
    if DEFAULT_DENIED.contains(&name) {
        return Err(format!("command '{}' is blocked for safety", name));
    }
    // Catch wrappers such as `sh -c 'sudo ...'`, `env X=1 sudo ...` and
    // command lists (`foo && sudo ...`) without blocking the words in ordinary
    // arguments like `git commit -m "document sudo"`.
    let dangerous = Regex::new(
        r#"(?i)(?:^|[;&|]\s*|\b(?:sh|bash|env|xargs|nohup|time)\s+(?:-\S+\s+)*(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*[\"']?)(sudo|su|mkfs|dd|shutdown|reboot|halt)\b"#,
    )
    .expect("valid denylist regex");
    if let Some(captures) = dangerous.captures(command) {
        return Err(format!(
            "command '{}' is blocked for safety",
            captures.get(1).map(|m| m.as_str()).unwrap_or("command")
        ));
    }
    // Reject rm -rf on root/home, which is never a legitimate agent action.
    if name == "rm" {
        let danger = command
            .split_whitespace()
            .any(|part| part == "/" || part == "~" || part == "/*");
        if danger {
            return Err("refusing to delete / or ~".to_string());
        }
    }
    for denied in denied_extra {
        if !denied.is_empty() && command.contains(denied.as_str()) {
            return Err(format!("command blocked by configuration ('{}')", denied));
        }
    }
    Ok(())
}

fn read_limited(path: &std::path::Path) -> String {
    const MAX_READ: u64 = 1_000_000;
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };
    let mut bytes = Vec::new();
    let _ = file.by_ref().take(MAX_READ).read_to_end(&mut bytes);
    let mut text = String::from_utf8_lossy(&bytes).to_string();
    if std::fs::metadata(path)
        .map(|m| m.len() > MAX_READ)
        .unwrap_or(false)
    {
        text.push_str("\n… (output truncated for display)");
    }
    text
}

fn combine(stdout: &str, stderr: &str) -> String {
    match (stdout.trim().is_empty(), stderr.trim().is_empty()) {
        (true, true) => String::new(),
        (false, true) => stdout.to_string(),
        (true, false) => stderr.to_string(),
        (false, false) => format!("{}\n{}", stdout.trim_end(), stderr.trim_end()),
    }
}

fn truncate_output(text: &str) -> String {
    if text.chars().count() <= MAX_OUTPUT_CHARS {
        return text.trim_end().to_string();
    }
    let head: String = text.chars().take(MAX_OUTPUT_CHARS).collect();
    format!(
        "{}\n… (output truncated at {} chars; {} more)",
        head,
        MAX_OUTPUT_CHARS,
        text.chars().count() - MAX_OUTPUT_CHARS
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn runs_simple_command() {
        let out = bash("echo hello", Some(10), &[]).await.unwrap();
        assert!(out.contains("hello"));
    }

    #[tokio::test]
    async fn blocks_dangerous_commands() {
        assert!(bash("sudo ls", Some(10), &[]).await.is_err());
        assert!(bash("rm -rf /", Some(10), &[]).await.is_err());
        assert!(bash("sh -c 'sudo ls'", Some(10), &[]).await.is_err());
        assert!(bash("env X=1 sudo ls", Some(10), &[]).await.is_err());
        assert!(bash("true && sudo ls", Some(10), &[]).await.is_err());
        // The word may appear in an argument.
        assert!(bash("echo sudo", Some(10), &[]).await.is_ok());
    }

    #[test]
    fn background_command_writes_log() {
        let dir = tempfile::TempDir::new().unwrap();
        let logs = dir.path().join("logs");
        let out = bash_background_to("echo background-ok", &logs).unwrap();
        assert!(out.contains("Started background"));
        std::thread::sleep(std::time::Duration::from_millis(300));
        let logs: Vec<_> = std::fs::read_dir(&logs).unwrap().flatten().collect();
        assert!(!logs.is_empty());
        let content: String = logs
            .iter()
            .map(|e| std::fs::read_to_string(e.path()).unwrap_or_default())
            .collect();
        assert!(content.contains("background-ok"));
    }

    #[tokio::test]
    async fn reports_exit_code() {
        let err = bash("exit 3", Some(10), &[]).await.unwrap_err();
        assert!(err.contains("exit code 3"));
    }

    #[tokio::test]
    async fn respects_timeout() {
        let start = std::time::Instant::now();
        let err = bash("sleep 5", Some(1), &[]).await.unwrap_err();
        assert!(err.contains("timed out"));
        assert!(start.elapsed() < std::time::Duration::from_secs(4));
    }
}
