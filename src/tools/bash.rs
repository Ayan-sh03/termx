use std::io::Read;
use std::path::Path;
use std::process::Stdio;
use std::sync::{Arc, Mutex};

use regex::Regex;
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;
use tokio::time::{Duration, timeout};

pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
pub const MAX_TIMEOUT_SECS: u64 = 600;
pub const MAX_OUTPUT_CHARS: usize = 30_000;
const MAX_STREAM_BYTES: usize = 512 * 1024;

pub type BashChunkHandler = Arc<dyn Fn(&str) + Send + Sync + 'static>;

const DEFAULT_DENIED: &[&str] = &["sudo", "su", "mkfs", "dd", "shutdown", "reboot", "halt"];

/// Start a shell command in the background inside an optional working directory.
pub fn bash_background_in_dir(
    command: &str,
    denied_extra: &[String],
    cwd: Option<&Path>,
) -> Result<String, String> {
    let command = command.trim();
    if command.is_empty() {
        return Err("empty command".to_string());
    }
    check_denied(command, denied_extra)?;
    bash_background_to(command, &crate::session::home_dir().join("logs"), cwd)
}

fn bash_background_to(command: &str, logs: &Path, cwd: Option<&Path>) -> Result<String, String> {
    std::fs::create_dir_all(logs)
        .map_err(|e| format!("failed to create {}: {}", logs.display(), e))?;
    let log_path = logs.join(format!("bg-{}.log", uuid::Uuid::new_v4()));
    let log = std::fs::File::create(&log_path)
        .map_err(|e| format!("failed to create {}: {}", log_path.display(), e))?;
    let stderr = log
        .try_clone()
        .map_err(|e| format!("failed to clone log handle: {}", e))?;
    let mut cmd = std::process::Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log))
        .stderr(Stdio::from(stderr));
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let mut child = cmd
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
    bash_streaming(command, timeout_secs, denied_extra, None).await
}

/// Run a shell command with a hard timeout, optionally streaming UTF-8 output
/// chunks live via `on_chunk`.
pub async fn bash_streaming(
    command: &str,
    timeout_secs: Option<u64>,
    denied_extra: &[String],
    on_chunk: Option<BashChunkHandler>,
) -> Result<String, String> {
    bash_streaming_in_dir(command, timeout_secs, denied_extra, None, on_chunk).await
}

/// Run a shell command with a hard timeout inside an optional working directory,
/// optionally streaming UTF-8 output chunks live via `on_chunk`.
pub async fn bash_streaming_in_dir(
    command: &str,
    timeout_secs: Option<u64>,
    denied_extra: &[String],
    cwd: Option<&Path>,
    on_chunk: Option<BashChunkHandler>,
) -> Result<String, String> {
    let command = command.trim();
    if command.is_empty() {
        return Err("empty command".to_string());
    }

    check_denied(command, denied_extra)?;

    let seconds = timeout_secs
        .unwrap_or(DEFAULT_TIMEOUT_SECS)
        .clamp(1, MAX_TIMEOUT_SECS);

    if let Some(cb) = on_chunk {
        return bash_piped_streaming(command, seconds, cwd, cb).await;
    }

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

    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file))
        .kill_on_drop(true);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let mut child = cmd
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

#[derive(Default)]
struct StreamBuf {
    bytes: Vec<u8>,
    truncated: bool,
}

impl StreamBuf {
    fn push(&mut self, chunk: &[u8]) {
        if self.bytes.len() >= MAX_STREAM_BYTES {
            self.truncated = true;
            return;
        }
        let remaining = MAX_STREAM_BYTES - self.bytes.len();
        if chunk.len() <= remaining {
            self.bytes.extend_from_slice(chunk);
        } else {
            self.bytes.extend_from_slice(&chunk[..remaining]);
            self.truncated = true;
        }
    }

    fn as_string(&self) -> String {
        let mut text = String::from_utf8_lossy(&self.bytes).to_string();
        if self.truncated {
            text.push_str("\n… (stream truncated at 512 KiB)");
        }
        text
    }
}

async fn drain_stream<R>(mut reader: R, buf: Arc<Mutex<StreamBuf>>, on_chunk: BashChunkHandler)
where
    R: AsyncRead + Unpin + Send + 'static,
{
    let mut tmp = [0u8; 4096];
    let mut pending: Vec<u8> = Vec::new();
    loop {
        match reader.read(&mut tmp).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let slice = &tmp[..n];
                if let Ok(mut guard) = buf.lock() {
                    guard.push(slice);
                }
                pending.extend_from_slice(slice);
                match std::str::from_utf8(&pending) {
                    Ok(valid) => {
                        if !valid.is_empty() {
                            on_chunk(valid);
                        }
                        pending.clear();
                    }
                    Err(err) => {
                        let valid_len = err.valid_up_to();
                        if valid_len > 0 {
                            if let Ok(valid) = std::str::from_utf8(&pending[..valid_len]) {
                                on_chunk(valid);
                            }
                            pending.drain(..valid_len);
                        }
                        if let Some(bad_len) = err.error_len() {
                            let replacement = String::from_utf8_lossy(&pending[..bad_len]);
                            on_chunk(&replacement);
                            pending.drain(..bad_len);
                        }
                    }
                }
            }
        }
    }
    if !pending.is_empty() {
        let tail = String::from_utf8_lossy(&pending);
        on_chunk(&tail);
    }
}

async fn bash_piped_streaming(
    command: &str,
    seconds: u64,
    cwd: Option<&Path>,
    on_chunk: BashChunkHandler,
) -> Result<String, String> {
    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn command: {}", e))?;

    let out_buf = Arc::new(Mutex::new(StreamBuf::default()));
    let err_buf = Arc::new(Mutex::new(StreamBuf::default()));

    let out_task = child
        .stdout
        .take()
        .map(|stdout| tokio::spawn(drain_stream(stdout, out_buf.clone(), on_chunk.clone())));
    let err_task = child
        .stderr
        .take()
        .map(|stderr| tokio::spawn(drain_stream(stderr, err_buf.clone(), on_chunk)));

    let collect_output = || {
        let stdout = out_buf.lock().map(|g| g.as_string()).unwrap_or_default();
        let stderr = err_buf.lock().map(|g| g.as_string()).unwrap_or_default();
        combine(&stdout, &stderr)
    };

    let wait_all = async {
        let status = child.wait().await;
        if let Some(task) = out_task {
            let _ = task.await;
        }
        if let Some(task) = err_task {
            let _ = task.await;
        }
        status
    };

    match timeout(Duration::from_secs(seconds), wait_all).await {
        Ok(Ok(status)) => {
            let combined = collect_output();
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
        Ok(Err(err)) => Err(format!("failed to wait for command: {}", err)),
        Err(_) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            let combined = collect_output();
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
    crate::utils::clip_head_tail(text.trim_end(), MAX_OUTPUT_CHARS)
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
        let out = bash_background_to("echo background-ok", &logs, None).unwrap();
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

    #[tokio::test]
    async fn streaming_invokes_callback_and_preserves_tail() {
        let seen = Arc::new(Mutex::new(String::new()));
        let seen_cb = seen.clone();
        let cb: BashChunkHandler = Arc::new(move |chunk| {
            if let Ok(mut guard) = seen_cb.lock() {
                guard.push_str(chunk);
            }
        });
        let cmd = "echo HEAD_MARKER; i=0; while [ $i -lt 3000 ]; do echo \"line $i padding 0123456789\"; i=$((i+1)); done; echo TAIL_ERROR_MARKER";
        let out = bash_streaming(cmd, Some(15), &[], Some(cb)).await.unwrap();
        let streamed = seen.lock().unwrap().clone();
        assert!(streamed.contains("HEAD_MARKER"));
        assert!(streamed.contains("TAIL_ERROR_MARKER"));
        assert!(out.contains("HEAD_MARKER"));
        assert!(out.contains("TAIL_ERROR_MARKER"));
        assert!(out.contains("truncated"));
    }
}
