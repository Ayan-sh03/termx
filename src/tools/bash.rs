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
const DEFAULT_DENIED: &[&str] = &["sudo", "su", "mkfs", "dd", "shutdown", "reboot", "halt"];

pub type BashChunkHandler = Arc<dyn Fn(&str) + Send + Sync + 'static>;
type CapBuf = Arc<Mutex<(Vec<u8>, bool)>>;

fn validate_cmd<'a>(command: &'a str, denied: &[String]) -> Result<&'a str, String> {
    let command = command.trim();
    if command.is_empty() {
        return Err("empty command".into());
    }
    check_denied(command, denied)?;
    Ok(command)
}

/// Start a shell command in the background inside an optional working directory.
pub fn bash_background_in_dir(
    command: &str,
    denied_extra: &[String],
    cwd: Option<&Path>,
) -> Result<String, String> {
    let command = validate_cmd(command, denied_extra)?;
    let logs = crate::session::home_dir().join("logs");
    let mk_err = |p: &Path, e| format!("failed to create {}: {e}", p.display());
    std::fs::create_dir_all(&logs).map_err(|e| mk_err(&logs, e))?;
    let lp = logs.join(format!("bg-{}.log", uuid::Uuid::new_v4()));
    let log = std::fs::File::create(&lp).map_err(|e| mk_err(&lp, e))?;
    let stderr = log
        .try_clone()
        .map_err(|e| format!("failed to clone log handle: {e}"))?;
    let mut cmd = std::process::Command::new("sh");
    cmd.args(["-c", command]).stdin(Stdio::null());
    cmd.stdout(log).stderr(stderr);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn command: {e}"))?;
    let pid = child.id();
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    let p = lp.display();
    Ok(format!(
        "Started background command (pid {pid}) — output: {p}\n\
         Use read_file to inspect the log."
    ))
}

/// Run a shell command with a hard timeout, combining stdout and stderr.
pub async fn bash(cmd: &str, secs: Option<u64>, denied: &[String]) -> Result<String, String> {
    bash_streaming(cmd, secs, denied, None).await
}

/// Run a shell command with a hard timeout, optionally streaming UTF-8 output via `on_chunk`.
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
    let command = validate_cmd(command, denied_extra)?;
    let secs = timeout_secs
        .unwrap_or(DEFAULT_TIMEOUT_SECS)
        .clamp(1, MAX_TIMEOUT_SECS);
    let mut cmd = Command::new("sh");
    cmd.args(["-c", command]).stdin(Stdio::null());
    cmd.stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn command: {e}"))?;
    let (out_buf, err_buf) = (CapBuf::default(), CapBuf::default());
    let (ob, eb) = (out_buf.clone(), err_buf.clone());
    let out_task = child
        .stdout
        .take()
        .map(|r| tokio::spawn(drain_stream(r, ob, on_chunk.clone())));
    let err_task = child
        .stderr
        .take()
        .map(|r| tokio::spawn(drain_stream(r, eb, on_chunk)));
    let collect = || {
        let (out, err) = (buf_string(&out_buf), buf_string(&err_buf));
        match (out.trim().is_empty(), err.trim().is_empty()) {
            (true, true) => String::new(),
            (false, true) => out,
            (true, false) => err,
            (false, false) => format!("{}\n{}", out.trim_end(), err.trim_end()),
        }
    };
    let wait_all = async {
        let status = child.wait().await;
        if let Some(t) = out_task {
            let _ = t.await;
        }
        if let Some(t) = err_task {
            let _ = t.await;
        }
        status
    };
    let clip = |s: &str| crate::utils::clip_head_tail(s.trim_end(), MAX_OUTPUT_CHARS);
    match timeout(Duration::from_secs(secs), wait_all).await {
        Ok(Ok(s)) if s.success() => Ok(clip(&collect())),
        Ok(Ok(s)) => {
            let code = s.code().map_or_else(|| "signal".into(), |c| c.to_string());
            let body = collect();
            Err(clip(&format!(
                "command failed with exit code {code}\n{body}"
            )))
        }
        Ok(Err(e)) => Err(format!("failed to wait for command: {e}")),
        Err(_) => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            let cmd_s = crate::ui::truncate(command, 160);
            let body = collect();
            Err(clip(&format!(
                "command timed out after {secs}s and was killed: {cmd_s}\n{body}"
            )))
        }
    }
}

fn buf_string(buf: &CapBuf) -> String {
    let Ok(g) = buf.lock() else {
        return String::new();
    };
    let mut text = String::from_utf8_lossy(&g.0).into_owned();
    if g.1 {
        text.push_str("\n… (stream truncated at 512 KiB)");
    }
    text
}

async fn drain_stream<R: AsyncRead + Unpin + Send + 'static>(
    mut reader: R,
    buf: CapBuf,
    on_chunk: Option<BashChunkHandler>,
) {
    let (mut tmp, mut pending) = ([0u8; 4096], Vec::new());
    while let Ok(n @ 1..) = reader.read(&mut tmp).await {
        let slice = &tmp[..n];
        if let Ok(mut g) = buf.lock() {
            let rem = MAX_STREAM_BYTES.saturating_sub(g.0.len());
            g.0.extend_from_slice(&slice[..slice.len().min(rem)]);
            g.1 |= slice.len() > rem;
        }
        let Some(cb) = &on_chunk else { continue };
        pending.extend_from_slice(slice);
        loop {
            match std::str::from_utf8(&pending) {
                Ok(v) => {
                    if !v.is_empty() {
                        cb(v);
                    }
                    pending.clear();
                    break;
                }
                Err(err) => {
                    let k = err.valid_up_to();
                    if k > 0 {
                        if let Ok(v) = std::str::from_utf8(&pending[..k]) {
                            cb(v);
                        }
                        pending.drain(..k);
                    }
                    let Some(bad) = err.error_len() else { break };
                    cb(&String::from_utf8_lossy(&pending[..bad]));
                    pending.drain(..bad);
                }
            }
        }
    }
    if !pending.is_empty()
        && let Some(cb) = &on_chunk
    {
        cb(&String::from_utf8_lossy(&pending));
    }
}

pub(crate) fn check_denied(command: &str, denied_extra: &[String]) -> Result<(), String> {
    let first = command.split_whitespace().next().unwrap_or("");
    let name = first.rsplit('/').next().unwrap_or(first);
    if DEFAULT_DENIED.contains(&name) {
        return Err(format!("command '{name}' is blocked for safety"));
    }
    let pat = concat!(
        r"(?i)(?:^|[;&|]\s*|\b(?:sh|bash|env|xargs|nohup|time)\s+",
        r#"(?:-\S+\s+)*(?:[A-Za-z_][A-Za-z0-9_]*=\S+\s+)*[\"']?)"#,
        r"(sudo|su|mkfs|dd|shutdown|reboot|halt)\b"
    );
    let dangerous = Regex::new(pat).expect("valid denylist regex");
    if let Some(caps) = dangerous.captures(command) {
        let m = caps.get(1).map_or("command", |m| m.as_str());
        return Err(format!("command '{m}' is blocked for safety"));
    }
    let bad_rm = name == "rm"
        && command
            .split_whitespace()
            .any(|p| matches!(p, "/" | "~" | "/*"));
    if bad_rm {
        return Err("refusing to delete / or ~".into());
    }
    let hit = denied_extra
        .iter()
        .find(|d| !d.is_empty() && command.contains(d.as_str()));
    if let Some(d) = hit {
        return Err(format!("command blocked by configuration ('{d}')"));
    }
    Ok(())
}
