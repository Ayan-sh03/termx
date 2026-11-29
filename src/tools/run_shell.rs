use std::process::{Command, Stdio};
use std::time::Duration;

use wait_timeout::ChildExt;

#[allow(dead_code)]
const TIMEOUT_SECONDS: u64 = 30;

/// Synchronous shell helper retained for the legacy `run_shell` tool and tests.
#[allow(dead_code)]
pub fn run_shell(command: &str) -> Result<String, String> {
    let command = command.trim();
    if command.is_empty() {
        return Err("empty command".to_string());
    }
    super::bash::check_denied(command, &[])?;

    let mut child = Command::new("sh")
        .arg("-c")
        .arg(command)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn: {}", e))?;

    match child
        .wait_timeout(Duration::from_secs(TIMEOUT_SECONDS))
        .map_err(|e| format!("wait error: {}", e))?
    {
        Some(status) => {
            let output = child
                .wait_with_output()
                .map_err(|e| format!("failed to read output: {}", e))?;
            let stdout = String::from_utf8_lossy(&output.stdout).to_string();
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            if status.success() {
                Ok(format!("{}{}", stdout, stderr).trim_end().to_string())
            } else {
                Err(format!(
                    "command failed with exit code {}\n{}{}",
                    status.code().unwrap_or(-1),
                    stdout,
                    stderr
                )
                .trim_end()
                .to_string())
            }
        }
        None => {
            let _ = child.kill();
            let _ = child.wait();
            Err(format!(
                "command timed out after {} seconds",
                TIMEOUT_SECONDS
            ))
        }
    }
}
