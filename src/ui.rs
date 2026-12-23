use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

static COLOR: OnceLock<bool> = OnceLock::new();

/// Initialise colour support once at startup.
pub fn init(no_color: bool, config_color: Option<bool>) {
    let enabled = if no_color {
        false
    } else if let Some(force) = config_color {
        force
    } else if std::env::var_os("NO_COLOR").is_some() {
        false
    } else {
        io::stdout().is_terminal()
    };
    let _ = COLOR.set(enabled);
}

fn color() -> bool {
    *COLOR.get().unwrap_or(&false)
}

pub fn paint(text: impl AsRef<str>, code: &str) -> String {
    if color() {
        format!("\x1b[{}m{}\x1b[0m", code, text.as_ref())
    } else {
        text.as_ref().to_string()
    }
}

pub fn bold(text: impl AsRef<str>) -> String {
    paint(text, "1")
}
pub fn dim(text: impl AsRef<str>) -> String {
    paint(text, "90")
}
pub fn cyan(text: impl AsRef<str>) -> String {
    paint(text, "96")
}
pub fn green(text: impl AsRef<str>) -> String {
    paint(text, "92")
}
pub fn yellow(text: impl AsRef<str>) -> String {
    paint(text, "93")
}
pub fn red(text: impl AsRef<str>) -> String {
    paint(text, "91")
}
pub fn magenta(text: impl AsRef<str>) -> String {
    paint(text, "95")
}

pub fn info(message: impl AsRef<str>) {
    println!("{}", dim(message.as_ref()));
}

pub fn warn(message: impl AsRef<str>) {
    eprintln!("{} {}", yellow("warning:"), message.as_ref());
}

pub fn error(message: impl AsRef<str>) {
    eprintln!("{} {}", red("error:"), message.as_ref());
}

pub fn banner(model: &str, session_id: &str, cwd: &str, permission: &str) {
    let short_id = &session_id[..session_id.len().min(8)];
    println!(
        "{} {}",
        cyan("termx"),
        dim(format!("v{}", crate::cli::VERSION))
    );
    println!("{}  {}", dim("model"), bold(model),);
    println!(
        "{}  {}  {}  {}",
        dim("session"),
        short_id,
        dim("·"),
        dim(permission)
    );
    println!("{}  {}", dim("cwd"), cwd);
    println!(
        "{}",
        dim("Type /help for commands, !<cmd> for shell, @<file> for context.")
    );
    println!();
}

pub fn format_tool_start(name: &str, summary: &str) -> String {
    if summary.is_empty() {
        format!("{} {}", magenta("▌"), bold(name))
    } else {
        format!("{} {} {}", magenta("▌"), bold(name), dim(summary))
    }
}

pub fn format_tool_telemetry(telemetry: &str) -> String {
    cyan(format!("  {}", telemetry))
}

pub fn format_tool_end(output: &str, is_error: bool) -> String {
    let preview = preview_lines(output, 6);
    if preview.trim().is_empty() {
        return String::new();
    }
    preview
        .lines()
        .map(|line| {
            if is_error {
                red(format!("  {}", line))
            } else {
                dim(format!("  {}", line))
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub fn format_tool_collapsed(
    output: &str,
    is_error: bool,
    duration_ms: u128,
    telemetry: Option<&str>,
) -> String {
    if is_error {
        return format_tool_end(output, true);
    }
    if let Some(badge) = telemetry {
        return format!("  {} {}", green("✓"), cyan(badge));
    }
    let lines = output.lines().count();
    let bytes = output.len();
    let size = if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    };
    let time = if duration_ms >= 1000 {
        format!(" · {:.1}s", duration_ms as f64 / 1000.0)
    } else if duration_ms > 0 {
        format!(" · {}ms", duration_ms)
    } else {
        String::new()
    };
    format!(
        "  {} {}",
        green("✓"),
        dim(format!("{} lines · {}{} (/expand)", lines, size, time))
    )
}

/// Format a streaming reasoning/thinking delta in dim italic when color is enabled.
pub fn format_reasoning_delta(text: &str) -> String {
    paint(text, "2;3")
}

/// Format live bash stdout/stderr output lines cleanly indented with a dim bar.
pub fn format_stream_chunk(chunk: &str) -> String {
    if chunk.is_empty() {
        return String::new();
    }
    let prefix = dim("  │ ");
    let trailing_newline = chunk.ends_with('\n');
    let mut out = chunk
        .lines()
        .map(|line| format!("{}{}", prefix, line))
        .collect::<Vec<_>>()
        .join("\n");
    if trailing_newline {
        out.push('\n');
    }
    out
}

/// Format a compact subagent activity event line.
pub fn format_subagent_event(label: &str, detail: &str) -> String {
    if detail.is_empty() {
        format!("  {} {}", dim("↳"), cyan(format!("[{}]", label)))
    } else {
        format!(
            "  {} {} {}",
            dim("↳"),
            cyan(format!("[{}]", label)),
            dim(detail)
        )
    }
}

/// Summarise tool arguments for the console.
pub fn args_summary(name: &str, args: &serde_json::Value) -> String {
    let get = |key: &str| args.get(key).and_then(|v| v.as_str()).unwrap_or("");
    match name {
        "bash" | "run_shell" => truncate(get("command"), 90),
        "read_file" | "write_file" | "edit_file" | "insert_in_file" | "list_dir" => {
            truncate(get("path"), 90)
        }
        "grep" | "search_in_files" => {
            let path = get("path");
            format!(
                "{} {}",
                truncate(get("pattern"), 60),
                dim(if path.is_empty() { "." } else { path })
            )
        }
        "glob" => format!("{} {}", truncate(get("pattern"), 60), dim(get("path"))),
        "webfetch" => truncate(get("url"), 90),
        "websearch" | "search_tools" => truncate(get("query"), 80),
        "oracle" | "ask_orackle" => truncate(get("query"), 80),
        "lsp" => format!("{} {}", get("action"), truncate(get("path"), 60)),
        "execute_nu" => truncate(get("code"), 90),
        "skill" => {
            let id = args
                .get("id")
                .or_else(|| args.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            truncate(id, 40)
        }
        "apply_patch" => {
            let first = args
                .get("patch")
                .and_then(|v| v.as_str())
                .and_then(|p| {
                    p.lines()
                        .find(|l| l.trim_start().starts_with("*** ") && !l.starts_with("*** Begin"))
                        .map(|l| l.trim().to_string())
                })
                .unwrap_or_default();
            truncate(&first, 80)
        }
        "task" => format!(
            "{} · {} · {}",
            truncate(get("subagent_type"), 20),
            truncate(get("description"), 40),
            truncate(get("prompt"), 80)
        ),
        "todowrite" => {
            let count = args
                .get("todos")
                .and_then(|v| v.as_array())
                .map(|a| a.len())
                .unwrap_or(0);
            format!("{} items", count)
        }
        _ => String::new(),
    }
}

pub fn truncate(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max).collect();
    out.push('…');
    out
}

pub fn preview_lines(text: &str, max: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= max {
        return text.to_string();
    }
    let mut out = lines[..max].join("\n");
    out.push_str(&format!("\n… ({} more lines)", lines.len() - max));
    out
}

pub fn format_usage(usage: &crate::types::Usage) -> String {
    if usage.is_zero() {
        return "n/a".to_string();
    }
    format!(
        "{} in / {} out / {} total ({} requests)",
        usage.prompt_tokens, usage.completion_tokens, usage.total_tokens, usage.requests
    )
}

/// Format token usage including optional prompt-cache counters and context utilization percentage.
#[allow(clippy::too_many_arguments)]
pub fn format_usage_detailed(
    prompt: u64,
    completion: u64,
    total: u64,
    requests: u64,
    cache_read: u64,
    cache_write: u64,
    context_pct: Option<u8>,
) -> String {
    if prompt == 0
        && completion == 0
        && total == 0
        && requests == 0
        && cache_read == 0
        && cache_write == 0
    {
        return "n/a".to_string();
    }
    let mut out = format!(
        "{} in / {} out / {} total ({} requests)",
        prompt, completion, total, requests
    );
    if cache_read > 0 || cache_write > 0 {
        let mut cache_parts = Vec::new();
        if cache_read > 0 {
            cache_parts.push(format!("{} read", cache_read));
        }
        if cache_write > 0 {
            cache_parts.push(format!("{} write", cache_write));
        }
        out.push_str(&format!(" · cache {}", cache_parts.join(" / ")));
    }
    if let Some(pct) = context_pct {
        out.push_str(&format!(" · ctx {}%", pct));
    }
    out
}

pub fn clear_screen() {
    print!("\x1b[2J\x1b[H");
    let _ = io::stdout().flush();
}

/// Live braille terminal spinner that pauses cleanly around streamed output.
pub struct Loader {
    active: AtomicBool,
    stop: AtomicBool,
    tty: bool,
    label: Mutex<String>,
    started: Mutex<Instant>,
}

impl Loader {
    /// Start a spinner task when `enabled && stdout.is_terminal()`.
    /// Pass an empty `initial_label` to create the loader paused until [`Self::set_label`].
    pub fn start(enabled: bool, initial_label: &str) -> Arc<Self> {
        let tty = enabled && io::stdout().is_terminal();
        let active = !initial_label.is_empty();
        let loader = Arc::new(Self {
            active: AtomicBool::new(active),
            stop: AtomicBool::new(false),
            tty,
            label: Mutex::new(initial_label.to_string()),
            started: Mutex::new(Instant::now()),
        });
        if tty && let Ok(handle) = tokio::runtime::Handle::try_current() {
            let weak = Arc::downgrade(&loader);
            handle.spawn(async move {
                let mut tick = tokio::time::interval(Duration::from_millis(80));
                let mut idx = 0usize;
                loop {
                    tick.tick().await;
                    let Some(loader) = weak.upgrade() else {
                        break;
                    };
                    if loader.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    if !loader.active.load(Ordering::Relaxed) {
                        continue;
                    }
                    let frame = SPINNER_FRAMES[idx % SPINNER_FRAMES.len()];
                    idx = idx.wrapping_add(1);
                    let label = loader.label.lock().map(|g| g.clone()).unwrap_or_default();
                    let secs = loader
                        .started
                        .lock()
                        .map(|s| s.elapsed().as_secs_f64())
                        .unwrap_or(0.0);
                    let line = if secs >= 2.0 {
                        format!(
                            "\r\x1b[2K{} {} {}",
                            cyan(frame),
                            dim(label),
                            dim(format!("{:.1}s", secs))
                        )
                    } else {
                        format!("\r\x1b[2K{} {}", cyan(frame), dim(label))
                    };
                    print!("{}", line);
                    let _ = io::stdout().flush();
                }
            });
        }
        loader
    }

    /// Update the spinner label and resume displaying if paused.
    pub fn set_label(&self, label: &str) {
        if self.stop.load(Ordering::Relaxed) {
            return;
        }
        if let Ok(mut g) = self.label.lock() {
            *g = label.to_string();
        }
        if !self.active.swap(true, Ordering::SeqCst)
            && let Ok(mut s) = self.started.lock()
        {
            *s = Instant::now();
        }
    }

    /// Pause the spinner and immediately clear the terminal line.
    pub fn pause(&self) {
        if self.active.swap(false, Ordering::SeqCst) && self.tty {
            print!("\r\x1b[2K");
            let _ = io::stdout().flush();
        }
    }

    /// Stop the spinner task permanently and clear the terminal line.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.pause();
    }
}

impl Drop for Loader {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if *self.active.get_mut() && self.tty {
            print!("\r\x1b[2K");
            let _ = io::stdout().flush();
        }
    }
}
