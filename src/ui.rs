use std::io::{self, IsTerminal, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

const SPINNER_FRAMES: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
static COLOR: OnceLock<bool> = OnceLock::new();

pub fn init(no_color: bool, config_color: Option<bool>) {
    let tty = || std::env::var_os("NO_COLOR").is_none() && io::stdout().is_terminal();
    let _ = COLOR.set(!no_color && config_color.unwrap_or_else(tty));
}
pub fn paint(text: impl AsRef<str>, code: &str) -> String {
    let (s, on) = (text.as_ref(), *COLOR.get().unwrap_or(&false));
    let colored = on.then(|| format!("\x1b[{code}m{s}\x1b[0m"));
    colored.unwrap_or_else(|| s.into())
}
macro_rules! colors {
    ($($f:ident => $c:expr),* $(,)?) => { $(pub fn $f(t: impl AsRef<str>) -> String { paint(t, $c) })* };
}
colors!(bold => "1", dim => "90", cyan => "96", green => "92", yellow => "93", red => "91", magenta => "95");

pub fn info(m: impl AsRef<str>) {
    println!("{}", dim(m.as_ref()));
}
pub fn warn(m: impl AsRef<str>) {
    eprintln!("{} {}", yellow("warning:"), m.as_ref());
}
pub fn error(m: impl AsRef<str>) {
    eprintln!("{} {}", red("error:"), m.as_ref());
}
pub fn banner(model: &str, sid: &str, cwd: &str, perm: &str) {
    let id = &sid[..sid.len().min(8)];
    let ver = dim(format!("v{}", crate::cli::VERSION));
    let tip = dim("Type /help for commands, !<cmd> for shell, @<file> for context.");
    let (m, s, p, c) = (bold(model), dim("session"), dim(perm), dim("cwd"));
    let (hd, ml, dot) = (cyan("termx"), dim("model"), dim("·"));
    println!("{hd} {ver}\n{ml}  {m}\n{s}  {id}  {dot}  {p}\n{c}  {cwd}\n{tip}\n");
}
fn opt_dim(h: String, t: &str) -> String {
    let s = (!t.is_empty()).then(|| format!("{h} {}", dim(t)));
    s.unwrap_or(h)
}
pub fn format_tool_start(name: &str, summary: &str) -> String {
    opt_dim(format!("{} {}", magenta("▌"), bold(name)), summary)
}
pub fn format_tool_telemetry(telemetry: &str) -> String {
    cyan(format!("  {telemetry}"))
}
pub fn format_tool_end(output: &str, is_error: bool) -> String {
    let (p, f) = (preview_lines(output, 6), if is_error { red } else { dim });
    let ls: Vec<_> = p.lines().map(|l| f(format!("  {l}"))).collect();
    let res = (!p.trim().is_empty()).then(|| ls.join("\n"));
    res.unwrap_or_default()
}
pub fn format_tool_collapsed(out: &str, err: bool, ms: u128, tel: Option<&str>) -> String {
    match (err, tel) {
        (true, _) => format_tool_end(out, true),
        (_, Some(b)) => format!("  {} {}", green("✓"), cyan(b)),
        _ => {
            let (b, kb) = (out.len(), out.len() as f64 / 1024.0);
            let sz = (b >= 1024).then(|| format!("{kb:.1} KB"));
            let sz = sz.unwrap_or_else(|| format!("{b} B"));
            let t = match ms {
                d if d >= 1000 => format!(" · {:.1}s", d as f64 / 1000.0),
                d if d > 0 => format!(" · {d}ms"),
                _ => String::new(),
            };
            let meta = format!("{} lines · {sz}{t} (/expand)", out.lines().count());
            format!("  {} {}", green("✓"), dim(meta))
        }
    }
}
pub fn format_reasoning_delta(text: &str) -> String {
    paint(text, "2;3")
}
pub fn format_stream_chunk(chunk: &str) -> String {
    let (p, nl) = (dim("  │ "), if chunk.ends_with('\n') { "\n" } else { "" });
    let ls: Vec<_> = chunk.lines().map(|l| format!("{p}{l}")).collect();
    let res = (!chunk.is_empty()).then(|| format!("{}{nl}", ls.join("\n")));
    res.unwrap_or_default()
}
pub fn format_subagent_event(label: &str, detail: &str) -> String {
    let tag = cyan(format!("[{label}]"));
    opt_dim(format!("  {} {tag}", dim("↳")), detail)
}
pub fn args_summary(name: &str, args: &serde_json::Value) -> String {
    let g = |k| args[k].as_str().unwrap_or("");
    let t = |k, n| truncate(g(k), n);
    let g0 = |k, fb| Some(g(k)).filter(|s| !s.is_empty()).unwrap_or(fb);
    let skill_id = args.get("id").unwrap_or(&args["name"]);
    match name {
        "bash" | "run_shell" => t("command", 90),
        "read_file" | "write_file" | "edit_file" | "insert_in_file" | "list_dir" => t("path", 90),
        "grep" | "search_in_files" => format!("{} {}", t("pattern", 60), dim(g0("path", "."))),
        "glob" => format!("{} {}", t("pattern", 60), dim(g("path"))),
        "webfetch" => t("url", 90),
        "websearch" | "search_tools" | "oracle" | "ask_orackle" => t("query", 80),
        "lsp" => format!("{} {}", g("action"), t("path", 60)),
        "execute_nu" => t("code", 90),
        "skill" => truncate(skill_id.as_str().unwrap_or(""), 40),
        "apply_patch" => {
            let f = |l: &&str| l.trim_start().starts_with("*** ") && !l.starts_with("*** Begin");
            truncate(g("patch").lines().find(f).map_or("", str::trim), 80)
        }
        "task" => {
            let a = t("subagent_type", 20);
            format!("{a} · {} · {}", t("description", 40), t("prompt", 80))
        }
        "todowrite" => format!("{} items", args["todos"].as_array().map_or(0, Vec::len)),
        _ => String::new(),
    }
}
pub fn truncate(s: &str, max: usize) -> String {
    let cut = || format!("{}…", s.chars().take(max).collect::<String>());
    let res = (s.chars().count() > max).then(cut);
    res.unwrap_or_else(|| s.into())
}
pub fn preview_lines(s: &str, max: usize) -> String {
    let ls: Vec<_> = s.lines().collect();
    let (n, h) = (ls.len(), || ls[..max].join("\n"));
    let cut = (n > max).then(|| format!("{}\n… ({} more lines)", h(), n - max));
    cut.unwrap_or_else(|| s.into())
}
pub fn format_usage(u: &crate::types::Usage) -> String {
    let (p, c) = (u.prompt_tokens, u.completion_tokens);
    let d = || format_usage_detailed(p, c, u.total_tokens, u.requests, 0, 0, None);
    (!u.is_zero()).then(d).unwrap_or_else(|| "n/a".into())
}
#[allow(clippy::too_many_arguments)]
pub fn format_usage_detailed(
    p: u64,
    c: u64,
    t: u64,
    r: u64,
    cr: u64,
    cw: u64,
    ctx: Option<u8>,
) -> String {
    if [p, c, t, r, cr, cw] == [0; 6] {
        return "n/a".into();
    }
    let cache = match (cr > 0, cw > 0) {
        (true, true) => format!(" · cache {cr} read / {cw} write"),
        (true, false) => format!(" · cache {cr} read"),
        (false, true) => format!(" · cache {cw} write"),
        _ => String::new(),
    };
    let cstr = ctx.map_or(String::new(), |pct| format!(" · ctx {pct}%"));
    format!("{p} in / {c} out / {t} total ({r} requests){cache}{cstr}")
}
pub fn clear_screen() {
    print!("\x1b[2J\x1b[H");
    let _ = io::stdout().flush();
}

/// Live braille terminal spinner that pauses cleanly around streamed output.
pub struct Loader(AtomicBool, AtomicBool, bool, Mutex<(String, Instant)>);
impl Loader {
    pub fn start(enabled: bool, label: &str) -> Arc<Self> {
        let tty = enabled && io::stdout().is_terminal();
        let (a, s) = (AtomicBool::new(!label.is_empty()), AtomicBool::new(false));
        let loader = Arc::new(Self(a, s, tty, Mutex::new((label.into(), Instant::now()))));
        if tty && let Ok(handle) = tokio::runtime::Handle::try_current() {
            let weak = Arc::downgrade(&loader);
            handle.spawn(async move {
                let (mut tick, mut i) = (tokio::time::interval(Duration::from_millis(80)), 0usize);
                loop {
                    tick.tick().await;
                    let Some(l) = weak.upgrade().filter(|l| !l.1.load(Ordering::Relaxed)) else {
                        break;
                    };
                    if !l.0.load(Ordering::Relaxed) {
                        continue;
                    }
                    let f = SPINNER_FRAMES[i % SPINNER_FRAMES.len()];
                    i = i.wrapping_add(1);
                    let (lbl, s) = match l.3.lock() {
                        Ok(g) => (g.0.clone(), g.1.elapsed().as_secs_f64()),
                        _ => (String::new(), 0.0),
                    };
                    let ts = dim(format!("{s:.1}s"));
                    let suf = if s >= 2.0 {
                        format!(" {ts}")
                    } else {
                        String::new()
                    };
                    print!("\r\x1b[2K{} {}{suf}", cyan(f), dim(lbl));
                    let _ = io::stdout().flush();
                }
            });
        }
        loader
    }
    fn clear_line(&self) {
        if self.2 {
            print!("\r\x1b[2K");
            let _ = io::stdout().flush();
        }
    }
    pub fn set_label(&self, label: &str) {
        if self.1.load(Ordering::Relaxed) {
            return;
        }
        let reset = !self.0.swap(true, Ordering::SeqCst);
        if let Ok(mut g) = self.3.lock() {
            g.0 = label.into();
            if reset {
                g.1 = Instant::now();
            }
        }
    }
    pub fn pause(&self) {
        if self.0.swap(false, Ordering::SeqCst) {
            self.clear_line();
        }
    }
    pub fn stop(&self) {
        self.1.store(true, Ordering::SeqCst);
        self.pause();
    }
}
impl Drop for Loader {
    fn drop(&mut self) {
        self.1.store(true, Ordering::SeqCst);
        if *self.0.get_mut() {
            self.clear_line();
        }
    }
}
