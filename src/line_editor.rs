//! Pure Rust Unix raw-mode REPL line editor with history, multiline editing,
//! bracketed paste, and `/` command + `@` path tab completion.

use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

const MAX_HISTORY: usize = 500;
const CONTINUATION_PROMPT: &str = "  ";
const BRACKETED_PASTE_ENABLE: &str = "\x1b[?2004h";
const BRACKETED_PASTE_DISABLE: &str = "\x1b[?2004l";
const PASTE_START: &[u8] = b"200~";
const PASTE_END: &[u8] = b"\x1b[201~";

/// Outcome of reading a line from the terminal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadOutcome {
    Line(String),
    /// User pressed Ctrl+C.
    Interrupted,
    /// User pressed Ctrl+D on an empty buffer, or stdin reached EOF.
    Eof,
}

/// Interactive line editor with persistent history and tab completion.
pub struct LineEditor {
    history_path: Option<PathBuf>,
    history: Vec<String>,
    history_idx: Option<usize>,
    draft: String,
    commands: Vec<String>,
    last_tab_snapshot: Option<String>,
}

impl LineEditor {
    /// Create a new editor, loading deduplicated history from `history_path` if present.
    pub fn new(history_path: Option<PathBuf>, commands: Vec<String>) -> Self {
        let history = history_path
            .as_deref()
            .map(load_history)
            .unwrap_or_default();
        Self {
            history_path,
            history,
            history_idx: None,
            draft: String::new(),
            commands,
            last_tab_snapshot: None,
        }
    }

    /// Replace the list of slash commands available for tab completion.
    pub fn set_commands(&mut self, commands: Vec<String>) {
        self.commands = commands;
    }

    /// Append a line to in-memory history and persist it if a history path is configured.
    pub fn add_history(&mut self, line: &str) {
        if line.trim().is_empty() {
            return;
        }
        if self.history.last().map(|s| s.as_str()) == Some(line) {
            return;
        }
        self.history.push(line.to_string());
        if self.history.len() > MAX_HISTORY {
            let overflow = self.history.len() - MAX_HISTORY;
            self.history.drain(0..overflow);
        }
        if let Some(path) = &self.history_path {
            let _ = append_history_entry(path, line);
        }
    }

    /// Read a line from stdin using raw mode on Unix TTYs, falling back to `BufRead::read_line`.
    pub fn read_line(&mut self, prompt: &str) -> io::Result<ReadOutcome> {
        self.reset_history_nav();
        self.last_tab_snapshot = None;

        #[cfg(unix)]
        if io::stdin().is_terminal() && io::stdout().is_terminal() {
            return self.read_line_raw(prompt);
        }

        read_line_fallback(prompt)
    }

    fn reset_history_nav(&mut self) {
        self.history_idx = None;
        self.draft.clear();
    }

    fn history_prev(&mut self, buf: &mut EditBuffer) -> bool {
        if self.history.is_empty() {
            return false;
        }
        let next_idx = match self.history_idx {
            None => {
                self.draft = buf.as_str().to_string();
                self.history.len() - 1
            }
            Some(0) => return false,
            Some(idx) => idx - 1,
        };
        self.history_idx = Some(next_idx);
        buf.replace(&self.history[next_idx]);
        true
    }

    fn history_next(&mut self, buf: &mut EditBuffer) -> bool {
        let Some(idx) = self.history_idx else {
            return false;
        };
        if idx + 1 < self.history.len() {
            let next_idx = idx + 1;
            self.history_idx = Some(next_idx);
            buf.replace(&self.history[next_idx]);
        } else {
            self.history_idx = None;
            let draft = self.draft.clone();
            buf.replace(&draft);
        }
        true
    }

    #[cfg(unix)]
    fn read_line_raw(&mut self, prompt: &str) -> io::Result<ReadOutcome> {
        let _guard = RawModeGuard::enter(libc::STDIN_FILENO)?;
        let stdin = io::stdin();
        let mut stdin_lock = stdin.lock();
        let mut stdout = io::stdout();
        let mut buf = EditBuffer::new();
        let mut state = RenderState::default();

        render_buffer(&mut stdout, prompt, &buf, &mut state)?;

        loop {
            let Some(key) = read_key(&mut stdin_lock)? else {
                write_crlf(&mut stdout)?;
                return Ok(ReadOutcome::Eof);
            };

            if key != Key::Tab {
                self.last_tab_snapshot = None;
            }

            match key {
                Key::Char(ch) => {
                    buf.insert_char(ch);
                }
                Key::Paste(text) => {
                    buf.insert_str(&text);
                }
                Key::AltEnter => {
                    buf.insert_char('\n');
                }
                Key::Enter => {
                    if buf.take_trailing_continuation() {
                        // Line ended with `\`: replaced with newline and continue editing.
                    } else {
                        // Move cursor to end before printing final newline.
                        buf.move_end();
                        render_buffer(&mut stdout, prompt, &buf, &mut state)?;
                        write_crlf(&mut stdout)?;
                        return Ok(ReadOutcome::Line(buf.text));
                    }
                }
                Key::Backspace => {
                    buf.backspace();
                }
                Key::Delete => {
                    buf.delete();
                }
                Key::CtrlD => {
                    if buf.is_empty() {
                        write_crlf(&mut stdout)?;
                        return Ok(ReadOutcome::Eof);
                    }
                    buf.delete();
                }
                Key::CtrlC => {
                    buf.move_end();
                    render_buffer(&mut stdout, prompt, &buf, &mut state)?;
                    write_crlf(&mut stdout)?;
                    return Ok(ReadOutcome::Interrupted);
                }
                Key::Left => {
                    buf.move_left();
                }
                Key::Right => {
                    buf.move_right();
                }
                Key::Home => {
                    buf.move_home();
                }
                Key::End => {
                    buf.move_end();
                }
                Key::Up => {
                    self.history_prev(&mut buf);
                }
                Key::Down => {
                    self.history_next(&mut buf);
                }
                Key::CtrlU => {
                    buf.clear_to_start();
                }
                Key::CtrlK => {
                    buf.clear_to_end();
                }
                Key::CtrlW => {
                    buf.delete_prev_word();
                }
                Key::CtrlL => {
                    stdout.write_all(b"\x1b[2J\x1b[H")?;
                    state = RenderState::default();
                }
                Key::Tab => {
                    if let Some(candidates) = self.apply_tab_completion(&mut buf) {
                        buf.move_end();
                        render_buffer(&mut stdout, prompt, &buf, &mut state)?;
                        write_crlf(&mut stdout)?;
                        let listing = candidates.join("  ");
                        stdout.write_all(listing.as_bytes())?;
                        write_crlf(&mut stdout)?;
                        state = RenderState::default();
                    }
                }
                Key::Unknown => {}
            }

            render_buffer(&mut stdout, prompt, &buf, &mut state)?;
        }
    }

    /// Attempt tab completion at the current cursor position.
    /// Returns `Some(candidates)` when multiple candidates should be listed below the prompt.
    #[cfg_attr(not(unix), allow(dead_code))]
    fn apply_tab_completion(&mut self, buf: &mut EditBuffer) -> Option<Vec<String>> {
        let (start, end) = buf.current_word_range();
        let token = buf.slice_chars(start, end).to_string();

        let result = if start == 0 && token.starts_with('/') {
            complete_command(&token, &self.commands)
        } else if token.starts_with('@') {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            complete_path(&token, &cwd)
        } else {
            CompletionResult::None
        };

        match result {
            CompletionResult::None => None,
            CompletionResult::Single(replacement) => {
                buf.replace_char_range(start, end, &replacement);
                self.last_tab_snapshot = None;
                None
            }
            CompletionResult::Multiple { common, candidates } => {
                if common.chars().count() > token.chars().count() {
                    buf.replace_char_range(start, end, &common);
                    self.last_tab_snapshot = Some(buf.as_str().to_string());
                    None
                } else {
                    self.last_tab_snapshot = Some(buf.as_str().to_string());
                    Some(candidates)
                }
            }
        }
    }
}

/// UTF-8 safe editable text buffer indexed by Unicode scalar value (`char`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct EditBuffer {
    text: String,
    cursor: usize,
}

impl EditBuffer {
    fn new() -> Self {
        Self {
            text: String::new(),
            cursor: 0,
        }
    }

    #[cfg(test)]
    fn from_text(text: &str) -> Self {
        let cursor = text.chars().count();
        Self {
            text: text.to_string(),
            cursor,
        }
    }

    fn as_str(&self) -> &str {
        &self.text
    }

    fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    fn char_len(&self) -> usize {
        self.text.chars().count()
    }

    fn byte_index(&self, char_idx: usize) -> usize {
        self.text
            .char_indices()
            .nth(char_idx)
            .map(|(idx, _)| idx)
            .unwrap_or(self.text.len())
    }

    fn slice_chars(&self, start: usize, end: usize) -> &str {
        let s = self.byte_index(start);
        let e = self.byte_index(end);
        &self.text[s..e]
    }

    fn insert_char(&mut self, ch: char) {
        let idx = self.byte_index(self.cursor);
        self.text.insert(idx, ch);
        self.cursor += 1;
    }

    fn insert_str(&mut self, s: &str) {
        let idx = self.byte_index(self.cursor);
        self.text.insert_str(idx, s);
        self.cursor += s.chars().count();
    }

    fn backspace(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let end = self.byte_index(self.cursor);
        let start = self.byte_index(self.cursor - 1);
        self.text.drain(start..end);
        self.cursor -= 1;
        true
    }

    fn delete(&mut self) -> bool {
        if self.cursor >= self.char_len() {
            return false;
        }
        let start = self.byte_index(self.cursor);
        let end = self.byte_index(self.cursor + 1);
        self.text.drain(start..end);
        true
    }

    fn move_left(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        self.cursor -= 1;
        true
    }

    fn move_right(&mut self) -> bool {
        if self.cursor >= self.char_len() {
            return false;
        }
        self.cursor += 1;
        true
    }

    fn move_home(&mut self) {
        self.cursor = 0;
    }

    fn move_end(&mut self) {
        self.cursor = self.char_len();
    }

    fn clear_to_start(&mut self) {
        let end = self.byte_index(self.cursor);
        self.text.drain(0..end);
        self.cursor = 0;
    }

    fn clear_to_end(&mut self) {
        let start = self.byte_index(self.cursor);
        self.text.truncate(start);
    }

    fn delete_prev_word(&mut self) -> bool {
        if self.cursor == 0 {
            return false;
        }
        let chars: Vec<char> = self.text.chars().collect();
        let mut new_cursor = self.cursor;
        while new_cursor > 0 && chars[new_cursor - 1].is_whitespace() {
            new_cursor -= 1;
        }
        while new_cursor > 0 && !chars[new_cursor - 1].is_whitespace() {
            new_cursor -= 1;
        }
        let start = self.byte_index(new_cursor);
        let end = self.byte_index(self.cursor);
        self.text.drain(start..end);
        self.cursor = new_cursor;
        true
    }

    fn replace(&mut self, value: &str) {
        self.text.clear();
        self.text.push_str(value);
        self.cursor = self.char_len();
    }

    fn current_word_range(&self) -> (usize, usize) {
        let chars: Vec<char> = self.text.chars().collect();
        let mut start = self.cursor.min(chars.len());
        while start > 0 && !chars[start - 1].is_whitespace() {
            start -= 1;
        }
        let mut end = self.cursor.min(chars.len());
        while end < chars.len() && !chars[end].is_whitespace() {
            end += 1;
        }
        (start, end)
    }

    fn replace_char_range(&mut self, start_char: usize, end_char: usize, replacement: &str) {
        let start = self.byte_index(start_char);
        let end = self.byte_index(end_char);
        self.text.replace_range(start..end, replacement);
        self.cursor = start_char + replacement.chars().count();
    }

    fn take_trailing_continuation(&mut self) -> bool {
        if !self.text.ends_with('\\') {
            return false;
        }
        self.text.pop();
        self.text.push('\n');
        self.cursor = self.char_len();
        true
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum CompletionResult {
    None,
    Single(String),
    Multiple {
        common: String,
        candidates: Vec<String>,
    },
}

fn complete_command(token: &str, commands: &[String]) -> CompletionResult {
    let mut matches: Vec<String> = commands
        .iter()
        .map(|cmd| {
            if cmd.starts_with('/') {
                cmd.clone()
            } else {
                format!("/{cmd}")
            }
        })
        .filter(|cmd| cmd.starts_with(token))
        .collect();
    matches.sort();
    matches.dedup();
    finalize_completion(matches)
}

fn complete_path(token: &str, cwd: &Path) -> CompletionResult {
    let raw = token.strip_prefix('@').unwrap_or(token);
    let (dir_prefix, name_prefix) = match raw.rfind('/') {
        Some(pos) => (&raw[..=pos], &raw[pos + 1..]),
        None => ("", raw),
    };

    let search_dir = if dir_prefix.is_empty() {
        cwd.to_path_buf()
    } else {
        cwd.join(dir_prefix)
    };

    let Ok(entries) = fs::read_dir(&search_dir) else {
        return CompletionResult::None;
    };

    let mut matches = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str == ".git" || name_str == "target" {
            continue;
        }
        if !name_str.starts_with(name_prefix) {
            continue;
        }
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let mut candidate = format!("@{dir_prefix}{name_str}");
        if is_dir {
            candidate.push('/');
        }
        matches.push(candidate);
    }

    matches.sort();
    matches.dedup();
    finalize_completion(matches)
}

fn finalize_completion(mut matches: Vec<String>) -> CompletionResult {
    match matches.len() {
        0 => CompletionResult::None,
        1 => CompletionResult::Single(matches.pop().unwrap_or_default()),
        _ => {
            let common = longest_common_prefix(&matches);
            CompletionResult::Multiple {
                common,
                candidates: matches,
            }
        }
    }
}

fn longest_common_prefix(items: &[String]) -> String {
    let Some(first) = items.first() else {
        return String::new();
    };
    let mut prefix: Vec<char> = first.chars().collect();
    for item in &items[1..] {
        let mut shared = 0;
        for (a, b) in prefix.iter().zip(item.chars()) {
            if *a == b {
                shared += 1;
            } else {
                break;
            }
        }
        prefix.truncate(shared);
        if prefix.is_empty() {
            break;
        }
    }
    prefix.into_iter().collect()
}

fn escape_history_entry(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    for ch in line.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn unescape_history_entry(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn load_history(path: &Path) -> Vec<String> {
    let Ok(content) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for raw_line in content.lines() {
        if raw_line.trim().is_empty() {
            continue;
        }
        let decoded = unescape_history_entry(raw_line);
        if decoded.trim().is_empty() {
            continue;
        }
        if entries.last().map(|s: &String| s.as_str()) == Some(decoded.as_str()) {
            continue;
        }
        entries.push(decoded);
    }
    if entries.len() > MAX_HISTORY {
        let overflow = entries.len() - MAX_HISTORY;
        entries.drain(0..overflow);
    }
    entries
}

fn append_history_entry(path: &Path, line: &str) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{}", escape_history_entry(line))
}

fn read_line_fallback(prompt: &str) -> io::Result<ReadOutcome> {
    print!("{prompt}");
    io::stdout().flush()?;
    let mut line = String::new();
    let n = io::stdin().lock().read_line(&mut line)?;
    if n == 0 {
        return Ok(ReadOutcome::Eof);
    }
    while line.ends_with('\n') || line.ends_with('\r') {
        line.pop();
    }
    Ok(ReadOutcome::Line(line))
}

#[cfg(unix)]
#[derive(Debug, Default)]
struct RenderState {
    cursor_row: usize,
}

#[cfg(unix)]
fn visible_width(text: &str) -> usize {
    let mut width = 0;
    let mut in_escape = false;
    for ch in text.chars() {
        if in_escape {
            if ch.is_ascii_alphabetic() {
                in_escape = false;
            }
            continue;
        }
        if ch == '\x1b' {
            in_escape = true;
            continue;
        }
        width += 1;
    }
    width
}

#[cfg(unix)]
fn write_crlf(stdout: &mut io::Stdout) -> io::Result<()> {
    stdout.write_all(b"\r\n")?;
    stdout.flush()
}

#[cfg(unix)]
fn render_buffer(
    stdout: &mut io::Stdout,
    prompt: &str,
    buf: &EditBuffer,
    state: &mut RenderState,
) -> io::Result<()> {
    if state.cursor_row > 0 {
        write!(stdout, "\x1b[{}A", state.cursor_row)?;
    }
    stdout.write_all(b"\r\x1b[J")?;

    let mut total_rows = 1usize;
    stdout.write_all(prompt.as_bytes())?;
    for part in buf.as_str().split('\n') {
        if total_rows > 1 {
            stdout.write_all(b"\r\n")?;
            stdout.write_all(CONTINUATION_PROMPT.as_bytes())?;
        }
        stdout.write_all(part.as_bytes())?;
        total_rows += 1;
    }
    total_rows -= 1;

    let before_cursor = &buf.text[..buf.byte_index(buf.cursor)];
    let cursor_row = before_cursor.matches('\n').count();
    let line_prefix_width = if cursor_row == 0 {
        visible_width(prompt)
    } else {
        CONTINUATION_PROMPT.chars().count()
    };
    let tail = before_cursor.rsplit('\n').next().unwrap_or("");
    let cursor_col = line_prefix_width + tail.chars().count();

    let rows_from_bottom = total_rows.saturating_sub(1 + cursor_row);
    if rows_from_bottom > 0 {
        write!(stdout, "\x1b[{}A", rows_from_bottom)?;
    }
    stdout.write_all(b"\r")?;
    if cursor_col > 0 {
        write!(stdout, "\x1b[{}C", cursor_col)?;
    }
    stdout.flush()?;

    state.cursor_row = cursor_row;
    Ok(())
}

#[cfg(unix)]
#[derive(Debug, PartialEq, Eq)]
enum Key {
    Char(char),
    Paste(String),
    Enter,
    AltEnter,
    Backspace,
    Delete,
    Tab,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    CtrlC,
    CtrlD,
    CtrlK,
    CtrlL,
    CtrlU,
    CtrlW,
    Unknown,
}

#[cfg(unix)]
struct RawModeGuard {
    fd: libc::c_int,
    original: libc::termios,
}

#[cfg(unix)]
impl RawModeGuard {
    fn enter(fd: libc::c_int) -> io::Result<Self> {
        let mut original = std::mem::MaybeUninit::<libc::termios>::uninit();
        if unsafe { libc::tcgetattr(fd, original.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let original = unsafe { original.assume_init() };
        let mut raw = original;
        raw.c_iflag &= !(libc::BRKINT | libc::ICRNL | libc::INPCK | libc::ISTRIP | libc::IXON);
        raw.c_lflag &= !(libc::ECHO | libc::ICANON | libc::IEXTEN | libc::ISIG);
        raw.c_cc[libc::VMIN] = 1;
        raw.c_cc[libc::VTIME] = 0;

        if unsafe { libc::tcsetattr(fd, libc::TCSAFLUSH, &raw) } != 0 {
            return Err(io::Error::last_os_error());
        }

        let mut stdout = io::stdout();
        let _ = stdout.write_all(BRACKETED_PASTE_ENABLE.as_bytes());
        let _ = stdout.flush();

        Ok(Self { fd, original })
    }
}

#[cfg(unix)]
impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let mut stdout = io::stdout();
        let _ = stdout.write_all(BRACKETED_PASTE_DISABLE.as_bytes());
        let _ = stdout.flush();
        unsafe {
            libc::tcsetattr(self.fd, libc::TCSAFLUSH, &self.original);
        }
    }
}

#[cfg(unix)]
fn read_byte(reader: &mut io::StdinLock<'_>) -> io::Result<Option<u8>> {
    let mut byte = [0u8; 1];
    match reader.read(&mut byte)? {
        0 => Ok(None),
        _ => Ok(Some(byte[0])),
    }
}

#[cfg(unix)]
fn has_pending_byte(timeout_ms: libc::c_int) -> bool {
    let mut pfd = libc::pollfd {
        fd: libc::STDIN_FILENO,
        events: libc::POLLIN,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    rc > 0 && (pfd.revents & libc::POLLIN) != 0
}

#[cfg(unix)]
fn read_key(reader: &mut io::StdinLock<'_>) -> io::Result<Option<Key>> {
    let Some(b) = read_byte(reader)? else {
        return Ok(None);
    };

    let key = match b {
        0x01 => Key::Home,
        0x02 => Key::Left,
        0x03 => Key::CtrlC,
        0x04 => Key::CtrlD,
        0x05 => Key::End,
        0x06 => Key::Right,
        0x08 | 0x7f => Key::Backspace,
        0x09 => Key::Tab,
        0x0a => Key::AltEnter,
        0x0b => Key::CtrlK,
        0x0c => Key::CtrlL,
        0x0d => Key::Enter,
        0x15 => Key::CtrlU,
        0x17 => Key::CtrlW,
        0x1b => read_escape_sequence(reader)?,
        0x20..=0x7e => Key::Char(b as char),
        0xc0..=0xff => read_utf8_char(reader, b)?,
        _ => Key::Unknown,
    };
    Ok(Some(key))
}

#[cfg(unix)]
fn read_utf8_char(reader: &mut io::StdinLock<'_>, first: u8) -> io::Result<Key> {
    let width = if first & 0xe0 == 0xc0 {
        2
    } else if first & 0xf0 == 0xe0 {
        3
    } else if first & 0xf8 == 0xf0 {
        4
    } else {
        return Ok(Key::Unknown);
    };

    let mut bytes = [0u8; 4];
    bytes[0] = first;
    for slot in bytes.iter_mut().take(width).skip(1) {
        match read_byte(reader)? {
            Some(next) => *slot = next,
            None => return Ok(Key::Unknown),
        }
    }

    match std::str::from_utf8(&bytes[..width]) {
        Ok(s) => Ok(s.chars().next().map(Key::Char).unwrap_or(Key::Unknown)),
        Err(_) => Ok(Key::Unknown),
    }
}

#[cfg(unix)]
fn read_escape_sequence(reader: &mut io::StdinLock<'_>) -> io::Result<Key> {
    if !has_pending_byte(50) {
        return Ok(Key::Unknown);
    }
    let Some(next) = read_byte(reader)? else {
        return Ok(Key::Unknown);
    };
    match next {
        b'\r' | b'\n' => Ok(Key::AltEnter),
        b'[' => read_csi_sequence(reader),
        b'O' => read_ss3_sequence(reader),
        _ => Ok(Key::Unknown),
    }
}

#[cfg(unix)]
fn read_csi_sequence(reader: &mut io::StdinLock<'_>) -> io::Result<Key> {
    let mut seq = Vec::new();
    while seq.len() < 16 {
        let Some(b) = read_byte(reader)? else {
            return Ok(Key::Unknown);
        };
        seq.push(b);
        if (0x40..=0x7e).contains(&b) {
            break;
        }
    }

    if seq == PASTE_START {
        return read_bracketed_paste(reader);
    }

    let key = match seq.as_slice() {
        b"A" => Key::Up,
        b"B" => Key::Down,
        b"C" => Key::Right,
        b"D" => Key::Left,
        b"H" | b"1~" | b"7~" => Key::Home,
        b"F" | b"4~" | b"8~" => Key::End,
        b"3~" => Key::Delete,
        _ => Key::Unknown,
    };
    Ok(key)
}

#[cfg(unix)]
fn read_ss3_sequence(reader: &mut io::StdinLock<'_>) -> io::Result<Key> {
    let Some(b) = read_byte(reader)? else {
        return Ok(Key::Unknown);
    };
    let key = match b {
        b'A' => Key::Up,
        b'B' => Key::Down,
        b'C' => Key::Right,
        b'D' => Key::Left,
        b'H' => Key::Home,
        b'F' => Key::End,
        _ => Key::Unknown,
    };
    Ok(key)
}

#[cfg(unix)]
fn read_bracketed_paste(reader: &mut io::StdinLock<'_>) -> io::Result<Key> {
    let mut buf = Vec::new();
    while let Some(b) = read_byte(reader)? {
        buf.push(b);
        if buf.ends_with(PASTE_END) {
            buf.truncate(buf.len() - PASTE_END.len());
            break;
        }
    }
    let normalized = String::from_utf8_lossy(&buf)
        .replace("\r\n", "\n")
        .replace('\r', "\n");
    Ok(Key::Paste(normalized))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn utf8_cursor_insert_delete_and_word_delete() {
        let mut buf = EditBuffer::new();
        buf.insert_str("héllo 🚀");
        assert_eq!(buf.char_len(), 7);
        assert_eq!(buf.cursor, 7);

        buf.move_left();
        buf.insert_char('!');
        assert_eq!(buf.as_str(), "héllo !🚀");

        buf.backspace();
        assert_eq!(buf.as_str(), "héllo 🚀");

        buf.delete();
        assert_eq!(buf.as_str(), "héllo ");

        buf.insert_str("wörld");
        assert_eq!(buf.as_str(), "héllo wörld");
        assert!(buf.delete_prev_word());
        assert_eq!(buf.as_str(), "héllo ");
        assert!(buf.delete_prev_word());
        assert_eq!(buf.as_str(), "");
    }

    #[test]
    fn command_tab_completion_single_and_common_prefix() {
        let cmds = vec![
            "/help".to_string(),
            "/history".to_string(),
            "/clear".to_string(),
        ];

        assert_eq!(
            complete_command("/c", &cmds),
            CompletionResult::Single("/clear".to_string())
        );
        assert_eq!(
            complete_command("/h", &cmds),
            CompletionResult::Multiple {
                common: "/h".to_string(),
                candidates: vec!["/help".to_string(), "/history".to_string()],
            }
        );

        let more_cmds = vec!["/models".to_string(), "/model".to_string()];
        assert_eq!(
            complete_command("/mo", &more_cmds),
            CompletionResult::Multiple {
                common: "/model".to_string(),
                candidates: vec!["/model".to_string(), "/models".to_string()],
            }
        );
    }

    #[test]
    fn path_tab_completion_in_tempdir_ignores_git_and_target() {
        let dir = TempDir::new().expect("tempdir");
        fs::create_dir_all(dir.path().join(".git")).expect(".git");
        fs::create_dir_all(dir.path().join("target")).expect("target");
        fs::create_dir_all(dir.path().join("src")).expect("src");
        fs::write(dir.path().join("src/main.rs"), "").expect("main.rs");
        fs::write(dir.path().join("src/mod.rs"), "").expect("mod.rs");

        assert_eq!(
            complete_path("@", dir.path()),
            CompletionResult::Single("@src/".to_string())
        );
        assert_eq!(
            complete_path("@src/m", dir.path()),
            CompletionResult::Multiple {
                common: "@src/m".to_string(),
                candidates: vec!["@src/main.rs".to_string(), "@src/mod.rs".to_string()],
            }
        );
        assert_eq!(
            complete_path("@src/ma", dir.path()),
            CompletionResult::Single("@src/main.rs".to_string())
        );
    }

    #[test]
    fn history_navigation_and_persistence_roundtrip() {
        let dir = TempDir::new().expect("tempdir");
        let hist_path = dir.path().join("nested").join("history.txt");

        let mut editor = LineEditor::new(Some(hist_path.clone()), Vec::new());
        editor.add_history("first");
        editor.add_history("first"); // consecutive duplicate ignored
        editor.add_history("   "); // blank ignored
        editor.add_history("line1\nline2\\end");

        let mut reloaded = LineEditor::new(Some(hist_path), Vec::new());
        let mut buf = EditBuffer::from_text("draft text");

        assert!(reloaded.history_prev(&mut buf));
        assert_eq!(buf.as_str(), "line1\nline2\\end");

        assert!(reloaded.history_prev(&mut buf));
        assert_eq!(buf.as_str(), "first");

        assert!(!reloaded.history_prev(&mut buf));

        assert!(reloaded.history_next(&mut buf));
        assert_eq!(buf.as_str(), "line1\nline2\\end");

        assert!(reloaded.history_next(&mut buf));
        assert_eq!(buf.as_str(), "draft text");

        assert!(!reloaded.history_next(&mut buf));
    }

    #[test]
    fn continuation_replaces_trailing_backslash_with_newline() {
        let mut buf = EditBuffer::from_text("echo hello \\");
        assert!(buf.take_trailing_continuation());
        assert_eq!(buf.as_str(), "echo hello \n");
        assert!(!buf.take_trailing_continuation());
    }
}
