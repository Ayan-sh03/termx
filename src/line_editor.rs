//! Pure Rust Unix raw-mode REPL line editor with history, multiline editing,
//! bracketed paste, and `/` command + `@` path tab completion.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};

const MAX_HISTORY: usize = 500;
const MAX_MENU_ROWS: usize = 8;
const MAX_MENU_LINE_WIDTH: usize = 76;
const MENU_NAME_WIDTH: usize = 16;
const CONTINUATION_PROMPT: &str = "  ";
const BRACKETED_PASTE_ENABLE: &str = "\x1b[?2004h";
const BRACKETED_PASTE_DISABLE: &str = "\x1b[?2004l";
const PASTE_START: &[u8] = b"200~";
const PASTE_END: &[u8] = b"\x1b[201~";
const PASTE_COLLAPSE_MIN_LINES: usize = 5;
const PASTE_COLLAPSE_MIN_CHARS: usize = 400;
const PASTE_SENTINEL_BASE: u32 = 0xE000;
const PASTE_SENTINEL_MAX: u32 = 0xF8FF;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PasteChip {
    content: String,
    label: String, // e.g. "[+50 lines]" or "[+620 chars]"
}

/// Slash command entry shown in the inline autocomplete dropdown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandItem {
    pub name: String,
    pub description: String,
}

/// Outcome of reading a line from the terminal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadOutcome {
    Line(String),
    /// User pressed Ctrl+C.
    Interrupted,
    /// User pressed Ctrl+D on an empty buffer, or stdin reached EOF.
    Eof,
}

/// Interactive line editor with persistent history and live inline autocomplete.
pub struct LineEditor {
    history_path: Option<PathBuf>,
    history: Vec<String>,
    history_idx: Option<usize>,
    draft: String,
    commands: Vec<CommandItem>,
}

impl LineEditor {
    /// Create a new editor, loading deduplicated history from `history_path` if present.
    #[cfg(test)]
    pub fn new(history_path: Option<PathBuf>, commands: Vec<String>) -> Self {
        let items = commands
            .into_iter()
            .map(|name| CommandItem {
                name,
                description: String::new(),
            })
            .collect();
        Self::with_command_items(history_path, items)
    }

    /// Create a new editor with slash command entries including descriptions.
    pub fn with_command_items(history_path: Option<PathBuf>, commands: Vec<CommandItem>) -> Self {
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
        }
    }

    /// Replace the list of slash command items (with descriptions) available for autocomplete.
    pub fn set_command_items(&mut self, commands: Vec<CommandItem>) {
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
        let mut menu_state = MenuState::default();
        let mut active_menu = self.compute_menu(&buf, &mut menu_state);

        render_buffer(&mut stdout, prompt, &buf, active_menu.as_ref(), &mut state)?;

        loop {
            let Some(key) = read_key(&mut stdin_lock)? else {
                buf.move_end();
                render_buffer(&mut stdout, prompt, &buf, None, &mut state)?;
                write_crlf(&mut stdout)?;
                return Ok(ReadOutcome::Eof);
            };

            match key {
                Key::Char(ch) => {
                    buf.insert_char(ch);
                    menu_state.dismissed = false;
                }
                Key::Paste(text) => {
                    buf.insert_paste(&text);
                    menu_state.dismissed = false;
                }
                Key::AltEnter => {
                    buf.insert_char('\n');
                    menu_state.dismissed = false;
                }
                Key::Enter => {
                    if let Some(outcome) = self.handle_enter_key(
                        &mut stdout,
                        prompt,
                        &mut buf,
                        active_menu.as_ref(),
                        &mut menu_state,
                        &mut state,
                    )? {
                        return Ok(outcome);
                    }
                }
                Key::Esc => {
                    if active_menu.is_some() {
                        menu_state.dismissed = true;
                    }
                }
                Key::Backspace => {
                    buf.backspace();
                    menu_state.dismissed = false;
                }
                Key::Delete => {
                    buf.delete();
                    menu_state.dismissed = false;
                }
                Key::CtrlD => {
                    if buf.is_empty() {
                        render_buffer(&mut stdout, prompt, &buf, None, &mut state)?;
                        write_crlf(&mut stdout)?;
                        return Ok(ReadOutcome::Eof);
                    }
                    buf.delete();
                    menu_state.dismissed = false;
                }
                Key::CtrlC => {
                    if !buf.is_empty() {
                        buf.replace("");
                        menu_state.dismissed = false;
                        menu_state.selected = 0;
                    } else {
                        render_buffer(&mut stdout, prompt, &buf, None, &mut state)?;
                        write_crlf(&mut stdout)?;
                        return Ok(ReadOutcome::Interrupted);
                    }
                }
                Key::CtrlZ => {
                    render_buffer(&mut stdout, prompt, &buf, None, &mut state)?;
                    drop(_guard);
                    unsafe {
                        libc::raise(libc::SIGTSTP);
                    }
                    // After `fg`, return to prompt loop cleanly with fresh raw mode.
                    return Ok(ReadOutcome::Line(String::new()));
                }
                Key::Left => {
                    buf.move_left();
                }
                Key::Right => {
                    buf.move_right();
                }
                Key::WordLeft => {
                    buf.move_word_left();
                }
                Key::WordRight => {
                    buf.move_word_right();
                }
                Key::DeleteNextWord => {
                    buf.delete_next_word();
                    menu_state.dismissed = false;
                }
                Key::Transpose => {
                    buf.transpose_chars();
                    menu_state.dismissed = false;
                }
                Key::Home => {
                    buf.move_line_home();
                }
                Key::End => {
                    buf.move_line_end();
                }
                Key::Up => {
                    if let Some(view) = active_menu.as_ref() {
                        let total = view.items.len();
                        menu_state.selected = (menu_state.selected + total - 1) % total;
                    } else if !buf.move_up_line() && self.history_prev(&mut buf) {
                        menu_state.dismissed = true;
                    }
                }
                Key::Down => {
                    if let Some(view) = active_menu.as_ref() {
                        let total = view.items.len();
                        menu_state.selected = (menu_state.selected + 1) % total;
                    } else if !buf.move_down_line() && self.history_next(&mut buf) {
                        menu_state.dismissed = true;
                    }
                }
                Key::ShiftTab => {
                    if let Some(view) = active_menu.as_ref() {
                        let total = view.items.len();
                        menu_state.selected = (menu_state.selected + total - 1) % total;
                    }
                }
                Key::CtrlU => {
                    buf.clear_to_start();
                    menu_state.dismissed = false;
                }
                Key::CtrlK => {
                    buf.clear_to_end();
                    menu_state.dismissed = false;
                }
                Key::CtrlW => {
                    buf.delete_prev_word();
                    menu_state.dismissed = false;
                }
                Key::CtrlL => {
                    stdout.write_all(b"\x1b[2J\x1b[H")?;
                    state = RenderState::default();
                }
                Key::Tab => {
                    self.handle_tab_key(&mut buf, active_menu.as_ref(), &mut menu_state);
                }
                Key::Unknown => {}
            }

            active_menu = self.compute_menu(&buf, &mut menu_state);
            render_buffer(&mut stdout, prompt, &buf, active_menu.as_ref(), &mut state)?;
        }
    }

    #[cfg(unix)]
    fn handle_enter_key(
        &self,
        stdout: &mut io::Stdout,
        prompt: &str,
        buf: &mut EditBuffer,
        active_menu: Option<&MenuView>,
        menu_state: &mut MenuState,
        state: &mut RenderState,
    ) -> io::Result<Option<ReadOutcome>> {
        if let Some(view) = active_menu {
            match view.kind {
                MenuKind::Command => {
                    if let Some(item) = view.items.get(view.selected)
                        && item.value != view.token
                    {
                        buf.replace_char_range(view.token_start, view.token_end, &item.value);
                    }
                    buf.move_end();
                    render_buffer(stdout, prompt, buf, None, state)?;
                    write_crlf(stdout)?;
                    return Ok(Some(ReadOutcome::Line(buf.expand_text())));
                }
                MenuKind::Path => {
                    if let Some(item) = view.items.get(view.selected) {
                        if item.value.ends_with('/') {
                            accept_menu_item(buf, view);
                            menu_state.dismissed = false;
                            menu_state.selected = 0;
                            return Ok(None);
                        }
                        if item.value != view.token {
                            accept_menu_item(buf, view);
                            menu_state.dismissed = true;
                            return Ok(None);
                        }
                    }
                }
            }
        } else if buf.take_trailing_continuation() {
            return Ok(None);
        }

        buf.move_end();
        render_buffer(stdout, prompt, buf, None, state)?;
        write_crlf(stdout)?;
        Ok(Some(ReadOutcome::Line(buf.expand_text())))
    }

    #[cfg(unix)]
    fn handle_tab_key(
        &self,
        buf: &mut EditBuffer,
        active_menu: Option<&MenuView>,
        menu_state: &mut MenuState,
    ) {
        if let Some(view) = active_menu {
            accept_menu_into_state(buf, view, menu_state);
        } else if menu_state.dismissed {
            menu_state.dismissed = false;
            if let Some(view) = self.compute_menu(buf, menu_state)
                && view.items.len() == 1
            {
                accept_menu_into_state(buf, &view, menu_state);
            }
        }
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn compute_menu(&self, buf: &EditBuffer, menu_state: &mut MenuState) -> Option<MenuView> {
        if menu_state.dismissed {
            return None;
        }
        let (start, end) = buf.current_word_range();
        let token = buf.slice_chars(start, end).to_string();

        if token.chars().any(|ch| buf.pastes.contains_key(&ch)) {
            menu_state.last_filter.clear();
            menu_state.selected = 0;
            return None;
        }

        let (kind, items) = if !buf.as_str().contains('\n') && start == 0 && token.starts_with('/')
        {
            (
                MenuKind::Command,
                filter_command_items(&token, &self.commands),
            )
        } else if token.starts_with('@') {
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            (MenuKind::Path, path_menu_items(&token, &cwd))
        } else {
            menu_state.last_filter.clear();
            menu_state.selected = 0;
            return None;
        };

        if items.is_empty() {
            menu_state.last_filter = token;
            menu_state.selected = 0;
            return None;
        }

        if menu_state.last_filter != token {
            menu_state.last_filter = token.clone();
            menu_state.selected = 0;
        } else if menu_state.selected >= items.len() {
            menu_state.selected = 0;
        }

        Some(MenuView {
            kind,
            token_start: start,
            token_end: end,
            token,
            items,
            selected: menu_state.selected,
        })
    }
}

/// UTF-8 safe editable text buffer indexed by Unicode scalar value (`char`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct EditBuffer {
    text: String,
    cursor: usize,
    pastes: HashMap<char, PasteChip>,
    next_paste_id: u32,
}

impl EditBuffer {
    fn new() -> Self {
        Self {
            text: String::new(),
            cursor: 0,
            pastes: HashMap::new(),
            next_paste_id: 0,
        }
    }

    #[cfg(test)]
    fn from_text(text: &str) -> Self {
        let cursor = text.chars().count();
        Self {
            text: text.to_string(),
            cursor,
            pastes: HashMap::new(),
            next_paste_id: 0,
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

    #[cfg_attr(not(unix), allow(dead_code))]
    fn insert_paste(&mut self, text: &str) {
        let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
        let line_count = if normalized.is_empty() {
            0
        } else {
            normalized.matches('\n').count() + 1
        };
        let char_count = normalized.chars().count();
        let should_collapse =
            line_count >= PASTE_COLLAPSE_MIN_LINES || char_count >= PASTE_COLLAPSE_MIN_CHARS;
        if should_collapse
            && self.next_paste_id <= PASTE_SENTINEL_MAX - PASTE_SENTINEL_BASE
            && let Some(sentinel) = char::from_u32(PASTE_SENTINEL_BASE + self.next_paste_id)
        {
            let label = if line_count >= 2 {
                format!("[+{line_count} lines]")
            } else {
                format!("[+{char_count} chars]")
            };
            self.next_paste_id += 1;
            self.pastes.insert(
                sentinel,
                PasteChip {
                    content: normalized,
                    label,
                },
            );
            self.insert_char(sentinel);
        } else {
            self.insert_str(&normalized);
        }
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn expand_text(&self) -> String {
        if self.pastes.is_empty() {
            return self.text.clone();
        }
        let mut out = String::with_capacity(self.text.len());
        for ch in self.text.chars() {
            if let Some(chip) = self.pastes.get(&ch) {
                out.push_str(&chip.content);
            } else {
                out.push(ch);
            }
        }
        out
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn display_width_of(&self, slice: &str) -> usize {
        slice
            .chars()
            .map(|ch| {
                self.pastes
                    .get(&ch)
                    .map(|chip| chip.label.chars().count())
                    .unwrap_or(1)
            })
            .sum()
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn render_line_display(&self, line: &str) -> String {
        if self.pastes.is_empty() {
            return line.to_string();
        }
        let mut out = String::with_capacity(line.len());
        for ch in line.chars() {
            if let Some(chip) = self.pastes.get(&ch) {
                out.push_str("\x1b[36m");
                out.push_str(&chip.label);
                out.push_str("\x1b[0m");
            } else {
                out.push(ch);
            }
        }
        out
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

    fn move_end(&mut self) {
        self.cursor = self.char_len();
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn move_line_home(&mut self) {
        let chars: Vec<char> = self.text.chars().collect();
        let mut pos = self.cursor.min(chars.len());
        while pos > 0 && chars[pos - 1] != '\n' {
            pos -= 1;
        }
        self.cursor = pos;
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn move_line_end(&mut self) {
        let chars: Vec<char> = self.text.chars().collect();
        let mut pos = self.cursor.min(chars.len());
        while pos < chars.len() && chars[pos] != '\n' {
            pos += 1;
        }
        self.cursor = pos;
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn move_word_left(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let chars: Vec<char> = self.text.chars().collect();
        let mut pos = self.cursor.min(chars.len());
        while pos > 0 && chars[pos - 1].is_whitespace() {
            pos -= 1;
        }
        while pos > 0 && !chars[pos - 1].is_whitespace() {
            pos -= 1;
        }
        self.cursor = pos;
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn move_word_right(&mut self) {
        let chars: Vec<char> = self.text.chars().collect();
        let mut pos = self.cursor.min(chars.len());
        while pos < chars.len() && !chars[pos].is_whitespace() {
            pos += 1;
        }
        while pos < chars.len() && chars[pos].is_whitespace() {
            pos += 1;
        }
        self.cursor = pos;
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn delete_next_word(&mut self) -> bool {
        let chars: Vec<char> = self.text.chars().collect();
        let start_pos = self.cursor.min(chars.len());
        if start_pos >= chars.len() {
            return false;
        }
        let mut end_pos = start_pos;
        while end_pos < chars.len() && chars[end_pos].is_whitespace() {
            end_pos += 1;
        }
        while end_pos < chars.len() && !chars[end_pos].is_whitespace() {
            end_pos += 1;
        }
        let start = self.byte_index(start_pos);
        let end = self.byte_index(end_pos);
        self.text.drain(start..end);
        true
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn transpose_chars(&mut self) {
        let len = self.char_len();
        if len < 2 || self.cursor == 0 {
            return;
        }
        let right = if self.cursor >= len {
            len - 1
        } else {
            self.cursor
        };
        let left = right - 1;
        let mut chars: Vec<char> = self.text.chars().collect();
        chars.swap(left, right);
        self.text = chars.into_iter().collect();
        self.cursor = (right + 1).min(len);
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn move_up_line(&mut self) -> bool {
        let chars: Vec<char> = self.text.chars().collect();
        let pos = self.cursor.min(chars.len());
        let mut line_start = pos;
        while line_start > 0 && chars[line_start - 1] != '\n' {
            line_start -= 1;
        }
        if line_start == 0 {
            return false;
        }
        let col = pos - line_start;
        let prev_line_end = line_start - 1;
        let mut prev_line_start = prev_line_end;
        while prev_line_start > 0 && chars[prev_line_start - 1] != '\n' {
            prev_line_start -= 1;
        }
        let prev_len = prev_line_end - prev_line_start;
        self.cursor = prev_line_start + col.min(prev_len);
        true
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn move_down_line(&mut self) -> bool {
        let chars: Vec<char> = self.text.chars().collect();
        let pos = self.cursor.min(chars.len());
        let mut line_start = pos;
        while line_start > 0 && chars[line_start - 1] != '\n' {
            line_start -= 1;
        }
        let mut line_end = pos;
        while line_end < chars.len() && chars[line_end] != '\n' {
            line_end += 1;
        }
        if line_end >= chars.len() {
            return false;
        }
        let col = pos - line_start;
        let next_line_start = line_end + 1;
        let mut next_line_end = next_line_start;
        while next_line_end < chars.len() && chars[next_line_end] != '\n' {
            next_line_end += 1;
        }
        let next_len = next_line_end - next_line_start;
        self.cursor = next_line_start + col.min(next_len);
        true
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
        self.pastes.clear();
        self.next_paste_id = 0;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MenuKind {
    Command,
    Path,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MenuItem {
    value: String,
    description: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MenuView {
    kind: MenuKind,
    token_start: usize,
    token_end: usize,
    token: String,
    items: Vec<MenuItem>,
    selected: usize,
}

#[derive(Debug, Default)]
struct MenuState {
    dismissed: bool,
    selected: usize,
    last_filter: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AcceptAction {
    ContinueDir,
    Done,
}

fn accept_menu_item(buf: &mut EditBuffer, menu: &MenuView) -> Option<AcceptAction> {
    let item = menu.items.get(menu.selected)?;
    buf.replace_char_range(menu.token_start, menu.token_end, &item.value);
    if item.value.ends_with('/') {
        Some(AcceptAction::ContinueDir)
    } else {
        Some(AcceptAction::Done)
    }
}

#[cfg(unix)]
fn accept_menu_into_state(buf: &mut EditBuffer, view: &MenuView, menu_state: &mut MenuState) {
    if let Some(action) = accept_menu_item(buf, view) {
        match action {
            AcceptAction::ContinueDir => {
                menu_state.dismissed = false;
                menu_state.selected = 0;
            }
            AcceptAction::Done => {
                menu_state.dismissed = true;
            }
        }
    }
}

fn menu_window(total: usize, selected: usize, max_rows: usize) -> (usize, usize) {
    if total <= max_rows {
        return (0, total);
    }
    let clamped = selected.min(total.saturating_sub(1));
    let mut start = clamped.saturating_sub(max_rows / 2);
    if start + max_rows > total {
        start = total - max_rows;
    }
    (start, start + max_rows)
}

fn normalize_command_name(name: &str) -> String {
    if name.starts_with('/') {
        name.to_string()
    } else {
        format!("/{name}")
    }
}

fn filter_command_items(token: &str, commands: &[CommandItem]) -> Vec<MenuItem> {
    let query = token.to_lowercase();
    let mut prefix_matches: Vec<MenuItem> = commands
        .iter()
        .map(|cmd| MenuItem {
            value: normalize_command_name(&cmd.name),
            description: cmd.description.clone(),
        })
        .filter(|item| item.value.to_lowercase().starts_with(&query))
        .collect();

    if !prefix_matches.is_empty() {
        prefix_matches.sort_by(|a, b| a.value.cmp(&b.value));
        prefix_matches.dedup_by(|a, b| a.value == b.value);
        return prefix_matches;
    }

    let query_bare = query.strip_prefix('/').unwrap_or(&query);
    if token.len() <= 1 || query_bare.is_empty() {
        return Vec::new();
    }

    let mut sub_matches: Vec<(bool, MenuItem)> = commands
        .iter()
        .filter_map(|cmd| {
            let value = normalize_command_name(&cmd.name);
            let name_hit = value.to_lowercase().contains(query_bare);
            let desc_hit = cmd.description.to_lowercase().contains(query_bare);
            if name_hit || desc_hit {
                Some((
                    !name_hit,
                    MenuItem {
                        value,
                        description: cmd.description.clone(),
                    },
                ))
            } else {
                None
            }
        })
        .collect();

    sub_matches.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.value.cmp(&b.1.value)));
    sub_matches.dedup_by(|a, b| a.1.value == b.1.value);
    sub_matches.into_iter().map(|(_, item)| item).collect()
}

fn path_menu_items(token: &str, cwd: &Path) -> Vec<MenuItem> {
    list_path_candidates(token, cwd)
        .into_iter()
        .map(|value| {
            let description = if value.ends_with('/') {
                "dir".to_string()
            } else {
                String::new()
            };
            MenuItem { value, description }
        })
        .collect()
}

fn list_path_candidates(token: &str, cwd: &Path) -> Vec<String> {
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
        return Vec::new();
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
    matches
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
enum CompletionResult {
    None,
    Single(String),
    Multiple {
        common: String,
        candidates: Vec<String>,
    },
}

#[cfg(test)]
fn complete_command(token: &str, commands: &[String]) -> CompletionResult {
    let mut matches: Vec<String> = commands
        .iter()
        .map(|cmd| normalize_command_name(cmd))
        .filter(|cmd| cmd.starts_with(token))
        .collect();
    matches.sort();
    matches.dedup();
    finalize_completion(matches)
}

#[cfg(test)]
fn complete_path(token: &str, cwd: &Path) -> CompletionResult {
    finalize_completion(list_path_candidates(token, cwd))
}

#[cfg(test)]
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

#[cfg(test)]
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
fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = text.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

#[cfg(unix)]
fn format_menu_row(item: &MenuItem, selected: bool) -> String {
    let content_budget = MAX_MENU_LINE_WIDTH.saturating_sub(4);
    let name_len = item.value.chars().count();
    let (name_display, desc_display) = if item.description.is_empty() {
        let padded_width = name_len.max(MENU_NAME_WIDTH).min(content_budget);
        (
            format!(
                "{:<width$}",
                truncate_chars(&item.value, content_budget),
                width = padded_width
            ),
            String::new(),
        )
    } else {
        let name_col = if name_len <= MENU_NAME_WIDTH {
            MENU_NAME_WIDTH
        } else {
            name_len.min(40)
        };
        let desc_budget = content_budget.saturating_sub(name_col + 1);
        (
            format!(
                "{:<width$}",
                truncate_chars(&item.value, name_col),
                width = name_col
            ),
            truncate_chars(&item.description, desc_budget),
        )
    };

    if selected {
        format!("  \x1b[36;1m▸ {name_display}\x1b[0m \x1b[90m{desc_display}\x1b[0m")
    } else {
        format!("    {name_display} \x1b[90m{desc_display}\x1b[0m")
    }
}

#[cfg(unix)]
fn render_menu(stdout: &mut io::Stdout, menu: &MenuView) -> io::Result<usize> {
    if menu.items.is_empty() {
        return Ok(0);
    }
    let (win_start, win_end) = menu_window(menu.items.len(), menu.selected, MAX_MENU_ROWS);
    for (offset, item) in menu.items[win_start..win_end].iter().enumerate() {
        let row = format_menu_row(item, win_start + offset == menu.selected);
        stdout.write_all(b"\r\n")?;
        stdout.write_all(row.as_bytes())?;
    }
    write!(
        stdout,
        "\r\n  \x1b[90m↑/↓ navigate · Tab complete · Enter run · Esc close  ({}/{})\x1b[0m",
        menu.selected + 1,
        menu.items.len()
    )?;
    Ok((win_end - win_start) + 1)
}

#[cfg(unix)]
fn render_buffer(
    stdout: &mut io::Stdout,
    prompt: &str,
    buf: &EditBuffer,
    menu: Option<&MenuView>,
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
        let rendered = buf.render_line_display(part);
        stdout.write_all(rendered.as_bytes())?;
        total_rows += 1;
    }
    total_rows -= 1;

    let extra_rows = match menu {
        Some(view) => render_menu(stdout, view)?,
        None => 0,
    };

    let before_cursor = &buf.text[..buf.byte_index(buf.cursor)];
    let cursor_row = before_cursor.matches('\n').count();
    let line_prefix_width = if cursor_row == 0 {
        visible_width(prompt)
    } else {
        CONTINUATION_PROMPT.chars().count()
    };
    let tail = before_cursor.rsplit('\n').next().unwrap_or("");
    let cursor_col = line_prefix_width + buf.display_width_of(tail);

    let rows_from_bottom = total_rows.saturating_sub(1 + cursor_row) + extra_rows;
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
    Esc,
    Backspace,
    Delete,
    DeleteNextWord,
    Tab,
    ShiftTab,
    Left,
    Right,
    WordLeft,
    WordRight,
    Up,
    Down,
    Home,
    End,
    Transpose,
    CtrlC,
    CtrlD,
    CtrlK,
    CtrlL,
    CtrlU,
    CtrlW,
    CtrlZ,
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
        0x0e => Key::Down,
        0x10 => Key::Up,
        0x14 => Key::Transpose,
        0x15 => Key::CtrlU,
        0x17 => Key::CtrlW,
        0x1a => Key::CtrlZ,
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
    if !has_pending_byte(20) {
        return Ok(Key::Esc);
    }
    let Some(next) = read_byte(reader)? else {
        return Ok(Key::Esc);
    };
    match next {
        b'\r' | b'\n' => Ok(Key::AltEnter),
        0x7f | 0x08 => Ok(Key::CtrlW),
        b'b' | b'B' => Ok(Key::WordLeft),
        b'f' | b'F' => Ok(Key::WordRight),
        b'd' | b'D' => Ok(Key::DeleteNextWord),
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
        b"Z" => Key::ShiftTab,
        b"H" | b"1~" | b"7~" => Key::Home,
        b"F" | b"4~" | b"8~" => Key::End,
        b"3~" => Key::Delete,
        b"1;5D" | b"5D" | b"1;3D" | b"3D" => Key::WordLeft,
        b"1;5C" | b"5C" | b"1;3C" | b"3C" => Key::WordRight,
        b"3;5~" | b"3;3~" => Key::DeleteNextWord,
        b"127;5u" | b"8;5u" | b"127;3u" => Key::CtrlW,
        b"13;2u" | b"13;3u" | b"27;2;13~" => Key::AltEnter,
        b"99;5u" => Key::CtrlC,
        b"100;5u" => Key::CtrlD,
        b"119;5u" => Key::CtrlW,
        b"117;5u" => Key::CtrlU,
        b"107;5u" => Key::CtrlK,
        b"108;5u" => Key::CtrlL,
        b"122;5u" => Key::CtrlZ,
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

    #[test]
    fn command_item_prefix_and_substring_filtering() {
        let cmds = vec![
            CommandItem {
                name: "/providers".to_string(),
                description: "List configured API providers".to_string(),
            },
            CommandItem {
                name: "model".to_string(),
                description: "Switch active model".to_string(),
            },
            CommandItem {
                name: "/help".to_string(),
                description: "Show command reference".to_string(),
            },
            CommandItem {
                name: "/clear".to_string(),
                description: "Reset conversation history".to_string(),
            },
            CommandItem {
                name: "/models".to_string(),
                description: "Browse available models".to_string(),
            },
        ];

        // Case-insensitive prefix match, sorted alphabetically.
        let prefix = filter_command_items("/MO", &cmds);
        let values: Vec<&str> = prefix.iter().map(|i| i.value.as_str()).collect();
        assert_eq!(values, vec!["/model", "/models"]);

        // Bare `/` returns all commands sorted alphabetically with normalized leading `/`.
        let all = filter_command_items("/", &cmds);
        let all_values: Vec<&str> = all.iter().map(|i| i.value.as_str()).collect();
        assert_eq!(
            all_values,
            vec!["/clear", "/help", "/model", "/models", "/providers"]
        );

        // Zero prefix matches with len > 1 falls back to substring on name then description.
        let sub_name = filter_command_items("/vid", &cmds);
        let sub_name_values: Vec<&str> = sub_name.iter().map(|i| i.value.as_str()).collect();
        assert_eq!(sub_name_values, vec!["/providers"]);

        let sub_desc = filter_command_items("/api", &cmds);
        let sub_desc_values: Vec<&str> = sub_desc.iter().map(|i| i.value.as_str()).collect();
        assert_eq!(sub_desc_values, vec!["/providers"]);

        // Name matches appear before description-only matches.
        let mut cmds_with_hist = cmds.clone();
        cmds_with_hist.push(CommandItem {
            name: "/history".to_string(),
            description: "Show recent prompts".to_string(),
        });
        let mixed = filter_command_items("/ist", &cmds_with_hist);
        let mixed_values: Vec<&str> = mixed.iter().map(|i| i.value.as_str()).collect();
        assert_eq!(mixed_values, vec!["/history", "/clear", "/providers"]);
    }

    #[test]
    fn menu_window_sliding_selection() {
        assert_eq!(menu_window(0, 0, 8), (0, 0));
        assert_eq!(menu_window(5, 3, 8), (0, 5));
        assert_eq!(menu_window(12, 0, 8), (0, 8));
        assert_eq!(menu_window(12, 4, 8), (0, 8));
        assert_eq!(menu_window(12, 5, 8), (1, 9));
        assert_eq!(menu_window(12, 11, 8), (4, 12));
        assert_eq!(menu_window(12, 99, 8), (4, 12));
    }

    #[test]
    fn accept_menu_item_slash_command_vs_directory_path() {
        let mut buf = EditBuffer::from_text("/pro");
        let cmd_menu = MenuView {
            kind: MenuKind::Command,
            token_start: 0,
            token_end: 4,
            token: "/pro".to_string(),
            items: vec![MenuItem {
                value: "/providers".to_string(),
                description: "List providers".to_string(),
            }],
            selected: 0,
        };
        assert_eq!(
            accept_menu_item(&mut buf, &cmd_menu),
            Some(AcceptAction::Done)
        );
        assert_eq!(buf.as_str(), "/providers");

        let mut path_buf = EditBuffer::from_text("read @s");
        let dir_menu = MenuView {
            kind: MenuKind::Path,
            token_start: 5,
            token_end: 7,
            token: "@s".to_string(),
            items: vec![
                MenuItem {
                    value: "@src/".to_string(),
                    description: "dir".to_string(),
                },
                MenuItem {
                    value: "@src/main.rs".to_string(),
                    description: String::new(),
                },
            ],
            selected: 0,
        };
        assert_eq!(
            accept_menu_item(&mut path_buf, &dir_menu),
            Some(AcceptAction::ContinueDir)
        );
        assert_eq!(path_buf.as_str(), "read @src/");

        let mut file_buf = EditBuffer::from_text("read @src/m");
        let file_menu = MenuView {
            kind: MenuKind::Path,
            token_start: 5,
            token_end: 11,
            token: "@src/m".to_string(),
            items: vec![MenuItem {
                value: "@src/main.rs".to_string(),
                description: String::new(),
            }],
            selected: 0,
        };
        assert_eq!(
            accept_menu_item(&mut file_buf, &file_menu),
            Some(AcceptAction::Done)
        );
        assert_eq!(file_buf.as_str(), "read @src/main.rs");
    }

    #[test]
    fn compute_menu_suppresses_slash_on_multiline_and_tracks_selection() {
        let mut editor = LineEditor::with_command_items(
            None,
            vec![
                CommandItem {
                    name: "/help".to_string(),
                    description: "Help".to_string(),
                },
                CommandItem {
                    name: "/history".to_string(),
                    description: "History".to_string(),
                },
            ],
        );
        let mut menu_state = MenuState::default();

        let single = EditBuffer::from_text("/h");
        let view = editor.compute_menu(&single, &mut menu_state).expect("menu");
        assert_eq!(view.kind, MenuKind::Command);
        assert_eq!(view.items.len(), 2);
        assert_eq!(view.selected, 0);

        menu_state.selected = 1;
        let view = editor.compute_menu(&single, &mut menu_state).expect("menu");
        assert_eq!(view.selected, 1);

        let narrower = EditBuffer::from_text("/hi");
        let view = editor
            .compute_menu(&narrower, &mut menu_state)
            .expect("menu");
        assert_eq!(view.selected, 0);
        assert_eq!(view.items[0].value, "/history");

        let multiline = EditBuffer::from_text("/h\nsecond");
        assert!(editor.compute_menu(&multiline, &mut menu_state).is_none());

        editor.set_command_items(vec![CommandItem {
            name: "/clear".to_string(),
            description: "Clear".to_string(),
        }]);
        let clear_buf = EditBuffer::from_text("/c");
        let view = editor
            .compute_menu(&clear_buf, &mut menu_state)
            .expect("menu");
        assert_eq!(view.items[0].value, "/clear");
    }

    #[test]
    fn large_paste_collapses_to_chip_and_expands_on_submit() {
        let fifty_lines = (1..=50)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let mut buf = EditBuffer::new();
        buf.insert_str("before ");
        buf.insert_paste(&fifty_lines);
        buf.insert_str(" after");

        assert_eq!(buf.pastes.len(), 1);
        assert_eq!(buf.char_len(), "before ".len() + 1 + " after".len());
        assert_eq!(
            buf.render_line_display(buf.as_str()),
            "before \x1b[36m[+50 lines]\x1b[0m after"
        );
        assert_eq!(buf.expand_text(), format!("before {fifty_lines} after"));

        let long_line = "a".repeat(500);
        let mut char_buf = EditBuffer::new();
        char_buf.insert_paste(&long_line);

        assert_eq!(char_buf.pastes.len(), 1);
        assert_eq!(char_buf.char_len(), 1);
        assert_eq!(
            char_buf.render_line_display(char_buf.as_str()),
            "\x1b[36m[+500 chars]\x1b[0m"
        );
        assert_eq!(char_buf.expand_text(), long_line);

        char_buf.replace("history entry");
        assert!(char_buf.pastes.is_empty());
        assert_eq!(char_buf.next_paste_id, 0);
        assert_eq!(char_buf.expand_text(), "history entry");
    }

    #[test]
    fn small_paste_stays_inline() {
        let mut buf = EditBuffer::new();
        buf.insert_paste("first\r\nsecond\r");

        assert!(buf.pastes.is_empty());
        assert_eq!(buf.as_str(), "first\nsecond\n");
        assert_eq!(buf.expand_text(), "first\nsecond\n");
        assert_eq!(buf.render_line_display(buf.as_str()), "first\nsecond\n");
    }

    #[test]
    fn backspace_and_delete_remove_entire_paste_chip_atomically() {
        let fifty_lines = (1..=50)
            .map(|i| format!("row {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let mut buf = EditBuffer::new();
        buf.insert_str("a");
        buf.insert_paste(&fifty_lines);
        buf.insert_str("b");

        assert_eq!(buf.char_len(), 3);
        assert_eq!(buf.cursor, 3);

        // Move left over 'b', then one left jumps the entire chip.
        assert!(buf.move_left());
        assert_eq!(buf.cursor, 2);
        assert!(buf.move_left());
        assert_eq!(buf.cursor, 1);

        // One right jumps back across the entire chip.
        assert!(buf.move_right());
        assert_eq!(buf.cursor, 2);

        // One backspace deletes the entire 50-line chip.
        assert!(buf.backspace());
        assert_eq!(buf.as_str(), "ab");
        assert_eq!(buf.expand_text(), "ab");
        assert_eq!(buf.cursor, 1);

        // Re-insert chip at cursor 1, step left before it, and delete atomically.
        buf.insert_paste(&fifty_lines);
        assert_eq!(buf.cursor, 2);
        assert!(buf.move_left());
        assert_eq!(buf.cursor, 1);
        assert!(buf.delete());
        assert_eq!(buf.as_str(), "ab");
        assert_eq!(buf.expand_text(), "ab");
    }

    #[test]
    fn multiple_paste_chips_and_display_width() {
        let ten_lines = (1..=10)
            .map(|i| format!("L{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let long_line = "x".repeat(450);

        let mut buf = EditBuffer::new();
        buf.insert_str("hi ");
        buf.insert_paste(&ten_lines);
        buf.insert_str(" + ");
        buf.insert_paste(&long_line);

        let chip1_width = "[+10 lines]".chars().count();
        let chip2_width = "[+450 chars]".chars().count();
        assert_eq!(
            buf.display_width_of(buf.as_str()),
            "hi ".len() + chip1_width + " + ".len() + chip2_width
        );
        assert_eq!(
            buf.display_width_of(buf.slice_chars(0, 4)),
            "hi ".len() + chip1_width
        );
        assert_eq!(
            buf.render_line_display(buf.as_str()),
            "hi \x1b[36m[+10 lines]\x1b[0m + \x1b[36m[+450 chars]\x1b[0m"
        );
        assert_eq!(buf.expand_text(), format!("hi {ten_lines} + {long_line}"));

        // Menu triggering is suppressed when the active token contains a paste sentinel.
        let editor = LineEditor::with_command_items(
            None,
            vec![CommandItem {
                name: "/help".to_string(),
                description: "Help".to_string(),
            }],
        );
        let mut menu_state = MenuState::default();
        let mut slash_buf = EditBuffer::new();
        slash_buf.insert_str("/");
        slash_buf.insert_paste(&ten_lines);
        assert!(editor.compute_menu(&slash_buf, &mut menu_state).is_none());

        // Delete only the first chip; second chip remains intact and expands cleanly.
        buf.cursor = 4;
        assert!(buf.backspace());
        assert_eq!(
            buf.render_line_display(buf.as_str()),
            "hi  + \x1b[36m[+450 chars]\x1b[0m"
        );
        assert_eq!(buf.expand_text(), format!("hi  + {long_line}"));
        assert_eq!(
            buf.display_width_of(buf.as_str()),
            "hi  + ".len() + chip2_width
        );
    }
}
