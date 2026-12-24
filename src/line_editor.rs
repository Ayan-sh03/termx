//! Pure Rust Unix raw-mode REPL line editor with history, multiline editing,
//! bracketed paste, and `/` command + `@` path tab completion.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::PathBuf;

const MAX_HISTORY: usize = 500;
#[cfg(unix)]
const CSI: &str = "A:p B:n C:f D:b Z:Z H:a 1~:a 7~:a F:e 4~:e 8~:e 3~:X \
1;5D:L 5D:L 1;3D:L 3D:L 1;5C:R 5C:R 1;3C:R 3C:R 3;5~:W 3;3~:W \
127;5u:w 8;5u:w 127;3u:w 119;5u:w 99;5u:c 100;5u:d 117;5u:u 107;5u:k \
108;5u:l 122;5u:z 13;2u:j 13;3u:j 27;2;13~:j";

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
    Interrupted,
    Eof,
}

/// Interactive line editor with persistent history and live inline autocomplete.
#[derive(Default)]
pub struct LineEditor {
    history_path: Option<PathBuf>,
    history: Vec<String>,
    history_idx: Option<usize>,
    draft: String,
    commands: Vec<CommandItem>,
}

impl LineEditor {
    /// Create a new editor with slash command entries including descriptions.
    pub fn with_command_items(history_path: Option<PathBuf>, commands: Vec<CommandItem>) -> Self {
        let mut ed = Self {
            commands,
            ..Default::default()
        };
        if let Some(p) = &history_path
            && let Ok(text) = fs::read_to_string(p)
        {
            for raw in text.lines().filter(|l| !l.trim().is_empty()) {
                let (mut s, mut cs) = (String::with_capacity(raw.len()), raw.chars());
                while let Some(ch) = cs.next() {
                    match (ch, if ch == '\\' { cs.next() } else { None }) {
                        ('\\', Some('n')) => s.push('\n'),
                        ('\\', Some('r')) => s.push('\r'),
                        ('\\', Some('\\') | None) => s.push('\\'),
                        ('\\', Some(o)) => s.extend(['\\', o]),
                        (c, _) => s.push(c),
                    }
                }
                ed.add_history(&s);
            }
        }
        ed.history_path = history_path;
        ed
    }

    /// Replace the list of slash command items (with descriptions) available for autocomplete.
    pub fn set_command_items(&mut self, commands: Vec<CommandItem>) {
        self.commands = commands;
    }

    /// Append a line to in-memory history and persist it if a history path is configured.
    pub fn add_history(&mut self, line: &str) {
        if line.trim().is_empty() || self.history.last().map(String::as_str) == Some(line) {
            return;
        }
        self.history.push(line.to_string());
        if self.history.len() > MAX_HISTORY {
            self.history.drain(..self.history.len() - MAX_HISTORY);
        }
        if let Some(p) = &self.history_path {
            if let Some(d) = p.parent().filter(|d| !d.as_os_str().is_empty()) {
                let _ = fs::create_dir_all(d);
            }
            let esc = line
                .replace('\\', "\\\\")
                .replace('\n', "\\n")
                .replace('\r', "\\r");
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(p) {
                let _ = writeln!(f, "{esc}");
            }
        }
    }

    /// Read a line using raw mode on Unix TTYs, falling back to `BufRead::read_line`.
    pub fn read_line(&mut self, prompt: &str) -> io::Result<ReadOutcome> {
        (self.history_idx, self.draft) = (None, String::new());
        #[cfg(unix)]
        if io::stdin().is_terminal() && io::stdout().is_terminal() {
            return self.read_line_raw(prompt);
        }
        print!("{prompt}");
        io::stdout().flush()?;
        let mut line = String::new();
        if io::stdin().lock().read_line(&mut line)? == 0 {
            return Ok(ReadOutcome::Eof);
        }
        line.truncate(line.trim_end_matches(['\r', '\n']).len());
        Ok(ReadOutcome::Line(line))
    }
}

#[cfg(unix)]
impl LineEditor {
    fn menu(&self, b: &Buf, dis: bool, sel: &mut usize, prev: &mut String) -> Option<Menu> {
        if dis {
            return None;
        }
        let (start, end) = span(&b.chars(), b.cur, char::is_whitespace);
        let tok = b.text[b.byte_at(start)..b.byte_at(end)].to_string();
        let paste = tok.chars().any(|ch| b.pastes.contains_key(&ch));
        let (cmd, mut ranked) = if paste {
            prev.clear();
            *sel = 0;
            return None;
        } else if !b.text.contains('\n') && start == 0 && tok.starts_with('/') {
            let q = tok.to_lowercase();
            let bare = q.strip_prefix('/').unwrap_or(&q);
            let sub = tok.len() > 1 && !bare.is_empty();
            let mut out = Vec::new();
            for c in &self.commands {
                let v = format!("/{}", c.name.strip_prefix('/').unwrap_or(&c.name));
                let vl = v.to_lowercase();
                let r = if vl.starts_with(&q) {
                    0u8
                } else if sub && vl.contains(bare) {
                    1
                } else if sub && c.description.to_lowercase().contains(bare) {
                    2
                } else {
                    continue;
                };
                out.push((r, v, c.description.clone()));
            }
            if out.iter().any(|r| r.0 == 0) {
                out.retain(|r| r.0 == 0);
            }
            (true, out)
        } else if let Some(raw) = tok.strip_prefix('@') {
            let pos = raw.rfind('/');
            let (dir, pfx) = pos.map_or(("", raw), |p| (&raw[..=p], &raw[p + 1..]));
            let mut out = Vec::new();
            let target = if dir.is_empty() { "." } else { dir };
            if let Ok(entries) = fs::read_dir(target) {
                for e in entries.flatten() {
                    if let Ok(n) = e.file_name().into_string()
                        && n.starts_with(pfx)
                        && !matches!(n.as_str(), ".git" | "target")
                    {
                        let d = e.file_type().is_ok_and(|t| t.is_dir());
                        let (suf, desc) = [("", ""), ("/", "dir")][usize::from(d)];
                        out.push((0u8, format!("@{dir}{n}{suf}"), desc.into()));
                    }
                }
            }
            (false, out)
        } else {
            prev.clear();
            *sel = 0;
            return None;
        };
        ranked.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        ranked.dedup_by(|a, b| a.1 == b.1);
        let items: Vec<_> = ranked.into_iter().map(|(_, v, d)| (v, d)).collect();
        if items.is_empty() {
            (*prev, *sel) = (tok, 0);
            return None;
        }
        if *prev != tok {
            (*prev, *sel) = (tok.clone(), 0);
        } else if *sel >= items.len() {
            *sel = 0;
        }
        Some(Menu(cmd, start, end, tok, items))
    }

    fn read_line_raw(&mut self, prompt: &str) -> io::Result<ReadOutcome> {
        let mut orig = std::mem::MaybeUninit::uninit();
        if unsafe { libc::tcgetattr(libc::STDIN_FILENO, orig.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let orig = unsafe { orig.assume_init() };
        let mut raw = orig;
        raw.c_iflag &= !(libc::BRKINT | libc::ICRNL | libc::INPCK | libc::ISTRIP | libc::IXON);
        raw.c_lflag &= !(libc::ECHO | libc::ICANON | libc::IEXTEN | libc::ISIG);
        (raw.c_cc[libc::VMIN], raw.c_cc[libc::VTIME]) = (1, 0);
        if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &raw) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let _ = io::stdout().write_all(b"\x1b[?2004h");
        let _ = io::stdout().flush();
        let guard = RawModeGuard(libc::STDIN_FILENO, orig);
        let stdin = io::stdin();
        let (mut inp, mut out) = (stdin.lock(), io::stdout());
        let (mut b, mut row, mut dis, mut sel) = (Buf::default(), 0usize, false, 0usize);
        let mut prev = String::new();
        let mut menu = self.menu(&b, dis, &mut sel, &mut prev);
        render(&mut out, prompt, &b, menu.as_ref(), sel, &mut row)?;
        let outcome = loop {
            let Some(key) = read_key(&mut inp)? else {
                break ReadOutcome::Eof;
            };
            let edit = matches!(
                key,
                Key::Char(_)
                    | Key::Paste(_)
                    | Key::Ctrl(
                        b'j' | b'h' | b'X' | b'd' | b'c' | b'W' | b't' | b'u' | b'k' | b'w'
                    )
            );
            match key {
                Key::Char(ch) => b.splice(b.cur, b.cur, ch.encode_utf8(&mut [0; 4])),
                Key::Ctrl(b'j') => b.splice(b.cur, b.cur, "\n"),
                Key::Paste(text) => {
                    let norm = text.replace("\r\n", "\n").replace('\r', "\n");
                    let nl = norm.matches('\n').count() + 1;
                    let lines = if norm.is_empty() { 0 } else { nl };
                    let chars = norm.chars().count();
                    let big = (lines >= 5 || chars >= 400) && b.next_id <= 0x18FF;
                    if big && let Some(s) = char::from_u32(0xE000 + b.next_id) {
                        let lbl = if lines >= 2 {
                            format!("[+{lines} lines]")
                        } else {
                            format!("[+{chars} chars]")
                        };
                        b.next_id += 1;
                        b.pastes.insert(s, (norm, lbl));
                        b.splice(b.cur, b.cur, s.encode_utf8(&mut [0; 4]));
                    } else {
                        b.splice(b.cur, b.cur, &norm);
                    }
                }
                Key::Ctrl(b'm') => match menu
                    .as_ref()
                    .and_then(|m| m.4.get(sel).map(|(v, _)| (m, v)))
                {
                    Some((m, v)) if !m.0 && (v.ends_with('/') || v != &m.3) => {
                        accept(&mut b, m, &mut dis, &mut sel);
                    }
                    Some((m, v)) => {
                        if m.0 && v != &m.3 {
                            b.splice(m.1, m.2, v);
                        }
                        break ReadOutcome::Line(b.expand(&b.text, false));
                    }
                    None if b.text.ends_with('\\') => {
                        b.text.pop();
                        b.splice(b.len(), b.len(), "\n");
                    }
                    None => break ReadOutcome::Line(b.expand(&b.text, false)),
                },
                Key::Ctrl(b'E') if menu.is_some() => dis = true,
                Key::Ctrl(b'h') if b.cur > 0 => b.splice(b.cur - 1, b.cur, ""),
                Key::Ctrl(b'd') if b.text.is_empty() => break ReadOutcome::Eof,
                Key::Ctrl(b'c') if b.text.is_empty() => break ReadOutcome::Interrupted,
                Key::Ctrl(b'X' | b'd') if b.cur < b.len() => b.splice(b.cur, b.cur + 1, ""),
                Key::Ctrl(b'c') => {
                    b.replace("");
                    sel = 0;
                }
                Key::Ctrl(b'z') => {
                    render(&mut out, prompt, &b, None, 0, &mut row)?;
                    drop(guard);
                    unsafe { libc::raise(libc::SIGTSTP) };
                    return Ok(ReadOutcome::Line(String::new()));
                }
                Key::Ctrl(b'b') => b.cur = b.cur.saturating_sub(1),
                Key::Ctrl(b'f') => b.cur = (b.cur + 1).min(b.len()),
                Key::Ctrl(b'a') => b.cur = span(&b.chars(), b.cur, |x| x == '\n').0,
                Key::Ctrl(b'e') => b.cur = span(&b.chars(), b.cur, |x| x == '\n').1,
                Key::Ctrl(b'L') => b.cur = word_bound(&b.chars(), b.cur, false, true),
                Key::Ctrl(b'R') => b.cur = word_bound(&b.chars(), b.cur, true, false),
                Key::Ctrl(c @ (b'w' | b'W')) => b.del_word(c == b'W'),
                Key::Ctrl(b't') if b.len() >= 2 && b.cur > 0 => {
                    let (len, mut cs) = (b.len(), b.chars());
                    let r = b.cur.min(len - 1);
                    cs.swap(r - 1, r);
                    (b.text, b.cur) = (cs.into_iter().collect(), (r + 1).min(len));
                }
                Key::Ctrl(c @ (b'p' | b'Z' | b'n')) if menu.is_some() => {
                    let n = menu.as_ref().map_or(1, |m| m.4.len());
                    sel = (sel + if c == b'n' { 1 } else { n - 1 }) % n;
                }
                Key::Ctrl(c @ (b'p' | b'n')) => {
                    let (down, cs) = (c == b'n', b.chars());
                    let (ls, le) = span(&cs, b.cur, |x| x == '\n');
                    if (down && le < cs.len()) || (!down && ls > 0) {
                        let p = if down { le + 1 } else { ls - 1 };
                        let (ts, te) = span(&cs, p, |x| x == '\n');
                        b.cur = ts + (b.cur - ls).min(te - ts);
                    } else {
                        let next = match (down, self.history_idx) {
                            (false, None) if !self.history.is_empty() => {
                                self.draft = b.text.clone();
                                Some(self.history.len() - 1)
                            }
                            (false, Some(i)) if i > 0 => Some(i - 1),
                            (true, Some(i)) => (i + 1 < self.history.len()).then_some(i + 1),
                            _ => continue,
                        };
                        self.history_idx = next;
                        b.replace(next.map_or(&self.draft, |i| &self.history[i]));
                        dis = true;
                    }
                }
                Key::Ctrl(b'u') => b.splice(0, b.cur, ""),
                Key::Ctrl(b'k') => b.text.truncate(b.byte_at(b.cur)),
                Key::Ctrl(b'l') => {
                    out.write_all(b"\x1b[2J\x1b[H")?;
                    row = 0;
                }
                Key::Ctrl(b'i') => {
                    if let Some(m) = &menu {
                        accept(&mut b, m, &mut dis, &mut sel);
                    } else if dis {
                        dis = false;
                        let m = self.menu(&b, false, &mut sel, &mut prev);
                        if let Some(m) = m
                            && m.4.len() == 1
                        {
                            accept(&mut b, &m, &mut dis, &mut sel);
                        }
                    }
                }
                _ => {}
            }
            if edit {
                dis = false;
            }
            menu = self.menu(&b, dis, &mut sel, &mut prev);
            render(&mut out, prompt, &b, menu.as_ref(), sel, &mut row)?;
        };
        b.cur = b.len();
        render(&mut out, prompt, &b, None, 0, &mut row)?;
        out.write_all(b"\r\n")?;
        out.flush()?;
        Ok(outcome)
    }
}

#[cfg(unix)]
#[derive(Default)]
struct Buf {
    text: String,
    cur: usize,
    pastes: HashMap<char, (String, String)>,
    next_id: u32,
}

#[cfg(unix)]
impl Buf {
    fn len(&self) -> usize {
        self.text.chars().count()
    }
    fn chars(&self) -> Vec<char> {
        self.text.chars().collect()
    }
    fn byte_at(&self, i: usize) -> usize {
        let mut it = self.text.char_indices();
        it.nth(i).map_or(self.text.len(), |(b, _)| b)
    }
    fn splice(&mut self, s: usize, e: usize, rep: &str) {
        let (a, b) = (self.byte_at(s), self.byte_at(e));
        self.text.replace_range(a..b, rep);
        self.cur = s + rep.chars().count();
    }
    fn del_word(&mut self, fwd: bool) {
        let p = word_bound(&self.chars(), self.cur, fwd, true);
        let (s, e) = if fwd { (self.cur, p) } else { (p, self.cur) };
        self.splice(s, e, "");
    }
    fn expand(&self, s: &str, styled: bool) -> String {
        let mut out = String::with_capacity(s.len());
        for c in s.chars() {
            match self.pastes.get(&c) {
                Some((_, l)) if styled => out.push_str(&format!("\x1b[36m{l}\x1b[0m")),
                Some((raw, _)) => out.push_str(raw),
                None => out.push(c),
            }
        }
        out
    }
    fn width(&self, s: &str) -> usize {
        let w = |c| self.pastes.get(&c).map_or(1, |(_, l)| l.chars().count());
        s.chars().map(w).sum()
    }
    fn replace(&mut self, v: &str) {
        (self.text, self.cur, self.next_id) = (v.into(), v.chars().count(), 0);
        self.pastes.clear();
    }
}

#[cfg(unix)]
struct Menu(bool, usize, usize, String, Vec<(String, String)>);

#[cfg(unix)]
fn span(c: &[char], p: usize, sep: fn(char) -> bool) -> (usize, usize) {
    let s = c[..p].iter().rposition(|&x| sep(x)).map_or(0, |i| i + 1);
    let e = c[p..].iter().position(|&x| sep(x));
    (s, e.map_or(c.len(), |i| p + i))
}

#[cfg(unix)]
fn word_bound(c: &[char], mut p: usize, fwd: bool, ws_first: bool) -> usize {
    for want in [ws_first, !ws_first] {
        while (fwd && p < c.len() && c[p].is_whitespace() == want)
            || (!fwd && p > 0 && c[p - 1].is_whitespace() == want)
        {
            p = if fwd { p + 1 } else { p - 1 };
        }
    }
    p
}

#[cfg(unix)]
fn accept(b: &mut Buf, m: &Menu, dis: &mut bool, sel: &mut usize) {
    if let Some((val, _)) = m.4.get(*sel) {
        b.splice(m.1, m.2, val);
        *dis = !val.ends_with('/');
        if !*dis {
            *sel = 0;
        }
    }
}

#[cfg(unix)]
fn trunc(text: &str, max: usize) -> String {
    match max {
        0 => String::new(),
        _ if text.chars().count() <= max => text.into(),
        1 => "…".into(),
        _ => format!("{}…", text.chars().take(max - 1).collect::<String>()),
    }
}

#[cfg(unix)]
fn render(
    out: &mut io::Stdout,
    prompt: &str,
    b: &Buf,
    menu: Option<&Menu>,
    sel: usize,
    row: &mut usize,
) -> io::Result<()> {
    const MARKS: [(&str, &str); 2] = [("    ", ""), ("  \x1b[36;1m▸ ", "\x1b[0m")];
    let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
    let ok = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) } == 0;
    let c = (ws.ws_col as usize).max(20);
    let cols = if ok && ws.ws_col > 0 { c } else { 80 };
    if *row > 0 {
        write!(out, "\x1b[{}A", *row)?;
    }
    out.write_all(b"\r\x1b[J")?;
    let (pw0, _) = prompt.chars().fold((0, false), |(w, e), c| match (e, c) {
        (true, _) => (w, !c.is_ascii_alphabetic()),
        (false, '\x1b') => (w, true),
        _ => (w + 1, false),
    });
    let cbyte = b.byte_at(b.cur);
    let (mut total, mut crow, mut ccol, mut bpos) = (0, 0, 0, 0);
    for (i, part) in b.text.split('\n').enumerate() {
        let (pfx, pw) = match i {
            0 => (prompt, pw0),
            _ => ("\r\n  ", 2),
        };
        out.write_all(pfx.as_bytes())?;
        out.write_all(b.expand(part, true).as_bytes())?;
        let (lw, pend) = (pw + b.width(part), bpos + part.len());
        let lrows = lw.div_ceil(cols).max(1);
        if cbyte >= bpos && cbyte <= pend {
            let off = pw + b.width(&b.text[bpos..cbyte]);
            (crow, ccol) = if off == lw && lw > 0 && lw % cols == 0 {
                (total + lrows - 1, cols - 1)
            } else {
                (total + off / cols, off % cols)
            };
        }
        (total, bpos) = (total + lrows, pend + 1);
    }
    let mut mr = 0;
    if let Some(m) = menu {
        let (tot, max_w) = (m.4.len(), cols.saturating_sub(2).min(76));
        let top = sel.min(tot - 1).saturating_sub(4);
        let ws = top.min(tot.saturating_sub(8));
        let (we, budget) = ((ws + 8).min(tot), max_w.saturating_sub(4));
        for (off, (val, desc)) in m.4[ws..we].iter().enumerate() {
            let (mark, rst) = MARKS[usize::from(ws + off == sel)];
            if desc.is_empty() || budget <= 20 {
                let v = trunc(val, budget);
                write!(out, "\r\n{mark}{v}{rst}")?;
            } else {
                let nc = val.chars().count().clamp(16, 40);
                let nc = nc.min(budget.saturating_sub(2));
                let name = trunc(val, nc);
                let d = trunc(desc, budget.saturating_sub(nc + 1));
                write!(out, "\r\n{mark}{name:<nc$}{rst} \x1b[90m{d}\x1b[0m")?;
            }
        }
        let idx = sel + 1;
        let f = format!("↑/↓ navigate · Tab complete · Enter run · Esc close  ({idx}/{tot})");
        let f = trunc(&f, max_w.saturating_sub(2));
        write!(out, "\r\n  \x1b[90m{f}\x1b[0m")?;
        mr = we - ws + 1;
    }
    let up = total.saturating_sub(1 + crow) + mr;
    if up > 0 {
        write!(out, "\x1b[{up}A")?;
    }
    out.write_all(b"\r")?;
    if ccol > 0 {
        write!(out, "\x1b[{ccol}C")?;
    }
    out.flush()?;
    *row = crow;
    Ok(())
}

#[cfg(unix)]
enum Key {
    Char(char),
    Paste(String),
    Ctrl(u8),
}

#[cfg(unix)]
struct RawModeGuard(libc::c_int, libc::termios);

#[cfg(unix)]
impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let _ = io::stdout().write_all(b"\x1b[?2004l");
        let _ = io::stdout().flush();
        unsafe { libc::tcsetattr(self.0, libc::TCSAFLUSH, &self.1) };
    }
}

#[cfg(unix)]
fn read_byte(r: &mut io::StdinLock<'_>) -> io::Result<Option<u8>> {
    let mut b = [0u8; 1];
    Ok((r.read(&mut b)? > 0).then_some(b[0]))
}

#[cfg(unix)]
fn read_key(r: &mut io::StdinLock<'_>) -> io::Result<Option<Key>> {
    let Some(b) = read_byte(r)? else {
        return Ok(None);
    };
    let k = match b {
        0x01..=0x1a => Key::Ctrl(b + 0x60),
        0x7f => Key::Ctrl(b'h'),
        0x20..=0x7e => Key::Char(b as char),
        0xc0..=0xf7 => {
            let w = 2 + usize::from(b >= 0xe0) + usize::from(b >= 0xf0);
            let mut bytes = [b, 0, 0, 0];
            if r.read_exact(&mut bytes[1..w]).is_err() {
                return Ok(Some(Key::Ctrl(0)));
            }
            let s = std::str::from_utf8(&bytes[..w]).ok();
            s.and_then(|x| x.chars().next())
                .map_or(Key::Ctrl(0), Key::Char)
        }
        0x1b => {
            let mut pfd = libc::pollfd {
                fd: libc::STDIN_FILENO,
                events: libc::POLLIN,
                revents: 0,
            };
            let ready = unsafe { libc::poll(&mut pfd, 1, 20) };
            if ready <= 0 || (pfd.revents & libc::POLLIN) == 0 {
                return Ok(Some(Key::Ctrl(b'E')));
            }
            let mut seq = Vec::new();
            match read_byte(r)? {
                None => return Ok(Some(Key::Ctrl(b'E'))),
                Some(b'\r' | b'\n') => return Ok(Some(Key::Ctrl(b'j'))),
                Some(0x7f | 0x08) => return Ok(Some(Key::Ctrl(b'w'))),
                Some(b'b' | b'B') => return Ok(Some(Key::Ctrl(b'L'))),
                Some(b'f' | b'F') => return Ok(Some(Key::Ctrl(b'R'))),
                Some(b'd' | b'D') => return Ok(Some(Key::Ctrl(b'W'))),
                Some(b'O') => seq.extend(read_byte(r)?),
                Some(b'[') => {
                    while seq.len() < 16
                        && let Some(c) = read_byte(r)?
                    {
                        seq.push(c);
                        if (0x40..=0x7e).contains(&c) {
                            break;
                        }
                    }
                }
                _ => return Ok(Some(Key::Ctrl(0))),
            }
            if seq == b"200~" {
                let mut buf = Vec::new();
                while let Some(c) = read_byte(r)? {
                    buf.push(c);
                    if buf.ends_with(b"\x1b[201~") {
                        buf.truncate(buf.len() - 6);
                        break;
                    }
                }
                return Ok(Some(Key::Paste(String::from_utf8_lossy(&buf).into_owned())));
            }
            let hit = CSI.split(' ').find_map(|p| {
                let (k, v) = p.split_once(':')?;
                (k.as_bytes() == seq.as_slice()).then(|| v.as_bytes()[0])
            });
            Key::Ctrl(hit.unwrap_or(0))
        }
        _ => Key::Ctrl(0),
    };
    Ok(Some(k))
}
