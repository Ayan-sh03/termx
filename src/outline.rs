//! Fast regex-based code outline extractor.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

/// Maximum file size (5 MB) read when extracting an outline.
const MAX_OUTLINE_BYTES: u64 = 5 * 1024 * 1024;
/// Maximum character length of a symbol signature.
const MAX_SIGNATURE_CHARS: usize = 120;

/// A single symbol discovered in a source file outline.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct OutlineSymbol {
    /// Symbol kind (e.g. `"fn"`, `"struct"`, `"enum"`, `"trait"`, `"impl"`,
    /// `"mod"`, `"class"`, `"interface"`, `"type"`, `"const"`, `"method"`).
    pub kind: String,
    /// Identifier or short header name for the symbol.
    pub name: String,
    /// 1-based line number where the symbol is declared.
    pub line: usize,
    /// Trimmed source line, truncated to 120 characters.
    pub signature: String,
}

#[derive(Clone, Copy)]
enum Language {
    Rust,
    TypeScript,
    Python,
    Go,
    Cpp,
    Generic,
}

impl Language {
    fn from_path(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("rs") => Self::Rust,
            Some("ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs") => Self::TypeScript,
            Some("py") => Self::Python,
            Some("go") => Self::Go,
            Some("c" | "cpp" | "cc" | "cxx" | "h" | "hpp" | "hh") => Self::Cpp,
            _ => Self::Generic,
        }
    }
}

type RuleTable = &'static [(&'static str, &'static str)];

const RUST_RULES: RuleTable = &[
    (
        "fn",
        r#"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+|async\s+|unsafe\s+|extern\s+(?:"[^"]*"\s+)?)*fn\s+([A-Za-z_][A-Za-z0-9_]*)"#,
    ),
    (
        "struct",
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)",
    ),
    (
        "enum",
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)",
    ),
    (
        "trait",
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)",
    ),
    (
        "impl",
        r"^\s*(?:unsafe\s+)?impl(?:\s*<[^>]*>)?\s+(.+?)\s*(?:\{|where\b|$)",
    ),
    (
        "mod",
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)",
    ),
    (
        "type",
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?type\s+([A-Za-z_][A-Za-z0-9_]*)",
    ),
    (
        "const",
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const|static)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:",
    ),
];

const TS_RULES: RuleTable = &[
    (
        "class",
        r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    ),
    (
        "interface",
        r"^\s*(?:export\s+)?(?:default\s+)?interface\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    ),
    (
        "type",
        r"^\s*(?:export\s+)?type\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*=",
    ),
    (
        "enum",
        r"^\s*(?:export\s+)?(?:const\s+)?enum\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    ),
    (
        "fn",
        r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)",
    ),
    (
        "fn",
        r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|[A-Za-z_$][A-Za-z0-9_$]*\s*=>)",
    ),
    (
        "const",
        r"^(?:export\s+)?const\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=",
    ),
    (
        "method",
        r"^\s+(?:(?:public|private|protected|static|async|override|readonly|get|set|abstract)\s+)*([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*\([^)]*\)\s*(?::\s*[^{;]+)?\s*\{",
    ),
];

const PY_RULES: RuleTable = &[
    ("class", r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)"),
    ("fn", r"^\s*(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)"),
    ("const", r"^([A-Z][A-Z0-9_]+)\s*(?::[^=]+)?="),
];

const GO_RULES: RuleTable = &[
    ("method", r"^\s*func\s+\([^)]+\)\s+([A-Za-z_][A-Za-z0-9_]*)"),
    ("fn", r"^\s*func\s+([A-Za-z_][A-Za-z0-9_]*)"),
    ("struct", r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+struct\b"),
    (
        "interface",
        r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+interface\b",
    ),
    ("type", r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+"),
    ("const", r"^\s*const\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
];

const CPP_RULES: RuleTable = &[
    (
        "class",
        r"^\s*(?:template\s*<[^>]*>\s*)?class\s+(?:[A-Za-z_][A-Za-z0-9_]*\s+)*([A-Za-z_][A-Za-z0-9_]*)\s*(?::|\{|$)",
    ),
    (
        "struct",
        r"^\s*(?:typedef\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::|\{|$)",
    ),
    (
        "enum",
        r"^\s*(?:typedef\s+)?enum(?:\s+class)?\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::|\{|$)",
    ),
    ("mod", r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_:]*)"),
    ("type", r"^\s*using\s+([A-Za-z_][A-Za-z0-9_]*)\s*="),
    ("type", r"^\s*typedef\s+.+?\s+([A-Za-z_][A-Za-z0-9_]*)\s*;"),
    (
        "fn",
        r"^\s*(?:(?:static|inline|virtual|extern|constexpr|consteval|explicit|friend|unsigned|signed|const|volatile|struct|enum|class)\s+)*(?:[A-Za-z_][A-Za-z0-9_:<>,*&]*\s+)+([A-Za-z_~][A-Za-z0-9_:]*)\s*\([^;]*\)\s*(?:const|override|final|noexcept|\s)*(?:\{|;|$)",
    ),
];

/// Extracts a concise symbol outline from `path`.
///
/// Supports Rust, TypeScript/JavaScript, Python, Go, C/C++, and falls back to
/// generic declaration matching for other text files. Files larger than 5 MB
/// are rejected.
pub fn outline_file(path: &Path) -> Result<Vec<OutlineSymbol>, String> {
    let content = read_capped_text(path)?;
    Ok(extract_symbols(&content, Language::from_path(path)))
}

/// Formats outline symbols into a concise, line-numbered text block.
pub fn format_outline(symbols: &[OutlineSymbol]) -> String {
    if symbols.is_empty() {
        return "(no symbols found)".to_string();
    }
    symbols
        .iter()
        .map(|s| format!("{:>4}: {:<9} {}", s.line, s.kind, s.signature))
        .collect::<Vec<_>>()
        .join("\n")
}

fn read_capped_text(path: &Path) -> Result<String, String> {
    let file = File::open(path).map_err(|e| format!("Failed to open '{}': {e}", path.display()))?;
    let meta = file
        .metadata()
        .map_err(|e| format!("Failed to stat '{}': {e}", path.display()))?;
    if meta.len() > MAX_OUTLINE_BYTES {
        return Err(format!(
            "File '{}' exceeds 5 MB outline limit ({} bytes)",
            path.display(),
            meta.len()
        ));
    }
    let mut buf = Vec::new();
    file.take(MAX_OUTLINE_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("Failed to read '{}': {e}", path.display()))?;
    if buf.len() as u64 > MAX_OUTLINE_BYTES {
        return Err(format!(
            "File '{}' exceeds 5 MB outline limit",
            path.display()
        ));
    }
    if buf.contains(&0) {
        return Err(format!("File '{}' appears to be binary", path.display()));
    }
    String::from_utf8(buf).map_err(|e| format!("File '{}' is not valid UTF-8: {e}", path.display()))
}

fn truncate_signature(trimmed: &str) -> String {
    if trimmed.chars().count() <= MAX_SIGNATURE_CHARS {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(MAX_SIGNATURE_CHARS - 1).collect();
        out.push('…');
        out
    }
}

fn is_c_comment_line(trimmed: &str, in_block: &mut bool) -> bool {
    if *in_block {
        let Some(end) = trimmed.find("*/") else {
            return true;
        };
        *in_block = false;
        let rest = trimmed[end + 2..].trim();
        return rest.is_empty() || rest.starts_with("//");
    }
    if trimmed.is_empty() || trimmed.starts_with("//") {
        return true;
    }
    if let Some(after) = trimmed.strip_prefix("/*") {
        if let Some(end) = after.find("*/") {
            let rest = after[end + 2..].trim();
            return rest.is_empty() || rest.starts_with("//");
        }
        *in_block = true;
        return true;
    }
    false
}

fn compiled(
    cell: &'static OnceLock<Vec<(&'static str, Regex)>>,
    defs: RuleTable,
) -> &'static [(&'static str, Regex)] {
    cell.get_or_init(|| {
        defs.iter()
            .map(|&(k, p)| (k, Regex::new(p).expect("invalid outline regex")))
            .collect()
    })
}

fn is_filtered_keyword(lang: Language, kind: &str, name: &str) -> bool {
    match (lang, kind) {
        (Language::TypeScript, "method") => matches!(
            name,
            "if" | "for"
                | "while"
                | "switch"
                | "catch"
                | "function"
                | "return"
                | "with"
                | "do"
                | "else"
                | "super"
        ),
        (Language::Cpp, "fn") => matches!(
            name,
            "if" | "for"
                | "while"
                | "switch"
                | "return"
                | "sizeof"
                | "catch"
                | "delete"
                | "new"
                | "throw"
                | "else"
                | "do"
        ),
        _ => false,
    }
}

fn extract_symbols(content: &str, lang: Language) -> Vec<OutlineSymbol> {
    if matches!(lang, Language::Generic) {
        return extract_generic(content);
    }
    static RS: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    static TS: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    static PY: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    static GO: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();
    static CPP: OnceLock<Vec<(&'static str, Regex)>> = OnceLock::new();

    let (rules, c_comments, skip_hash) = match lang {
        Language::Rust => (compiled(&RS, RUST_RULES), true, true),
        Language::TypeScript => (compiled(&TS, TS_RULES), true, false),
        Language::Python => (compiled(&PY, PY_RULES), false, true),
        Language::Go => (compiled(&GO, GO_RULES), true, false),
        Language::Cpp => (compiled(&CPP, CPP_RULES), true, true),
        Language::Generic => unreachable!(),
    };

    let mut symbols = Vec::new();
    let mut in_block = false;
    let mut py_classes: Vec<usize> = Vec::new();

    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if (c_comments && is_c_comment_line(trimmed, &mut in_block))
            || (!c_comments && trimmed.is_empty())
            || (skip_hash && trimmed.starts_with('#'))
        {
            continue;
        }
        let indent = if matches!(lang, Language::Python) {
            let n = line.chars().take_while(|c| *c == ' ' || *c == '\t').count();
            while py_classes.last().is_some_and(|&top| n <= top) {
                py_classes.pop();
            }
            n
        } else {
            0
        };
        for &(raw_kind, ref re) in rules {
            if matches!(lang, Language::Cpp)
                && raw_kind == "fn"
                && trimmed[..trimmed.find('(').unwrap_or(trimmed.len())].contains('=')
            {
                continue;
            }
            let Some(cap) = re.captures(line) else {
                continue;
            };
            let mut name = cap[1].trim();
            if raw_kind == "impl" {
                name = name.trim_end_matches('{').trim();
            }
            if is_filtered_keyword(lang, raw_kind, name) {
                break;
            }
            let kind = match (lang, raw_kind) {
                (Language::Python, "class") => {
                    py_classes.push(indent);
                    "class"
                }
                (Language::Python, "fn") if !py_classes.is_empty() => "method",
                (Language::Cpp, "fn") if name.contains("::") => "method",
                _ => raw_kind,
            };
            symbols.push(OutlineSymbol {
                kind: kind.to_string(),
                name: name.to_string(),
                line: idx + 1,
                signature: truncate_signature(trimmed),
            });
            break;
        }
    }
    symbols
}

fn extract_generic(content: &str) -> Vec<OutlineSymbol> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"^(?:pub\s+|export\s+|async\s+|static\s+)*(class|interface|struct|enum|trait|function|fn|def|func|type|module|mod|const)\s+([A-Za-z_][A-Za-z0-9_]*)")
            .expect("invalid outline regex")
    });
    content
        .lines()
        .enumerate()
        .filter_map(|(idx, line)| {
            let trimmed = line.trim();
            if trimmed.is_empty()
                || ["#", "//", "/*", "--", ";"]
                    .iter()
                    .any(|p| trimmed.starts_with(p))
            {
                return None;
            }
            let cap = re.captures(trimmed)?;
            let kind = match &cap[1] {
                "function" | "def" | "func" => "fn",
                "module" => "mod",
                other => other,
            };
            Some(OutlineSymbol {
                kind: kind.to_string(),
                name: cap[2].to_string(),
                line: idx + 1,
                signature: truncate_signature(trimmed),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::TempDir;

    fn write_and_outline(dir: &TempDir, name: &str, body: &str) -> Vec<OutlineSymbol> {
        let path = dir.path().join(name);
        fs::write(&path, body).expect("write test fixture");
        outline_file(&path).expect("outline should succeed")
    }

    #[test]
    fn test_rust_outline() {
        let dir = TempDir::new().unwrap();
        let src = r#"
// pub fn commented_out() {}
/*
pub struct BlockCommented;
*/
pub mod inner;
pub const MAX_ITEMS: usize = 42;
pub type Alias = Vec<String>;

pub struct Engine {
    running: bool,
}

pub enum State {
    Idle,
    Running,
}

pub trait Runnable {
    fn run(&self);
}

impl Runnable for Engine {
    fn run(&self) {}
}

pub async fn start_engine(name: &str) -> Result<(), String> {
    Ok(())
}
"#;
        let symbols = write_and_outline(&dir, "sample.rs", src);
        let pairs: Vec<(&str, &str)> = symbols
            .iter()
            .map(|s| (s.kind.as_str(), s.name.as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("mod", "inner"),
                ("const", "MAX_ITEMS"),
                ("type", "Alias"),
                ("struct", "Engine"),
                ("enum", "State"),
                ("trait", "Runnable"),
                ("fn", "run"),
                ("impl", "Runnable for Engine"),
                ("fn", "run"),
                ("fn", "start_engine"),
            ]
        );
        assert!(format_outline(&symbols).contains("start_engine"));
    }

    #[test]
    fn test_typescript_outline() {
        let dir = TempDir::new().unwrap();
        let src = r#"
// export function ignored() {}
export const VERSION = "1.0.0";
export type Id = string;
export interface Service {
  start(): void;
}
export enum Mode {
  Fast,
  Safe,
}
export class Worker {
  public async runTask(id: Id): Promise<void> {
    if (id) {
      return;
    }
  }
}
export async function boot(name: string): Promise<void> {}
export const helper = (x: number): number => x + 1;
"#;
        let symbols = write_and_outline(&dir, "sample.ts", src);
        let pairs: Vec<(&str, &str)> = symbols
            .iter()
            .map(|s| (s.kind.as_str(), s.name.as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("const", "VERSION"),
                ("type", "Id"),
                ("interface", "Service"),
                ("enum", "Mode"),
                ("class", "Worker"),
                ("method", "runTask"),
                ("fn", "boot"),
                ("fn", "helper"),
            ]
        );
    }

    #[test]
    fn test_python_outline() {
        let dir = TempDir::new().unwrap();
        let src = r#"
# def commented(): pass
MAX_RETRIES = 3

class Client:
    def __init__(self, url: str) -> None:
        self.url = url

    async def fetch(self) -> bytes:
        return b""

def main() -> None:
    pass
"#;
        let symbols = write_and_outline(&dir, "sample.py", src);
        let pairs: Vec<(&str, &str)> = symbols
            .iter()
            .map(|s| (s.kind.as_str(), s.name.as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("const", "MAX_RETRIES"),
                ("class", "Client"),
                ("method", "__init__"),
                ("method", "fetch"),
                ("fn", "main"),
            ]
        );
    }

    #[test]
    fn test_go_outline() {
        let dir = TempDir::new().unwrap();
        let src = r#"
package main

// func commented() {}
const DefaultPort = 8080

type Handler interface {
    Serve() error
}

type Server struct {
    port int
}

type Port int

func NewServer(port int) *Server {
    return &Server{port: port}
}

func (s *Server) Start() error {
    return nil
}
"#;
        let symbols = write_and_outline(&dir, "sample.go", src);
        let pairs: Vec<(&str, &str)> = symbols
            .iter()
            .map(|s| (s.kind.as_str(), s.name.as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("const", "DefaultPort"),
                ("interface", "Handler"),
                ("struct", "Server"),
                ("type", "Port"),
                ("fn", "NewServer"),
                ("method", "Start"),
            ]
        );
    }

    #[test]
    fn test_signature_truncation_and_empty_format() {
        let long_sig = "a".repeat(200);
        let truncated = truncate_signature(&long_sig);
        assert_eq!(truncated.chars().count(), MAX_SIGNATURE_CHARS);
        assert!(truncated.ends_with('…'));
        assert_eq!(format_outline(&[]), "(no symbols found)");
    }
}
