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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        match ext.as_deref() {
            Some("rs") => Self::Rust,
            Some("ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs") => Self::TypeScript,
            Some("py") => Self::Python,
            Some("go") => Self::Go,
            Some("c" | "cpp" | "cc" | "cxx" | "h" | "hpp" | "hh") => Self::Cpp,
            _ => Self::Generic,
        }
    }
}

/// Extracts a concise symbol outline from `path`.
///
/// Supports Rust, TypeScript/JavaScript, Python, Go, C/C++, and falls back to
/// generic declaration matching for other text files. Files larger than 5 MB
/// are rejected.
pub fn outline_file(path: &Path) -> Result<Vec<OutlineSymbol>, String> {
    let content = read_capped_text(path)?;
    let lang = Language::from_path(path);
    Ok(extract_symbols(&content, lang))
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

fn extract_symbols(content: &str, lang: Language) -> Vec<OutlineSymbol> {
    match lang {
        Language::Rust => extract_rust(content),
        Language::TypeScript => extract_typescript(content),
        Language::Python => extract_python(content),
        Language::Go => extract_go(content),
        Language::Cpp => extract_cpp(content),
        Language::Generic => extract_generic(content),
    }
}

fn truncate_signature(trimmed: &str) -> String {
    let count = trimmed.chars().count();
    if count <= MAX_SIGNATURE_CHARS {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(MAX_SIGNATURE_CHARS - 1).collect();
        out.push('…');
        out
    }
}

fn make_symbol(kind: &str, name: &str, line: usize, trimmed: &str) -> OutlineSymbol {
    OutlineSymbol {
        kind: kind.to_string(),
        name: name.to_string(),
        line,
        signature: truncate_signature(trimmed),
    }
}

/// Advances block-comment state for C-style `/* ... */` comments and returns
/// whether the line is comment-only and should be skipped.
fn is_c_comment_line(trimmed: &str, in_block: &mut bool) -> bool {
    if *in_block {
        if let Some(end_idx) = trimmed.find("*/") {
            *in_block = false;
            let rest = trimmed[end_idx + 2..].trim();
            return rest.is_empty() || rest.starts_with("//");
        }
        return true;
    }
    if trimmed.is_empty() || trimmed.starts_with("//") {
        return true;
    }
    if let Some(after_open) = trimmed.strip_prefix("/*") {
        if let Some(end_idx) = after_open.find("*/") {
            let rest = after_open[end_idx + 2..].trim();
            return rest.is_empty() || rest.starts_with("//");
        }
        *in_block = true;
        return true;
    }
    false
}

fn regex_once(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("invalid outline regex"))
}

fn extract_rust(content: &str) -> Vec<OutlineSymbol> {
    static FN_RE: OnceLock<Regex> = OnceLock::new();
    static STRUCT_RE: OnceLock<Regex> = OnceLock::new();
    static ENUM_RE: OnceLock<Regex> = OnceLock::new();
    static TRAIT_RE: OnceLock<Regex> = OnceLock::new();
    static IMPL_RE: OnceLock<Regex> = OnceLock::new();
    static MOD_RE: OnceLock<Regex> = OnceLock::new();
    static TYPE_RE: OnceLock<Regex> = OnceLock::new();
    static CONST_RE: OnceLock<Regex> = OnceLock::new();

    let fn_re = regex_once(
        &FN_RE,
        r#"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const\s+|async\s+|unsafe\s+|extern\s+(?:"[^"]*"\s+)?)*fn\s+([A-Za-z_][A-Za-z0-9_]*)"#,
    );
    let struct_re = regex_once(
        &STRUCT_RE,
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)",
    );
    let enum_re = regex_once(
        &ENUM_RE,
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?enum\s+([A-Za-z_][A-Za-z0-9_]*)",
    );
    let trait_re = regex_once(
        &TRAIT_RE,
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?trait\s+([A-Za-z_][A-Za-z0-9_]*)",
    );
    let impl_re = regex_once(
        &IMPL_RE,
        r"^\s*(?:unsafe\s+)?impl(?:\s*<[^>]*>)?\s+(.+?)\s*(?:\{|where\b|$)",
    );
    let mod_re = regex_once(
        &MOD_RE,
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?mod\s+([A-Za-z_][A-Za-z0-9_]*)",
    );
    let type_re = regex_once(
        &TYPE_RE,
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?type\s+([A-Za-z_][A-Za-z0-9_]*)",
    );
    let const_re = regex_once(
        &CONST_RE,
        r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:const|static)\s+([A-Za-z_][A-Za-z0-9_]*)\s*:",
    );

    let mut symbols = Vec::new();
    let mut in_block = false;
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if is_c_comment_line(trimmed, &mut in_block) || trimmed.starts_with('#') {
            continue;
        }
        let line_no = idx + 1;
        if let Some(c) = fn_re.captures(line) {
            symbols.push(make_symbol("fn", &c[1], line_no, trimmed));
        } else if let Some(c) = struct_re.captures(line) {
            symbols.push(make_symbol("struct", &c[1], line_no, trimmed));
        } else if let Some(c) = enum_re.captures(line) {
            symbols.push(make_symbol("enum", &c[1], line_no, trimmed));
        } else if let Some(c) = trait_re.captures(line) {
            symbols.push(make_symbol("trait", &c[1], line_no, trimmed));
        } else if let Some(c) = impl_re.captures(line) {
            let name = c[1].trim().trim_end_matches('{').trim();
            symbols.push(make_symbol("impl", name, line_no, trimmed));
        } else if let Some(c) = mod_re.captures(line) {
            symbols.push(make_symbol("mod", &c[1], line_no, trimmed));
        } else if let Some(c) = type_re.captures(line) {
            symbols.push(make_symbol("type", &c[1], line_no, trimmed));
        } else if let Some(c) = const_re.captures(line) {
            symbols.push(make_symbol("const", &c[1], line_no, trimmed));
        }
    }
    symbols
}

fn extract_typescript(content: &str) -> Vec<OutlineSymbol> {
    static CLASS_RE: OnceLock<Regex> = OnceLock::new();
    static IFACE_RE: OnceLock<Regex> = OnceLock::new();
    static TYPE_RE: OnceLock<Regex> = OnceLock::new();
    static ENUM_RE: OnceLock<Regex> = OnceLock::new();
    static FN_RE: OnceLock<Regex> = OnceLock::new();
    static ARROW_RE: OnceLock<Regex> = OnceLock::new();
    static CONST_RE: OnceLock<Regex> = OnceLock::new();
    static METHOD_RE: OnceLock<Regex> = OnceLock::new();

    let class_re = regex_once(
        &CLASS_RE,
        r"^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    );
    let iface_re = regex_once(
        &IFACE_RE,
        r"^\s*(?:export\s+)?(?:default\s+)?interface\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    );
    let type_re = regex_once(
        &TYPE_RE,
        r"^\s*(?:export\s+)?type\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*=",
    );
    let enum_re = regex_once(
        &ENUM_RE,
        r"^\s*(?:export\s+)?(?:const\s+)?enum\s+([A-Za-z_$][A-Za-z0-9_$]*)",
    );
    let fn_re = regex_once(
        &FN_RE,
        r"^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)",
    );
    let arrow_re = regex_once(
        &ARROW_RE,
        r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|[A-Za-z_$][A-Za-z0-9_$]*\s*=>)",
    );
    let const_re = regex_once(
        &CONST_RE,
        r"^(?:export\s+)?const\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=]+)?=",
    );
    let method_re = regex_once(
        &METHOD_RE,
        r"^\s+(?:(?:public|private|protected|static|async|override|readonly|get|set|abstract)\s+)*([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*\([^)]*\)\s*(?::\s*[^{;]+)?\s*\{",
    );

    let mut symbols = Vec::new();
    let mut in_block = false;
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if is_c_comment_line(trimmed, &mut in_block) {
            continue;
        }
        let line_no = idx + 1;
        if let Some(c) = class_re.captures(line) {
            symbols.push(make_symbol("class", &c[1], line_no, trimmed));
        } else if let Some(c) = iface_re.captures(line) {
            symbols.push(make_symbol("interface", &c[1], line_no, trimmed));
        } else if let Some(c) = type_re.captures(line) {
            symbols.push(make_symbol("type", &c[1], line_no, trimmed));
        } else if let Some(c) = enum_re.captures(line) {
            symbols.push(make_symbol("enum", &c[1], line_no, trimmed));
        } else if let Some(c) = fn_re.captures(line) {
            symbols.push(make_symbol("fn", &c[1], line_no, trimmed));
        } else if let Some(c) = arrow_re.captures(line) {
            symbols.push(make_symbol("fn", &c[1], line_no, trimmed));
        } else if let Some(c) = const_re.captures(line) {
            symbols.push(make_symbol("const", &c[1], line_no, trimmed));
        } else if let Some(c) = method_re.captures(line) {
            let name = &c[1];
            if !is_js_keyword(name) {
                symbols.push(make_symbol("method", name, line_no, trimmed));
            }
        }
    }
    symbols
}

fn is_js_keyword(name: &str) -> bool {
    matches!(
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
    )
}

fn extract_python(content: &str) -> Vec<OutlineSymbol> {
    static CLASS_RE: OnceLock<Regex> = OnceLock::new();
    static DEF_RE: OnceLock<Regex> = OnceLock::new();
    static CONST_RE: OnceLock<Regex> = OnceLock::new();

    let class_re = regex_once(&CLASS_RE, r"^(\s*)class\s+([A-Za-z_][A-Za-z0-9_]*)");
    let def_re = regex_once(
        &DEF_RE,
        r"^(\s*)(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)",
    );
    let const_re = regex_once(&CONST_RE, r"^([A-Z][A-Z0-9_]+)\s*(?::[^=]+)?=");

    let mut symbols = Vec::new();
    let mut class_indents: Vec<usize> = Vec::new();

    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line.chars().take_while(|c| *c == ' ' || *c == '\t').count();
        while let Some(&top) = class_indents.last() {
            if indent <= top {
                class_indents.pop();
            } else {
                break;
            }
        }

        let line_no = idx + 1;
        if let Some(c) = class_re.captures(line) {
            class_indents.push(indent);
            symbols.push(make_symbol("class", &c[2], line_no, trimmed));
        } else if let Some(c) = def_re.captures(line) {
            let kind = if class_indents.is_empty() {
                "fn"
            } else {
                "method"
            };
            symbols.push(make_symbol(kind, &c[2], line_no, trimmed));
        } else if let Some(c) = const_re.captures(line) {
            symbols.push(make_symbol("const", &c[1], line_no, trimmed));
        }
    }
    symbols
}

fn extract_go(content: &str) -> Vec<OutlineSymbol> {
    static METHOD_RE: OnceLock<Regex> = OnceLock::new();
    static FN_RE: OnceLock<Regex> = OnceLock::new();
    static STRUCT_RE: OnceLock<Regex> = OnceLock::new();
    static IFACE_RE: OnceLock<Regex> = OnceLock::new();
    static TYPE_RE: OnceLock<Regex> = OnceLock::new();
    static CONST_RE: OnceLock<Regex> = OnceLock::new();

    let method_re = regex_once(
        &METHOD_RE,
        r"^\s*func\s+\([^)]+\)\s+([A-Za-z_][A-Za-z0-9_]*)",
    );
    let fn_re = regex_once(&FN_RE, r"^\s*func\s+([A-Za-z_][A-Za-z0-9_]*)");
    let struct_re = regex_once(
        &STRUCT_RE,
        r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+struct\b",
    );
    let iface_re = regex_once(
        &IFACE_RE,
        r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+interface\b",
    );
    let type_re = regex_once(&TYPE_RE, r"^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+");
    let const_re = regex_once(&CONST_RE, r"^\s*const\s+([A-Za-z_][A-Za-z0-9_]*)\b");

    let mut symbols = Vec::new();
    let mut in_block = false;
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if is_c_comment_line(trimmed, &mut in_block) {
            continue;
        }
        let line_no = idx + 1;
        if let Some(c) = method_re.captures(line) {
            symbols.push(make_symbol("method", &c[1], line_no, trimmed));
        } else if let Some(c) = fn_re.captures(line) {
            symbols.push(make_symbol("fn", &c[1], line_no, trimmed));
        } else if let Some(c) = struct_re.captures(line) {
            symbols.push(make_symbol("struct", &c[1], line_no, trimmed));
        } else if let Some(c) = iface_re.captures(line) {
            symbols.push(make_symbol("interface", &c[1], line_no, trimmed));
        } else if let Some(c) = type_re.captures(line) {
            symbols.push(make_symbol("type", &c[1], line_no, trimmed));
        } else if let Some(c) = const_re.captures(line) {
            symbols.push(make_symbol("const", &c[1], line_no, trimmed));
        }
    }
    symbols
}

fn extract_cpp(content: &str) -> Vec<OutlineSymbol> {
    static CLASS_RE: OnceLock<Regex> = OnceLock::new();
    static STRUCT_RE: OnceLock<Regex> = OnceLock::new();
    static ENUM_RE: OnceLock<Regex> = OnceLock::new();
    static NS_RE: OnceLock<Regex> = OnceLock::new();
    static USING_RE: OnceLock<Regex> = OnceLock::new();
    static TYPEDEF_RE: OnceLock<Regex> = OnceLock::new();
    static FN_RE: OnceLock<Regex> = OnceLock::new();

    let class_re = regex_once(
        &CLASS_RE,
        r"^\s*(?:template\s*<[^>]*>\s*)?class\s+(?:[A-Za-z_][A-Za-z0-9_]*\s+)*([A-Za-z_][A-Za-z0-9_]*)\s*(?::|\{|$)",
    );
    let struct_re = regex_once(
        &STRUCT_RE,
        r"^\s*(?:typedef\s+)?struct\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::|\{|$)",
    );
    let enum_re = regex_once(
        &ENUM_RE,
        r"^\s*(?:typedef\s+)?enum(?:\s+class)?\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?::|\{|$)",
    );
    let ns_re = regex_once(&NS_RE, r"^\s*namespace\s+([A-Za-z_][A-Za-z0-9_:]*)");
    let using_re = regex_once(&USING_RE, r"^\s*using\s+([A-Za-z_][A-Za-z0-9_]*)\s*=");
    let typedef_re = regex_once(
        &TYPEDEF_RE,
        r"^\s*typedef\s+.+?\s+([A-Za-z_][A-Za-z0-9_]*)\s*;",
    );
    let fn_re = regex_once(
        &FN_RE,
        r"^\s*(?:(?:static|inline|virtual|extern|constexpr|consteval|explicit|friend|unsigned|signed|const|volatile|struct|enum|class)\s+)*(?:[A-Za-z_][A-Za-z0-9_:<>,*&]*\s+)+([A-Za-z_~][A-Za-z0-9_:]*)\s*\([^;]*\)\s*(?:const|override|final|noexcept|\s)*(?:\{|;|$)",
    );

    let mut symbols = Vec::new();
    let mut in_block = false;
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if is_c_comment_line(trimmed, &mut in_block) || trimmed.starts_with('#') {
            continue;
        }
        let line_no = idx + 1;
        if let Some(c) = class_re.captures(line) {
            symbols.push(make_symbol("class", &c[1], line_no, trimmed));
        } else if let Some(c) = struct_re.captures(line) {
            symbols.push(make_symbol("struct", &c[1], line_no, trimmed));
        } else if let Some(c) = enum_re.captures(line) {
            symbols.push(make_symbol("enum", &c[1], line_no, trimmed));
        } else if let Some(c) = ns_re.captures(line) {
            symbols.push(make_symbol("mod", &c[1], line_no, trimmed));
        } else if let Some(c) = using_re.captures(line) {
            symbols.push(make_symbol("type", &c[1], line_no, trimmed));
        } else if let Some(c) = typedef_re.captures(line) {
            symbols.push(make_symbol("type", &c[1], line_no, trimmed));
        } else if !has_assign_before_paren(trimmed)
            && let Some(c) = fn_re.captures(line)
        {
            let name = &c[1];
            if !is_cpp_keyword(name) {
                let kind = if name.contains("::") { "method" } else { "fn" };
                symbols.push(make_symbol(kind, name, line_no, trimmed));
            }
        }
    }
    symbols
}

fn has_assign_before_paren(line: &str) -> bool {
    let paren = line.find('(').unwrap_or(line.len());
    line[..paren].contains('=')
}

fn is_cpp_keyword(name: &str) -> bool {
    matches!(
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
    )
}

fn extract_generic(content: &str) -> Vec<OutlineSymbol> {
    static GENERIC_RE: OnceLock<Regex> = OnceLock::new();
    let re = regex_once(
        &GENERIC_RE,
        r"^(?:pub\s+|export\s+|async\s+|static\s+)*(class|interface|struct|enum|trait|function|fn|def|func|type|module|mod|const)\s+([A-Za-z_][A-Za-z0-9_]*)",
    );

    let mut symbols = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("//")
            || trimmed.starts_with("/*")
            || trimmed.starts_with("--")
            || trimmed.starts_with(';')
        {
            continue;
        }
        if let Some(c) = re.captures(trimmed) {
            let kind = match &c[1] {
                "function" | "def" | "func" => "fn",
                "module" => "mod",
                other => other,
            };
            symbols.push(make_symbol(kind, &c[2], idx + 1, trimmed));
        }
    }
    symbols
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
