//! Fast regex-based code outline extractor.
use std::{fs::File, io::Read, path::Path, sync::OnceLock};

use regex::Regex;
use serde::{Deserialize, Serialize};

const MAX_OUTLINE_BYTES: u64 = 5 * 1024 * 1024;
const MAX_SIG_CHARS: usize = 120;
const GEN_RE: &str = r"^(?:pub\s+|export\s+|async\s+|static\s+)*(class|interface|struct|enum|trait|function|fn|def|func|type|module|mod|const)\s+([A-Za-z_][A-Za-z0-9_]*)";
const CMTS: &[&str] = &["#", "//", "/*", "--", ";"];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct OutlineSymbol {
    pub kind: String,
    pub name: String,
    pub line: usize,
    pub signature: String,
}
type Compiled = Vec<(&'static str, Regex)>;

const EXP: &str = r#"%P (?:pub(?:\([^)]*\))?\s+)?
%X (?:export\s+)?(?:default\s+)?
%E (?:export\s+)?
%I ([A-Za-z_][A-Za-z0-9_]*)
%J ([A-Za-z_$][A-Za-z0-9_$]*)
%W [A-Za-z_][A-Za-z0-9_]*
%C (?:const|override|final|noexcept|\s)
%A (?:async\s+)?(?:function\b|\([^)]*\)\s*(?::[^=]+)?=>|[A-Za-z_$][\w$]*\s*=>)
%M (?:(?:public|private|protected|static|async|override|readonly|get|set|abstract)\s+)*
%Q (?:(?:static|inline|virtual|extern|constexpr|consteval|explicit|friend|unsigned|signed|const|volatile|struct|enum|class)\s+)*"#;

const LANGS: &[&str] = &[
    r#"fn ^\s*%P(?:const\s+|async\s+|unsafe\s+|extern\s+(?:"[^"]*"\s+)?)*fn\s+%I
struct ^\s*%Pstruct\s+%I
enum ^\s*%Penum\s+%I
trait ^\s*%P(?:unsafe\s+)?trait\s+%I
impl ^\s*(?:unsafe\s+)?impl(?:\s*<[^>]*>)?\s+(.+?)\s*(?:\{|where\b|$)
mod ^\s*%Pmod\s+%I
type ^\s*%Ptype\s+%I
const ^\s*%P(?:const|static)\s+%I\s*:"#,
    r#"class ^\s*%X(?:abstract\s+)?class\s+%J
interface ^\s*%Xinterface\s+%J
type ^\s*%Etype\s+%J\s*(?:<[^>]*>)?\s*=
enum ^\s*%E(?:const\s+)?enum\s+%J
fn ^\s*%X(?:async\s+)?function\s*\*?\s*%J
fn ^\s*%E(?:const|let|var)\s+%J\s*(?::[^=]+)?=\s*%A
const ^%Econst\s+%J\s*(?::[^=]+)?=
method ^\s+%M%J\s*(?:<[^>]*>)?\s*\([^)]*\)\s*(?::\s*[^{;]+)?\s*\{"#,
    r#"class ^\s*class\s+%I
fn ^\s*(?:async\s+)?def\s+%I
const ^([A-Z][A-Z0-9_]+)\s*(?::[^=]+)?="#,
    r#"method ^\s*func\s+\([^)]+\)\s+%I
fn ^\s*func\s+%I
struct ^\s*type\s+%I\s+struct\b
interface ^\s*type\s+%I\s+interface\b
type ^\s*type\s+%I\s+
const ^\s*const\s+%I\b"#,
    r#"class ^\s*(?:template\s*<[^>]*>\s*)?class\s+(?:%W\s+)*%I\s*(?::|\{|$)
struct ^\s*(?:typedef\s+)?struct\s+%I\s*(?::|\{|$)
enum ^\s*(?:typedef\s+)?enum(?:\s+class)?\s+%I\s*(?::|\{|$)
mod ^\s*namespace\s+([A-Za-z_][A-Za-z0-9_:]*)
type ^\s*using\s+%I\s*=
type ^\s*typedef\s+.+?\s+%I\s*;
fn ^\s*%Q(?:[A-Za-z_][A-Za-z0-9_:<>,*&]*\s+)+([A-Za-z_~][A-Za-z0-9_:]*)\s*\([^;]*\)%C*(?:\{|;|$)"#,
];

fn compile_rules(spec: &'static str) -> Compiled {
    let exp: Vec<_> = EXP.lines().filter_map(|l| l.split_once(' ')).collect();
    let mut out = Vec::new();
    for (k, p) in spec.lines().filter_map(|l| l.split_once(' ')) {
        let s = exp.iter().fold(p.to_string(), |a, (t, r)| a.replace(t, r));
        out.push((k, Regex::new(&s).expect("invalid outline regex")));
    }
    out
}
pub fn outline_file(path: &Path) -> Result<Vec<OutlineSymbol>, String> {
    let (p, mut buf) = (path.display(), Vec::new());
    let f = File::open(path).map_err(|e| format!("Failed to open '{p}': {e}"))?;
    let n = f.take(MAX_OUTLINE_BYTES + 1).read_to_end(&mut buf);
    n.map_err(|e| format!("Failed to read '{p}': {e}"))?;
    match (buf.len() as u64 > MAX_OUTLINE_BYTES, buf.contains(&0)) {
        (true, _) => return Err(format!("File '{p}' exceeds 5 MB outline limit")),
        (_, true) => return Err(format!("File '{p}' appears to be binary")),
        _ => {}
    }
    let text = String::from_utf8(buf).map_err(|e| format!("Invalid UTF-8 in '{p}': {e}"))?;
    let raw = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let lang = match raw.to_ascii_lowercase().as_str() {
        "rs" => Some(0),
        "ts" | "tsx" | "js" | "jsx" | "mjs" | "cjs" => Some(1),
        "py" => Some(2),
        "go" => Some(3),
        "c" | "cpp" | "cc" | "cxx" | "h" | "hpp" | "hh" => Some(4),
        _ => None,
    };
    Ok(extract_symbols(&text, lang))
}
pub fn format_outline(symbols: &[OutlineSymbol]) -> String {
    let row = |s: &OutlineSymbol| format!("{:>4}: {:<9} {}", s.line, s.kind, s.signature);
    let out: Vec<_> = symbols.iter().map(row).collect();
    if !out.is_empty() {
        out.join("\n")
    } else {
        "(no symbols found)".into()
    }
}
fn sym(kind: &str, name: &str, line: usize, sig: &str) -> OutlineSymbol {
    let mut it = sig.char_indices();
    let signature = match (it.nth(MAX_SIG_CHARS - 1), it.next()) {
        (Some((i, _)), Some(_)) => format!("{}…", &sig[..i]),
        _ => sig.into(),
    };
    OutlineSymbol {
        kind: kind.into(),
        name: name.into(),
        line,
        signature,
    }
}
fn is_c_comment(t: &str, in_block: &mut bool) -> bool {
    let src = (*in_block).then_some(t).or_else(|| t.strip_prefix("/*"));
    let rest = match src.map(|s| s.split_once("*/")) {
        Some(Some((_, r))) => r,
        Some(None) => {
            *in_block = true;
            return true;
        }
        None => t,
    };
    *in_block = false;
    let r = rest.trim();
    r.is_empty() || r.starts_with("//")
}
fn extract_symbols(content: &str, lang: Option<usize>) -> Vec<OutlineSymbol> {
    let Some(id) = lang else {
        return extract_generic(content);
    };
    static CACHE: OnceLock<[Compiled; 5]> = OnceLock::new();
    let rules = &CACHE.get_or_init(|| std::array::from_fn(|i| compile_rules(LANGS[i])))[id];
    let (mut out, mut in_block, mut py_cls) = (Vec::new(), false, Vec::<usize>::new());
    for (idx, line) in content.lines().enumerate() {
        let t = line.trim();
        let skip = (id != 2 && is_c_comment(t, &mut in_block))
            || (id == 2 && t.is_empty())
            || (matches!(id, 0 | 2 | 4) && t.starts_with('#'));
        if skip {
            continue;
        }
        let indent = line.len() - line.trim_start_matches([' ', '\t']).len();
        while id == 2 && py_cls.last().is_some_and(|&top| indent <= top) {
            py_cls.pop();
        }
        for &(rk, ref re) in rules {
            if id == 4 && rk == "fn" && t[..t.find('(').unwrap_or(t.len())].contains('=') {
                continue;
            }
            let Some(cap) = re.captures(line) else {
                continue;
            };
            let r = cap[1].trim();
            let n = r.trim_end_matches('{').trim();
            let name = if rk == "impl" { n } else { r };
            let kw = match (id, rk) {
                (1, "method") => "if for while switch catch function return with do else super",
                (4, "fn") => "if for while switch return sizeof catch delete new throw else do",
                _ => "",
            };
            if kw.split(' ').any(|k| k == name) {
                break;
            }
            if (id, rk) == (2, "class") {
                py_cls.push(indent);
            }
            let kind = match (id, rk) {
                (2, "fn") if !py_cls.is_empty() => "method",
                (4, "fn") if name.contains("::") => "method",
                _ => rk,
            };
            out.push(sym(kind, name, idx + 1, t));
            break;
        }
    }
    out
}
fn extract_generic(content: &str) -> Vec<OutlineSymbol> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(GEN_RE).expect("invalid outline regex"));
    let mut out = Vec::new();
    for (i, l) in content.lines().enumerate() {
        let t = l.trim();
        if t.is_empty() || CMTS.iter().any(|p| t.starts_with(p)) {
            continue;
        }
        if let Some(c) = re.captures(t) {
            let k = match &c[1] {
                "function" | "def" | "func" => "fn",
                "module" => "mod",
                x => x,
            };
            out.push(sym(k, &c[2], i + 1, t));
        }
    }
    out
}
