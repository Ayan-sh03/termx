use serde_json::{Map, Value, json};

/// Legacy tool alias names hidden from default model schemas to save tokens.
pub const LEGACY_TOOLS: &[&str] = &[
    "search_in_files",
    "run_shell",
    "list_dir",
    "insert_in_file",
    "ask_orackle",
];
const TODOS: &str = r#"{"type":"array","items":{"type":"object","properties":{"id":{"type":"string"},"content":{"type":"string"},"status":{"type":"string","enum":["pending","in_progress","completed","cancelled"]},"priority":{"type":"string","enum":["high","medium","low"]}},"required":["content","status"]}}"#;
const SPECS: &str = "list_dir\tList the entries of a directory. Directories end with '/'.\tpath!:s:Directory path (default '.')
read_file\tRead a text file with line numbers, or list a directory. Files are capped at 10MB and 2000 lines by default.\tpath!:s:Path to the file or directory;start_line:i:First line to return (1-based);end_line:i:Last line to return (inclusive)
write_file\tCreate or overwrite a file. Parent directories are created. Read an existing file before overwriting it.\tpath!:s:Path of the file to write;content!:s:Full file content
edit_file\tReplace an exact string in a file. Fails if the string is absent or appears multiple times unless replace_all is true.\tpath!:s:Path to the file;old_str!:s:Exact text to replace, including whitespace;new_str!:s:Replacement text;replace_all:b:Replace every occurrence (default false)
insert_in_file\tInsert content before or after a unique anchor string in a file.\tpath!:s:File to modify;anchor!:s:Unique existing string to anchor on;content!:s:Content to insert;position!:e:before|after:Insert before or after the anchor
glob\tFind files by glob pattern (supports *, ?, **). Example: **/*.rs. Skips .git, target and node_modules.\tpattern!:s:Glob pattern, e.g. src/**/*.rs;path:s:Root directory (default '.')
grep\tSearch file contents with a regular expression. Returns path:line:text. Use include to filter file names.\tpattern!:s:Regular expression (Rust regex syntax);path:s:File or directory to search (default '.');include:s:Glob filter for file names, e.g. *.rs;case_sensitive:b:Case-sensitive match (default true);fixed_strings:b:Treat pattern as a literal string;max_results:i:Maximum matches (default 200)
search_in_files\tLegacy alias for grep. Recursive regex search.\tpattern!:s:Regular expression;path!:s:File or directory;case_sensitive:b:Case-sensitive (default true)
bash\tRun a shell command. Returns stdout and stderr. Default timeout 120s (max 600s). Dangerous commands are blocked.\tcommand!:s:Command to run with sh -c;timeout:i:Timeout in seconds (1-600, default 120);run_in_background:b:Start in the background and return a log path instead of waiting
run_shell\tLegacy alias for bash. 30 second timeout.\tcommand!:s:Command to run
webfetch\tFetch an http(s) URL and return readable text/markdown/HTML. Use for documentation.\turl!:s:URL to fetch;format:e:markdown|text|html:Output format (default markdown);timeout:i:Timeout seconds (1-120, default 30)
todowrite\tReplace the session todo list. Use for multi-step tasks. Status: pending|in_progress|completed|cancelled.\ttodos!:todos:
todoread\tShow the current todo list.\t
task\tRun a focused subagent with its own context and return its final report. Use explore for read-only research, plan for a plan, general for implementation.\tdescription!:s:Short 3-5 word task label;prompt!:s:Complete instructions and context for the subagent;subagent_type:s:general, explore, plan, or a custom agent id from .termx/agents;isolation:e:none|worktree:Use 'worktree' to run the subagent in an isolated git worktree
ask_user\tAsk the user a question and wait for an answer. Interactive sessions only.\tquestion!:s:Question to ask;options:sa:Optional suggested answers
skill\tLoad a skill's full instructions by id. Available skills are listed in the system prompt.\tid:s:Skill id, e.g. 'review';name:s:Alias for id
apply_patch\tApply a multi-file patch using *** Begin Patch / *** Add File / *** Update File / *** Delete File blocks.\tpatch!:s:Patch text in the standard apply_patch format
websearch\tSearch the web with DuckDuckGo and return titles, URLs and snippets.\tquery!:s:Search query;max_results:i:Maximum results (default 8)
lsp\tCode intelligence via LSP (diagnostics, definition, references, hover, symbols). Falls back to fast outline for symbols.\taction!:e:diagnostics|definition|references|hover|symbols:LSP query to run;path:s:File path (optional for diagnostics);line:i:1-based line number (for definition/references/hover);col:i:1-based column number (for definition/references/hover)
oracle\tAsk a read-only expert agent for a second opinion when stuck. Provide deep context; it cannot read files itself.\tquery!:s:Detailed description of the problem
ask_orackle\tAsk a read-only expert agent for a second opinion when stuck. Provide deep context; it cannot read files itself.\tquery!:s:Detailed description of the problem";

fn build_schema(spec: &str) -> Value {
    let mut it = spec.splitn(3, '\t');
    let (name, desc) = (it.next().unwrap(), it.next().unwrap());
    let (mut props, mut req) = (Map::new(), Vec::new());
    for item in it.next().unwrap_or("").split(';').filter(|s| !s.is_empty()) {
        let mut p = item.splitn(3, ':');
        let (k, ty, d) = (p.next().unwrap(), p.next().unwrap(), p.next().unwrap_or(""));
        let key = k.strip_suffix('!').unwrap_or(k);
        if key.len() != k.len() {
            req.push(key);
        }
        let val = match ty {
            "s" => json!({"type": "string", "description": d}),
            "i" => json!({"type": "integer", "description": d}),
            "b" => json!({"type": "boolean", "description": d}),
            "sa" => json!({"type": "array", "items": {"type": "string"}, "description": d}),
            "todos" => serde_json::from_str(TODOS).unwrap(),
            _ => d.split_once(':').map(|(v, d)| json!({"type": "string", "enum": v.split('|').collect::<Vec<_>>(), "description": d})).unwrap(),
        };
        props.insert(key.into(), val);
    }
    let mut params = json!({"type": "object", "properties": props});
    if !req.is_empty() || name == "skill" {
        params["required"] = json!(req);
    }
    json!({"type": "function", "function": {"name": name, "description": desc, "parameters": params}})
}
fn tool_name(t: &Value) -> &str {
    t["function"]["name"].as_str().unwrap_or("")
}

#[derive(Clone)]
pub struct ToolRegistry(Value);
impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}
impl ToolRegistry {
    pub fn new() -> Self {
        Self(SPECS.lines().map(build_schema).collect())
    }
    pub fn schemas(&self) -> &Value {
        &self.0
    }
    #[cfg(test)]
    pub fn allowed_schemas(&self, plan_mode: bool, disabled: &[String]) -> Value {
        self.allowed_schemas_with_legacy(plan_mode, disabled, false)
    }
    pub fn allowed_schemas_with_legacy(&self, plan: bool, off: &[String], leg: bool) -> Value {
        let arr = self.0.as_array().unwrap();
        let ok = |n: &str| (leg || !LEGACY_TOOLS.contains(&n)) && !off.iter().any(|d| d == n);
        let keep = |t: &&Value| {
            ok(tool_name(t)) && (!plan || crate::permissions::is_read_only(tool_name(t)))
        };
        arr.iter().filter(keep).cloned().collect()
    }
    pub fn tool_names(&self) -> Vec<String> {
        let arr = self.0.as_array().unwrap();
        arr.iter().map(|t| tool_name(t).into()).collect()
    }
}
