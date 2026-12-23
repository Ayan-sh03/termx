use serde_json::{Value, json};

/// Legacy tool alias names hidden from default model schemas to save tokens.
pub const LEGACY_TOOLS: &[&str] = &[
    "search_in_files",
    "run_shell",
    "list_dir",
    "insert_in_file",
    "ask_orackle",
];

#[derive(Clone)]
pub struct ToolRegistry {
    schemas: Value,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolRegistry {
    pub fn new() -> Self {
        let schemas = json!([
            {
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "description": "List the entries of a directory. Directories end with '/'.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Directory path (default '.')"}
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a text file with line numbers, or list a directory. Files are capped at 10MB and 2000 lines by default.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Path to the file or directory"},
                            "start_line": {"type": "integer", "description": "First line to return (1-based)"},
                            "end_line": {"type": "integer", "description": "Last line to return (inclusive)"}
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a file. Parent directories are created. Read an existing file before overwriting it.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Path of the file to write"},
                            "content": {"type": "string", "description": "Full file content"}
                        },
                        "required": ["path", "content"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Replace an exact string in a file. Fails if the string is absent or appears multiple times unless replace_all is true.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Path to the file"},
                            "old_str": {"type": "string", "description": "Exact text to replace, including whitespace"},
                            "new_str": {"type": "string", "description": "Replacement text"},
                            "replace_all": {"type": "boolean", "description": "Replace every occurrence (default false)"}
                        },
                        "required": ["path", "old_str", "new_str"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "insert_in_file",
                    "description": "Insert content before or after a unique anchor string in a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "File to modify"},
                            "anchor": {"type": "string", "description": "Unique existing string to anchor on"},
                            "content": {"type": "string", "description": "Content to insert"},
                            "position": {"type": "string", "enum": ["before", "after"], "description": "Insert before or after the anchor"}
                        },
                        "required": ["path", "anchor", "content", "position"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "glob",
                    "description": "Find files by glob pattern (supports *, ?, **). Example: **/*.rs. Skips .git, target and node_modules.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "Glob pattern, e.g. src/**/*.rs"},
                            "path": {"type": "string", "description": "Root directory (default '.')"}
                        },
                        "required": ["pattern"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "grep",
                    "description": "Search file contents with a regular expression. Returns path:line:text. Use include to filter file names.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "Regular expression (Rust regex syntax)"},
                            "path": {"type": "string", "description": "File or directory to search (default '.')"},
                            "include": {"type": "string", "description": "Glob filter for file names, e.g. *.rs"},
                            "case_sensitive": {"type": "boolean", "description": "Case-sensitive match (default true)"},
                            "fixed_strings": {"type": "boolean", "description": "Treat pattern as a literal string"},
                            "max_results": {"type": "integer", "description": "Maximum matches (default 200)"}
                        },
                        "required": ["pattern"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "search_in_files",
                    "description": "Legacy alias for grep. Recursive regex search.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "description": "Regular expression"},
                            "path": {"type": "string", "description": "File or directory"},
                            "case_sensitive": {"type": "boolean", "description": "Case-sensitive (default true)"}
                        },
                        "required": ["pattern", "path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Run a shell command. Returns stdout and stderr. Default timeout 120s (max 600s). Dangerous commands are blocked.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Command to run with sh -c"},
                            "timeout": {"type": "integer", "description": "Timeout in seconds (1-600, default 120)"},
                            "run_in_background": {"type": "boolean", "description": "Start in the background and return a log path instead of waiting"}
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_shell",
                    "description": "Legacy alias for bash. 30 second timeout.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Command to run"}
                        },
                        "required": ["command"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "webfetch",
                    "description": "Fetch an http(s) URL and return readable text/markdown/HTML. Use for documentation.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "URL to fetch"},
                            "format": {"type": "string", "enum": ["markdown", "text", "html"], "description": "Output format (default markdown)"},
                            "timeout": {"type": "integer", "description": "Timeout seconds (1-120, default 30)"}
                        },
                        "required": ["url"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "todowrite",
                    "description": "Replace the session todo list. Use for multi-step tasks. Status: pending|in_progress|completed|cancelled.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "todos": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "id": {"type": "string"},
                                        "content": {"type": "string"},
                                        "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "cancelled"]},
                                        "priority": {"type": "string", "enum": ["high", "medium", "low"]}
                                    },
                                    "required": ["content", "status"]
                                }
                            }
                        },
                        "required": ["todos"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "todoread",
                    "description": "Show the current todo list.",
                    "parameters": {"type": "object", "properties": {}}
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "task",
                    "description": "Run a focused subagent with its own context and return its final report. Use explore for read-only research, plan for a plan, general for implementation.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string", "description": "Short 3-5 word task label"},
                            "prompt": {"type": "string", "description": "Complete instructions and context for the subagent"},
                            "subagent_type": {"type": "string", "description": "general, explore, plan, or a custom agent id from .termx/agents"},
                            "isolation": {"type": "string", "enum": ["none", "worktree"], "description": "Use 'worktree' to run the subagent in an isolated git worktree"}
                        },
                        "required": ["description", "prompt"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "ask_user",
                    "description": "Ask the user a question and wait for an answer. Interactive sessions only.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string", "description": "Question to ask"},
                            "options": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Optional suggested answers"
                            }
                        },
                        "required": ["question"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "skill",
                    "description": "Load a skill's full instructions by id. Available skills are listed in the system prompt.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "description": "Skill id, e.g. 'review'"},
                            "name": {"type": "string", "description": "Alias for id"}
                        },
                        "required": []
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "apply_patch",
                    "description": "Apply a multi-file patch using *** Begin Patch / *** Add File / *** Update File / *** Delete File blocks.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "patch": {"type": "string", "description": "Patch text in the standard apply_patch format"}
                        },
                        "required": ["patch"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "websearch",
                    "description": "Search the web with DuckDuckGo and return titles, URLs and snippets.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query"},
                            "max_results": {"type": "integer", "description": "Maximum results (default 8)"}
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "lsp",
                    "description": "Code intelligence via LSP (diagnostics, definition, references, hover, symbols). Falls back to fast outline for symbols.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "action": {
                                "type": "string",
                                "enum": ["diagnostics", "definition", "references", "hover", "symbols"],
                                "description": "LSP query to run"
                            },
                            "path": {"type": "string", "description": "File path (optional for diagnostics)"},
                            "line": {"type": "integer", "description": "1-based line number (for definition/references/hover)"},
                            "col": {"type": "integer", "description": "1-based column number (for definition/references/hover)"}
                        },
                        "required": ["action"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "oracle",
                    "description": "Ask a read-only expert agent for a second opinion when stuck. Provide deep context; it cannot read files itself.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Detailed description of the problem"}
                        },
                        "required": ["query"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "ask_orackle",
                    "description": "Ask a read-only expert agent for a second opinion when stuck. Provide deep context; it cannot read files itself.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Detailed description of the problem"}
                        },
                        "required": ["query"]
                    }
                }
            }
        ]);
        Self { schemas }
    }

    pub fn schemas(&self) -> &Value {
        &self.schemas
    }

    /// Schemas visible to the model for the current mode and disabled list.
    /// Legacy alias schemas are omitted by default.
    #[cfg(test)]
    pub fn allowed_schemas(&self, plan_mode: bool, disabled: &[String]) -> Value {
        self.allowed_schemas_with_legacy(plan_mode, disabled, false)
    }

    /// Schemas visible to the model for the current mode, disabled list, and legacy flag.
    pub fn allowed_schemas_with_legacy(
        &self,
        plan_mode: bool,
        disabled: &[String],
        include_legacy: bool,
    ) -> Value {
        let tools = self.schemas.as_array().cloned().unwrap_or_default();
        let filtered: Vec<Value> = tools
            .into_iter()
            .filter(|tool| {
                let name = tool
                    .pointer("/function/name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !include_legacy && LEGACY_TOOLS.contains(&name) {
                    return false;
                }
                if disabled.iter().any(|d| d == name) {
                    return false;
                }
                if plan_mode && !crate::permissions::is_read_only(name) {
                    return false;
                }
                true
            })
            .collect();
        Value::Array(filtered)
    }

    pub fn tool_names(&self) -> Vec<String> {
        self.schemas
            .as_array()
            .map(|tools| {
                tools
                    .iter()
                    .filter_map(|t| t.pointer("/function/name").and_then(|v| v.as_str()))
                    .map(|s| s.to_string())
                    .collect()
            })
            .unwrap_or_default()
    }
}
