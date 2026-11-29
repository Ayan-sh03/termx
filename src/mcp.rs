use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Clone, Debug, Deserialize, Default)]
pub struct McpServerConfig {
    #[serde(default)]
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: HashMap<String, String>,
    #[serde(default)]
    pub disabled: bool,
    /// "stdio" is supported; other transports are skipped.
    #[serde(default, rename = "type")]
    pub transport: Option<String>,
    #[serde(default)]
    pub timeout: Option<u64>,
    /// Tool names that should be auto-approved (Claude/Cursor style).
    #[serde(default, rename = "alwaysAllow")]
    pub always_allow: Vec<String>,
}

#[derive(Deserialize, Default)]
struct McpFile {
    #[serde(default, rename = "mcpServers", alias = "servers")]
    servers: HashMap<String, McpServerConfig>,
}

pub struct McpTool {
    pub full_name: String,
    pub tool: String,
    pub description: String,
    pub schema: Value,
}

struct McpClient {
    server: String,
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    next_id: u64,
    timeout: Duration,
    tools: Vec<McpTool>,
}

impl McpClient {
    fn start(server: &str, config: &McpServerConfig) -> Result<Self, String> {
        if let Some(kind) = &config.transport
            && !kind.eq_ignore_ascii_case("stdio")
        {
            return Err(format!(
                "transport '{}' is not supported (stdio only)",
                kind
            ));
        }
        if config.command.trim().is_empty() {
            return Err("no command configured".to_string());
        }
        let mut command = Command::new(&config.command);
        command
            .args(&config.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (key, value) in &config.env {
            command.env(key, value);
        }
        let mut child = command
            .spawn()
            .map_err(|e| format!("failed to start '{}': {}", config.command, e))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "server has no stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "server has no stdout".to_string())?;
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if tx.send(line).is_err() {
                    break;
                }
            }
        });

        let mut client = Self {
            server: server.to_string(),
            child,
            stdin,
            lines: rx,
            next_id: 1,
            timeout: Duration::from_secs(config.timeout.unwrap_or(120).clamp(1, 600)),
            tools: Vec::new(),
        };
        client.initialize()?;
        client.load_tools()?;
        Ok(client)
    }

    fn initialize(&mut self) -> Result<(), String> {
        let params = json!({
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "termx", "version": env!("CARGO_PKG_VERSION")}
        });
        self.request_with("initialize", params, Duration::from_secs(15))?;
        self.notify("notifications/initialized", json!({}))?;
        Ok(())
    }

    fn load_tools(&mut self) -> Result<(), String> {
        let result = self.request_with("tools/list", json!({}), Duration::from_secs(15))?;
        let Some(items) = result.get("tools").and_then(|v| v.as_array()) else {
            return Ok(());
        };
        for item in items {
            let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let description = item
                .get("description")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            let schema = item
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            self.tools.push(McpTool {
                full_name: tool_name(&self.server, name),
                tool: name.to_string(),
                description,
                schema,
            });
        }
        Ok(())
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        let message = json!({"jsonrpc": "2.0", "method": method, "params": params});
        self.write(&message)
    }

    fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let timeout = self.timeout;
        self.request_with(method, params, timeout)
    }

    fn request_with(
        &mut self,
        method: &str,
        params: Value,
        timeout: Duration,
    ) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        let message = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        self.write(&message)?;

        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(format!(
                    "MCP server '{}' timed out on {}",
                    self.server, method
                ));
            }
            let line = match self.lines.recv_timeout(remaining) {
                Ok(line) => line,
                Err(RecvTimeoutError::Timeout) => {
                    return Err(format!(
                        "MCP server '{}' timed out on {}",
                        self.server, method
                    ));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(format!("MCP server '{}' closed its stdout", self.server));
                }
            };
            let Ok(value) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if value.get("id").and_then(|v| v.as_u64()) != Some(id) {
                continue;
            }
            if let Some(error) = value.get("error") {
                return Err(format!(
                    "MCP server '{}' error: {}",
                    self.server,
                    crate::ui::truncate(&error.to_string(), 500)
                ));
            }
            return Ok(value.get("result").cloned().unwrap_or(Value::Null));
        }
    }

    fn write(&mut self, value: &Value) -> Result<(), String> {
        let mut line = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        line.push(b'\n');
        self.stdin
            .write_all(&line)
            .and_then(|_| self.stdin.flush())
            .map_err(|e| format!("failed to write to MCP server '{}': {}", self.server, e))
    }

    fn call(&mut self, tool: &str, arguments: &Value) -> Result<String, String> {
        let result = self.request("tools/call", json!({"name": tool, "arguments": arguments}))?;
        let text = result
            .get("content")
            .and_then(|v| v.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| {
                        if item.get("type").and_then(|v| v.as_str()) == Some("text") {
                            item.get("text").and_then(|v| v.as_str())
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .unwrap_or_default();
        let is_error = result
            .get("isError")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        if is_error {
            return Err(if text.is_empty() {
                "MCP tool returned an error".to_string()
            } else {
                text
            });
        }
        if text.is_empty() {
            Ok(result.to_string())
        } else {
            Ok(text)
        }
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// A set of running MCP stdio servers and their tools.
pub struct McpManager {
    clients: Vec<McpClient>,
    tools: Vec<(String, usize, String)>, // full name, client index, original name
    pub errors: Vec<String>,
    allowed: Vec<String>,
}

impl Default for McpManager {
    fn default() -> Self {
        Self::empty()
    }
}

impl McpManager {
    pub fn empty() -> Self {
        Self {
            clients: Vec::new(),
            tools: Vec::new(),
            errors: Vec::new(),
            allowed: Vec::new(),
        }
    }

    /// Start every stdio server configured in `.mcp.json`, `.termx/mcp.json`
    /// and `~/.config/termx/mcp.json`. Failures are reported but non-fatal.
    pub fn start(project_root: &Path, trust_project: bool) -> Self {
        if std::env::var("TERMX_NO_MCP").ok().as_deref() == Some("1") {
            return Self::empty();
        }
        let configs = load_configs(project_root, trust_project);
        let mut manager = Self::empty();
        for (name, config) in configs {
            if config.disabled {
                continue;
            }
            match McpClient::start(&name, &config) {
                Ok(client) => {
                    let index = manager.clients.len();
                    for tool in &client.tools {
                        if manager
                            .tools
                            .iter()
                            .any(|(full, _, _)| full == &tool.full_name)
                        {
                            continue;
                        }
                        manager
                            .tools
                            .push((tool.full_name.clone(), index, tool.tool.clone()));
                        if config
                            .always_allow
                            .iter()
                            .any(|name| name == "*" || name == &tool.tool)
                        {
                            manager.allowed.push(tool.full_name.clone());
                        }
                    }
                    manager.clients.push(client);
                }
                Err(err) => {
                    manager.errors.push(format!("{}: {}", name, err));
                }
            }
        }
        manager
    }

    pub fn server_count(&self) -> usize {
        self.clients.len()
    }

    pub fn tool_count(&self) -> usize {
        self.tools.len()
    }

    /// OpenAI tool schemas for every MCP tool.
    pub fn schemas(&self) -> Vec<Value> {
        let mut schemas = Vec::new();
        for client in &self.clients {
            for tool in &client.tools {
                schemas.push(json!({
                    "type": "function",
                    "function": {
                        "name": tool.full_name,
                        "description": format!("[MCP:{}] {}", client.server, tool.description),
                        "parameters": tool.schema,
                    }
                }));
            }
        }
        schemas
    }

    /// MCP tools configured with `alwaysAllow`, as permission allow rules.
    pub fn allowed_tools(&self) -> Vec<String> {
        self.allowed.clone()
    }

    pub fn descriptions(&self) -> Vec<String> {
        self.tools.iter().map(|(full, _, _)| full.clone()).collect()
    }

    pub fn call(&mut self, full_name: &str, arguments: &Value) -> Result<String, String> {
        let (_, client_index, tool) = self
            .tools
            .iter()
            .find(|(full, _, _)| full == full_name)
            .ok_or_else(|| format!("unknown MCP tool '{}'", full_name))?;
        let client = self
            .clients
            .get_mut(*client_index)
            .ok_or_else(|| "MCP client disappeared".to_string())?;
        client.call(tool, arguments)
    }
}

fn load_configs(project_root: &Path, trust_project: bool) -> Vec<(String, McpServerConfig)> {
    let mut files: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        files.push(
            PathBuf::from(home)
                .join(".config")
                .join("termx")
                .join("mcp.json"),
        );
    }
    if trust_project {
        files.push(project_root.join(".mcp.json"));
        files.push(project_root.join(".termx").join("mcp.json"));
    }

    let mut merged: HashMap<String, McpServerConfig> = HashMap::new();
    for path in files {
        let Ok(data) = std::fs::read_to_string(&path) else {
            continue;
        };
        let file: McpFile = match serde_json::from_str(&data) {
            Ok(file) => file,
            Err(err) => {
                eprintln!("warning: invalid MCP config {}: {}", path.display(), err);
                continue;
            }
        };
        for (name, config) in file.servers {
            merged.insert(name, config);
        }
    }
    let mut entries: Vec<(String, McpServerConfig)> = merged.into_iter().collect();
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    entries
}

fn tool_name(server: &str, tool: &str) -> String {
    let mut name = format!("mcp__{}__{}", sanitize(server), sanitize(tool));
    if name.len() > 64 {
        name.truncate(64);
    }
    name
}

fn sanitize(value: &str) -> String {
    value
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_openai_safe() {
        assert_eq!(
            tool_name("my server", "do/thing"),
            "mcp__my_server__do_thing"
        );
    }

    #[test]
    fn loads_and_merges_configs() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join(".mcp.json"),
            r#"{"mcpServers":{"a":{"command":"echo","args":["hi"]},"b":{"command":"x","disabled":true}}}"#,
        )
        .unwrap();
        let configs = load_configs(dir.path(), true);
        assert_eq!(configs.len(), 2);
        let a = configs.iter().find(|(name, _)| name == "a").unwrap();
        assert_eq!(a.1.command, "echo");
        assert_eq!(a.1.args, vec!["hi"]);
    }
}
