use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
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
    pub url: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default)]
    pub disabled: bool,
    /// "stdio" is supported natively; "http" (Streamable HTTP) is supported in Code Mode.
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

/// A set of running MCP servers and their tools (either direct stdio clients
/// or an in-process `nucage::Sandbox` when Code Mode is enabled).
pub struct McpManager {
    clients: Vec<McpClient>,
    tools: Vec<(String, usize, String)>, // full name, client index, original name
    pub errors: Vec<String>,
    allowed: Vec<String>,
    codemode: bool,
    codemode_servers: usize,
    upstream_tools: usize,
    sandbox: Option<Arc<nucage::Sandbox>>,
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
            codemode: false,
            codemode_servers: 0,
            upstream_tools: 0,
            sandbox: None,
        }
    }

    /// Start every stdio server configured in `.mcp.json`, `.termx/mcp.json`
    /// and `~/.config/termx/mcp.json`. Failures are reported but non-fatal.
    #[allow(dead_code)]
    pub fn start(project_root: &Path, trust_project: bool) -> Self {
        Self::start_with_options(project_root, trust_project, false)
    }

    /// Start configured MCP servers, optionally wrapping them in an in-process
    /// `nucage::Sandbox` (Code Mode) that exposes only `search_tools` and `execute_nu`.
    pub fn start_with_options(project_root: &Path, trust_project: bool, codemode: bool) -> Self {
        if std::env::var("TERMX_NO_MCP").ok().as_deref() == Some("1") {
            return Self::empty();
        }
        let configs = load_configs(project_root, trust_project);
        if codemode {
            return Self::start_codemode(configs);
        }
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

    fn start_codemode(configs: Vec<(String, McpServerConfig)>) -> Self {
        let mut manager = Self::empty();
        manager.codemode = true;

        let mut upstream_config = nucage::UpstreamConfig::default();
        let mut server_always_allow: HashMap<String, Vec<String>> = HashMap::new();

        for (name, config) in configs {
            if config.disabled {
                continue;
            }
            match to_nucage_server(&config) {
                Ok(server) => {
                    server_always_allow.insert(name.clone(), config.always_allow);
                    upstream_config.servers.insert(name, server);
                }
                Err(err) => {
                    manager.errors.push(format!("{}: {}", name, err));
                }
            }
        }

        if upstream_config.servers.is_empty() {
            return manager;
        }

        // `Upstreams::connect_config_resilient` creates its own Tokio runtime and
        // calls `block_on`, so run it off any caller Tokio worker thread.
        let connect_result = std::thread::spawn(move || {
            nucage::Upstreams::connect_config_resilient(upstream_config)
        })
        .join();

        let (upstreams, errs) = match connect_result {
            Ok(Ok(pair)) => pair,
            Ok(Err(err)) => {
                manager.errors.push(format!("codemode: {err:#}"));
                return manager;
            }
            Err(_) => {
                manager
                    .errors
                    .push("codemode: upstream connection thread panicked".to_string());
                return manager;
            }
        };

        manager.errors.extend(errs);
        let connected_names = upstreams.server_names();
        manager.codemode_servers = upstreams.server_count();
        manager.upstream_tools = upstreams.catalog().tools.len();

        if manager.upstream_tools > 0 {
            let (registry, catalog) = nucage::ToolRegistry::from_upstreams(upstreams);
            match nucage::Sandbox::new(Arc::new(registry), catalog) {
                Ok(sandbox) => {
                    manager.sandbox = Some(Arc::new(sandbox));
                    manager.allowed.push("search_tools".to_string());
                    let allow_execute = !connected_names.is_empty()
                        && connected_names.iter().all(|name| {
                            server_always_allow.get(name).is_some_and(|rules| {
                                rules.iter().any(|r| r == "*" || r == "execute_nu")
                            })
                        });
                    if allow_execute {
                        manager.allowed.push("execute_nu".to_string());
                    }
                }
                Err(err) => {
                    manager
                        .errors
                        .push(format!("codemode: failed to build sandbox: {err:#}"));
                }
            }
        }

        manager
    }

    pub fn is_codemode(&self) -> bool {
        self.codemode
    }

    pub fn sandbox(&self) -> Option<Arc<nucage::Sandbox>> {
        self.sandbox.clone()
    }

    pub fn upstream_tool_count(&self) -> usize {
        self.upstream_tools
    }

    pub fn sandbox_stats(&self) -> Option<nucage::SandboxStats> {
        self.sandbox.as_ref().map(|sandbox| sandbox.stats())
    }

    pub fn server_count(&self) -> usize {
        if self.codemode {
            self.codemode_servers
        } else {
            self.clients.len()
        }
    }

    pub fn tool_count(&self) -> usize {
        if self.codemode {
            if self.sandbox.is_some() { 2 } else { 0 }
        } else {
            self.tools.len()
        }
    }

    /// OpenAI tool schemas for every exposed MCP tool (or the 2 nucage meta-tools in Code Mode).
    pub fn schemas(&self) -> Vec<Value> {
        if self.codemode {
            let Some(sandbox) = &self.sandbox else {
                return Vec::new();
            };
            return vec![
                json!({
                    "type": "function",
                    "function": {
                        "name": "search_tools",
                        "description": nucage::SEARCH_TOOLS_DESCRIPTION,
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "Keyword or namespace to search for"
                                },
                                "detail": {
                                    "type": "boolean",
                                    "description": "Return full JSON schemas for top 3 matches"
                                }
                            },
                            "required": ["query"]
                        }
                    }
                }),
                json!({
                    "type": "function",
                    "function": {
                        "name": "execute_nu",
                        "description": nucage::execute_nu_description(sandbox.catalog()),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "code": {
                                    "type": "string",
                                    "description": "Nushell pipeline calling upstream tools"
                                }
                            },
                            "required": ["code"]
                        }
                    }
                }),
            ];
        }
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
        if self.codemode {
            if self.sandbox.is_some() {
                vec!["search_tools".to_string(), "execute_nu".to_string()]
            } else {
                Vec::new()
            }
        } else {
            self.tools.iter().map(|(full, _, _)| full.clone()).collect()
        }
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

fn to_nucage_server(config: &McpServerConfig) -> Result<nucage::UpstreamServerConfig, String> {
    let transport = config
        .transport
        .as_deref()
        .map(|t| t.trim().to_ascii_lowercase());
    let inferred_http = transport.is_none()
        && config.command.trim().is_empty()
        && config
            .url
            .as_deref()
            .is_some_and(|u| !u.trim().is_empty());

    if inferred_http
        || matches!(
            transport.as_deref(),
            Some("http" | "streamable-http" | "streamable_http")
        )
    {
        let url = config
            .url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .ok_or_else(|| "no url configured".to_string())?
            .to_string();
        let headers: BTreeMap<String, String> = config
            .headers
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        return Ok(nucage::UpstreamServerConfig::Http { url, headers });
    }

    if let Some(kind) = &transport
        && kind != "stdio"
    {
        return Err(format!(
            "transport '{}' is not supported (stdio or http only)",
            kind
        ));
    }

    if config.command.trim().is_empty() {
        return Err("no command configured".to_string());
    }
    let mut command = Vec::with_capacity(1 + config.args.len());
    command.push(config.command.clone());
    command.extend(config.args.iter().cloned());
    let env: BTreeMap<String, String> = config
        .env
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Ok(nucage::UpstreamServerConfig::Stdio {
        command,
        env,
        cwd: None,
    })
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
