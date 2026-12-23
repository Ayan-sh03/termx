use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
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
    /// "stdio" is supported natively; "http", "openapi", and "rest" are supported in Code Mode.
    #[serde(default, rename = "type")]
    pub transport: Option<String>,
    #[serde(default)]
    pub timeout: Option<u64>,
    /// Tool names that should be auto-approved (Claude/Cursor style).
    #[serde(default, rename = "alwaysAllow")]
    pub always_allow: Vec<String>,
    /// OpenAPI 3.0/3.1 spec path or URL (`"type": "openapi"` or inferred when set).
    #[serde(default)]
    pub spec: Option<String>,
    /// Base URL override for OpenAPI or base URL for REST shorthand.
    #[serde(default, alias = "baseUrl")]
    pub base_url: Option<String>,
    /// Defaults to `true` (GET/HEAD only) for OpenAPI/REST upstreams.
    #[serde(default, alias = "readOnly")]
    pub read_only: Option<bool>,
    /// Explicit HTTP method allowlist (overrides `read_only` when non-empty).
    #[serde(default, alias = "allowMethods")]
    pub allow_methods: Vec<String>,
    /// OpenAPI tag filter (case-insensitive).
    #[serde(default, alias = "includeTags")]
    pub include_tags: Vec<String>,
    /// OpenAPI path prefix or `*` glob filter.
    #[serde(default, alias = "includePaths")]
    pub include_paths: Vec<String>,
    /// Allow private/loopback network targets for OpenAPI/REST upstreams.
    #[serde(default, alias = "allowPrivateNet")]
    pub allow_private_net: bool,
    /// Per-request HTTP timeout override in milliseconds for OpenAPI/REST upstreams.
    #[serde(default, alias = "timeoutMs")]
    pub timeout_ms: Option<u64>,
    /// Maximum concurrent in-flight HTTP requests for OpenAPI/REST upstreams.
    #[serde(default, alias = "maxConcurrency")]
    pub max_concurrency: Option<usize>,
    /// Maximum automatic retries on short rate limits for OpenAPI/REST upstreams.
    #[serde(default, alias = "maxRetries")]
    pub max_retries: Option<usize>,
    /// Optional HTTP GET response cache TTL in seconds.
    #[serde(default, alias = "cacheTtlSecs")]
    pub cache_ttl_secs: Option<u64>,
    /// Compact REST shorthand endpoint map (`"type": "rest"` or inferred when non-empty).
    #[serde(default)]
    pub endpoints: BTreeMap<String, String>,
}

#[derive(Deserialize, Default)]
struct McpFile {
    #[serde(default, rename = "mcpServers", alias = "servers")]
    servers: HashMap<String, McpServerConfig>,
    #[serde(default, rename = "allowHosts", alias = "allow_hosts")]
    allow_hosts: Vec<String>,
    #[serde(default)]
    presets: Vec<String>,
    #[serde(default, rename = "cacheTtlSecs", alias = "cache_ttl_secs")]
    cache_ttl_secs: Option<u64>,
    #[serde(default, rename = "allowPrivateNet", alias = "allow_private_net")]
    allow_private_net: bool,
}

#[derive(Clone, Debug, Default)]
struct LoadedMcpConfigs {
    servers: Vec<(String, McpServerConfig)>,
    allow_hosts: Vec<String>,
    presets: Vec<String>,
    cache_ttl_secs: Option<u64>,
    allow_private_net: bool,
}

/// Options controlling in-process `nucage` Code Mode startup.
#[derive(Clone, Debug, Default)]
pub struct CodeModeOptions {
    pub enabled: bool,
    pub allow_hosts: Vec<String>,
    pub presets: Vec<String>,
    pub http_cache_ttl_secs: Option<u64>,
    pub allow_private_net: bool,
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
    native_tools: usize,
    allowed_hosts: Vec<String>,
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
            native_tools: 0,
            allowed_hosts: Vec::new(),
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
    #[allow(dead_code)]
    pub fn start_with_options(project_root: &Path, trust_project: bool, codemode: bool) -> Self {
        Self::start_with_codemode(
            project_root,
            trust_project,
            CodeModeOptions {
                enabled: codemode,
                ..Default::default()
            },
        )
    }

    /// Start configured MCP/OpenAPI/REST servers with full Code Mode options
    /// (built-in presets, `--allow-host`, HTTP response cache TTL).
    pub fn start_with_codemode(
        project_root: &Path,
        trust_project: bool,
        options: CodeModeOptions,
    ) -> Self {
        let lsp = Arc::new(Mutex::new(crate::lsp::LspManager::new(
            project_root.to_path_buf(),
        )));
        Self::start_with_native(project_root, trust_project, options, lsp)
    }

    /// Start configured MCP/OpenAPI/REST servers and mount native in-process
    /// `nucage` tools backed by the shared `LspManager`.
    pub fn start_with_native(
        project_root: &Path,
        trust_project: bool,
        options: CodeModeOptions,
        lsp: Arc<Mutex<crate::lsp::LspManager>>,
    ) -> Self {
        let no_mcp = std::env::var("TERMX_NO_MCP").ok().as_deref() == Some("1");
        if no_mcp && !options.enabled {
            return Self::empty();
        }
        let loaded = if no_mcp {
            LoadedMcpConfigs::default()
        } else {
            load_mcp_configs(project_root, trust_project)
        };
        if options.enabled {
            return Self::start_codemode(project_root, loaded, options, lsp);
        }
        let mut manager = Self::empty();
        for (name, config) in loaded.servers {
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

    fn start_codemode(
        project_root: &Path,
        loaded: LoadedMcpConfigs,
        options: CodeModeOptions,
        lsp: Arc<Mutex<crate::lsp::LspManager>>,
    ) -> Self {
        let mut manager = Self::empty();
        manager.codemode = true;

        let native = crate::nucage_tools::build_native_tools(project_root.to_path_buf(), lsp);
        let native_count = native.len();

        let effective_cache_ttl = options.http_cache_ttl_secs.or(loaded.cache_ttl_secs);
        let allow_private_net = options.allow_private_net || loaded.allow_private_net;

        let mut allow_hosts = merge_unique_ci(&loaded.allow_hosts, &options.allow_hosts);
        allow_hosts.retain(|h| !h.is_empty());

        let mut raw_presets = loaded.presets;
        raw_presets.extend(options.presets);
        let preset_names = merge_unique_ci(&[], &nucage::parse_preset_names(&raw_presets));

        let mut upstream_config = nucage::UpstreamConfig::default();
        let mut server_always_allow: HashMap<String, Vec<String>> = HashMap::new();

        for (name, config) in loaded.servers {
            if config.disabled {
                continue;
            }
            match to_nucage_server(&config, effective_cache_ttl) {
                Ok(server) => {
                    server_always_allow.insert(name.clone(), config.always_allow);
                    upstream_config.servers.insert(name, server);
                }
                Err(err) => {
                    manager.errors.push(format!("{}: {}", name, err));
                }
            }
        }

        for preset in preset_names {
            match nucage::build_preset(&preset, effective_cache_ttl) {
                Ok((name, rest_cfg)) => {
                    upstream_config
                        .servers
                        .entry(name)
                        .or_insert(nucage::UpstreamServerConfig::Rest(rest_cfg));
                }
                Err(err) => {
                    manager.errors.push(format!("preset '{}': {err:#}", preset));
                }
            }
        }

        let (connected_names, registry, mut catalog) = if !upstream_config.servers.is_empty() {
            // `Upstreams::connect_config_resilient` creates its own Tokio runtime and
            // calls `block_on`, so run it off any caller Tokio worker thread.
            let connect_result = std::thread::spawn(move || {
                nucage::Upstreams::connect_config_resilient(upstream_config)
            })
            .join();

            match connect_result {
                Ok(Ok((upstreams, errs))) => {
                    manager.errors.extend(errs);
                    let connected_names = upstreams.server_names();
                    manager.codemode_servers = upstreams.server_count();
                    let (registry, catalog) = nucage::ToolRegistry::from_upstreams(upstreams);
                    (connected_names, registry, catalog)
                }
                Ok(Err(err)) => {
                    manager.errors.push(format!("codemode: {err:#}"));
                    (
                        Vec::new(),
                        nucage::ToolRegistry::empty(),
                        nucage::Catalog::empty(),
                    )
                }
                Err(_) => {
                    manager
                        .errors
                        .push("codemode: upstream connection thread panicked".to_string());
                    (
                        Vec::new(),
                        nucage::ToolRegistry::empty(),
                        nucage::Catalog::empty(),
                    )
                }
            }
        } else {
            (
                Vec::new(),
                nucage::ToolRegistry::empty(),
                nucage::Catalog::empty(),
            )
        };

        let registry = registry.with_native_tools(&mut catalog, native);
        manager.native_tools = native_count;
        manager.upstream_tools = catalog.tools.len();

        let timeout = nucage::Sandbox::default_timeout();
        let http_client = if allow_hosts.is_empty() {
            None
        } else {
            match nucage::HostHttpClient::new(
                allow_hosts.clone(),
                allow_private_net,
                timeout,
                nucage::MAX_UPSTREAM_BYTES,
                8,
            ) {
                Ok(client) => {
                    let client =
                        client.with_cache_ttl(effective_cache_ttl.map(Duration::from_secs));
                    Some(Arc::new(client))
                }
                Err(err) => {
                    manager.errors.push(format!(
                        "codemode: failed to build host HTTP client: {err:#}"
                    ));
                    None
                }
            }
        };

        if manager.upstream_tools > 0 || http_client.is_some() {
            let has_http = http_client.is_some();
            match nucage::Sandbox::with_host_http(Arc::new(registry), catalog, http_client, timeout)
            {
                Ok(sandbox) => {
                    if has_http {
                        manager.allowed_hosts = allow_hosts;
                    }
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
        self.upstream_tools.saturating_sub(self.native_tools)
    }

    pub fn native_tool_count(&self) -> usize {
        self.native_tools
    }

    pub fn save_session_cache(&self, path: &Path) {
        if let Some(sandbox) = &self.sandbox
            && !sandbox.session_keys().is_empty()
        {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let _ = sandbox.save_session(path);
        }
    }

    pub fn load_session_cache(&self, path: &Path) -> usize {
        if let Some(sandbox) = &self.sandbox
            && path.is_file()
        {
            return sandbox.load_session(path).unwrap_or(0);
        }
        0
    }

    pub fn allowed_hosts(&self) -> &[String] {
        &self.allowed_hosts
    }

    pub fn session_keys(&self) -> Vec<String> {
        self.sandbox
            .as_ref()
            .map(|sandbox| sandbox.session_keys())
            .unwrap_or_default()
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
            let mut execute_desc = nucage::execute_nu_description(sandbox.catalog());
            if !self.allowed_hosts.is_empty() {
                execute_desc.push_str(&format!(
                    "\nAllowed HTTP hosts via `http get <url>`: {}.",
                    self.allowed_hosts.join(", ")
                ));
            }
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
                        "description": execute_desc,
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

/// Format a compact, human-readable compression/cache telemetry line for `execute_nu`.
/// Returns `None` when no upstream calls, cache hits, upstream bytes, or session keys occurred.
pub fn format_exec_audit(audit: &nucage::ExecAudit) -> Option<String> {
    if audit.upstream_calls == 0
        && audit.cache_hits == 0
        && audit.response_bytes == 0
        && audit.session_keys == 0
    {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    if audit.upstream_calls > 0 || audit.cache_hits == 0 {
        let label = if audit.upstream_calls == 1 {
            "call"
        } else {
            "calls"
        };
        parts.push(format!("{} {}", audit.upstream_calls, label));
    }
    if audit.response_bytes > 0 {
        let raw = format_bytes(audit.response_bytes);
        let out = format_bytes(audit.output_bytes);
        if audit.response_bytes > audit.output_bytes {
            let saved_pct =
                (1.0 - (audit.output_bytes as f64 / audit.response_bytes as f64)) * 100.0;
            parts.push(format!("{raw} → {out} ({saved_pct:.1}% saved)"));
        } else {
            parts.push(format!("{raw} → {out}"));
        }
    }
    parts.push(format!("{}ms", audit.elapsed_ms));
    if audit.cache_hits > 0 {
        parts.push(format!("{} cached", audit.cache_hits));
    }
    if audit.session_keys > 0 {
        let key_label = if audit.session_keys == 1 {
            "cached key"
        } else {
            "cached keys"
        };
        parts.push(format!("{} {}", audit.session_keys, key_label));
    }
    Some(format!("nucage: {}", parts.join(" · ")))
}

fn format_bytes(bytes: usize) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= MB {
        format!("{:.1} MB", bytes as f64 / MB)
    } else if bytes as f64 >= KB {
        format!("{:.1} KB", bytes as f64 / KB)
    } else {
        format!("{} B", bytes)
    }
}

fn merge_unique_ci(first: &[String], second: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for raw in first.iter().chain(second.iter()) {
        for item in raw.split(',') {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !out
                .iter()
                .any(|existing: &String| existing.eq_ignore_ascii_case(trimmed))
            {
                out.push(trimmed.to_string());
            }
        }
    }
    out
}

fn to_nucage_server(
    config: &McpServerConfig,
    default_cache_ttl_secs: Option<u64>,
) -> Result<nucage::UpstreamServerConfig, String> {
    let transport = config
        .transport
        .as_deref()
        .map(|t| t.trim().to_ascii_lowercase());
    let has_spec = config.spec.as_deref().is_some_and(|s| !s.trim().is_empty());
    let inferred_openapi = transport.is_none() && has_spec;
    let inferred_rest = transport.is_none() && !has_spec && !config.endpoints.is_empty();
    let inferred_http = transport.is_none()
        && !has_spec
        && config.endpoints.is_empty()
        && config.command.trim().is_empty()
        && config.url.as_deref().is_some_and(|u| !u.trim().is_empty());

    if inferred_openapi || transport.as_deref() == Some("openapi") {
        let spec = config
            .spec
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "no spec configured".to_string())?
            .to_string();
        let base_url = config
            .base_url
            .as_deref()
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .map(str::to_string);
        let headers: BTreeMap<String, String> = config
            .headers
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let timeout_ms = config
            .timeout_ms
            .or_else(|| config.timeout.map(|secs| secs.saturating_mul(1000)));
        return Ok(nucage::UpstreamServerConfig::OpenApi(
            nucage::OpenApiConfig {
                spec,
                base_url,
                headers,
                read_only: config.read_only.unwrap_or(true),
                allow_methods: config.allow_methods.clone(),
                include_tags: config.include_tags.clone(),
                include_paths: config.include_paths.clone(),
                allow_private_net: config.allow_private_net,
                timeout_ms,
                max_concurrency: config.max_concurrency,
                max_retries: config.max_retries,
                cache_ttl_secs: config.cache_ttl_secs.or(default_cache_ttl_secs),
            },
        ));
    }

    if inferred_rest || transport.as_deref() == Some("rest") {
        let base_url = config
            .base_url
            .as_deref()
            .or(config.url.as_deref())
            .map(str::trim)
            .filter(|u| !u.is_empty())
            .ok_or_else(|| "no base_url configured".to_string())?
            .to_string();
        if config.endpoints.is_empty() {
            return Err("no endpoints configured".to_string());
        }
        let headers: BTreeMap<String, String> = config
            .headers
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let timeout_ms = config
            .timeout_ms
            .or_else(|| config.timeout.map(|secs| secs.saturating_mul(1000)));
        return Ok(nucage::UpstreamServerConfig::Rest(nucage::RestConfig {
            base_url,
            headers,
            read_only: config.read_only.unwrap_or(true),
            allow_methods: config.allow_methods.clone(),
            allow_private_net: config.allow_private_net,
            timeout_ms,
            max_concurrency: config.max_concurrency,
            max_retries: config.max_retries,
            cache_ttl_secs: config.cache_ttl_secs.or(default_cache_ttl_secs),
            endpoints: config.endpoints.clone(),
        }));
    }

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
            "transport '{}' is not supported (stdio, http, openapi, or rest)",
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

fn load_mcp_configs(project_root: &Path, trust_project: bool) -> LoadedMcpConfigs {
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

    let mut merged_servers: HashMap<String, McpServerConfig> = HashMap::new();
    let mut allow_hosts: Vec<String> = Vec::new();
    let mut presets: Vec<String> = Vec::new();
    let mut cache_ttl_secs: Option<u64> = None;
    let mut allow_private_net = false;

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
            merged_servers.insert(name, config);
        }
        allow_hosts = merge_unique_ci(&allow_hosts, &file.allow_hosts);
        presets = merge_unique_ci(&presets, &file.presets);
        if file.cache_ttl_secs.is_some() {
            cache_ttl_secs = file.cache_ttl_secs;
        }
        allow_private_net |= file.allow_private_net;
    }
    let mut servers: Vec<(String, McpServerConfig)> = merged_servers.into_iter().collect();
    servers.sort_by(|a, b| a.0.cmp(&b.0));
    LoadedMcpConfigs {
        servers,
        allow_hosts,
        presets,
        cache_ttl_secs,
        allow_private_net,
    }
}

#[cfg(test)]
fn load_configs(project_root: &Path, trust_project: bool) -> Vec<(String, McpServerConfig)> {
    load_mcp_configs(project_root, trust_project).servers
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

    #[test]
    fn parses_openapi_rest_and_top_level_options() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join(".mcp.json"),
            r#"{
                "allowHosts": ["api.openalex.org", "api.github.com"],
                "presets": ["hn", "crates"],
                "cacheTtlSecs": 120,
                "mcpServers": {
                    "pet": {
                        "type": "openapi",
                        "spec": "petstore.yaml",
                        "baseUrl": "https://pet.example/v1",
                        "readOnly": false,
                        "allowMethods": ["GET", "POST"],
                        "includeTags": ["pets"],
                        "includePaths": ["/pets/*"],
                        "allowPrivateNet": true,
                        "timeoutMs": 5000,
                        "maxConcurrency": 4,
                        "maxRetries": 2,
                        "cacheTtlSecs": 60
                    },
                    "inferred_oa": {
                        "spec": "spec.json"
                    },
                    "hn_rest": {
                        "type": "rest",
                        "baseUrl": "https://hn.algolia.com/api/v1",
                        "endpoints": {
                            "search": "GET /search?query&hitsPerPage:int"
                        }
                    },
                    "inferred_rest": {
                        "base_url": "https://api.example.com",
                        "endpoints": {
                            "items": "GET /items"
                        }
                    }
                }
            }"#,
        )
        .unwrap();

        let loaded = load_mcp_configs(dir.path(), true);
        assert_eq!(
            loaded.allow_hosts,
            vec!["api.openalex.org", "api.github.com"]
        );
        assert_eq!(loaded.presets, vec!["hn", "crates"]);
        assert_eq!(loaded.cache_ttl_secs, Some(120));

        let by_name: HashMap<String, McpServerConfig> = loaded.servers.into_iter().collect();

        match to_nucage_server(&by_name["pet"], loaded.cache_ttl_secs).unwrap() {
            nucage::UpstreamServerConfig::OpenApi(cfg) => {
                assert_eq!(cfg.spec, "petstore.yaml");
                assert_eq!(cfg.base_url.as_deref(), Some("https://pet.example/v1"));
                assert!(!cfg.read_only);
                assert_eq!(cfg.allow_methods, vec!["GET", "POST"]);
                assert_eq!(cfg.include_tags, vec!["pets"]);
                assert_eq!(cfg.include_paths, vec!["/pets/*"]);
                assert!(cfg.allow_private_net);
                assert_eq!(cfg.timeout_ms, Some(5000));
                assert_eq!(cfg.max_concurrency, Some(4));
                assert_eq!(cfg.max_retries, Some(2));
                assert_eq!(cfg.cache_ttl_secs, Some(60));
            }
            other => panic!("expected OpenApi, got {:?}", other),
        }

        match to_nucage_server(&by_name["inferred_oa"], loaded.cache_ttl_secs).unwrap() {
            nucage::UpstreamServerConfig::OpenApi(cfg) => {
                assert_eq!(cfg.spec, "spec.json");
                assert!(cfg.read_only);
                assert_eq!(cfg.cache_ttl_secs, Some(120));
            }
            other => panic!("expected inferred OpenApi, got {:?}", other),
        }

        match to_nucage_server(&by_name["hn_rest"], loaded.cache_ttl_secs).unwrap() {
            nucage::UpstreamServerConfig::Rest(cfg) => {
                assert_eq!(cfg.base_url, "https://hn.algolia.com/api/v1");
                assert!(cfg.read_only);
                assert_eq!(
                    cfg.endpoints.get("search").map(String::as_str),
                    Some("GET /search?query&hitsPerPage:int")
                );
                assert_eq!(cfg.cache_ttl_secs, Some(120));
            }
            other => panic!("expected Rest, got {:?}", other),
        }

        match to_nucage_server(&by_name["inferred_rest"], None).unwrap() {
            nucage::UpstreamServerConfig::Rest(cfg) => {
                assert_eq!(cfg.base_url, "https://api.example.com");
                assert_eq!(cfg.endpoints.len(), 1);
                assert_eq!(cfg.cache_ttl_secs, None);
            }
            other => panic!("expected inferred Rest, got {:?}", other),
        }
    }

    #[test]
    fn formats_exec_audit_telemetry() {
        let empty = nucage::ExecAudit::default();
        assert_eq!(format_exec_audit(&empty), None);

        let big = nucage::ExecAudit {
            upstream_calls: 14,
            hosts: vec!["api.openalex.org".into()],
            response_bytes: 5_033_165, // ~4.8 MB
            output_bytes: 5_120,       // 5.0 KB
            elapsed_ms: 3752,
            truncated: false,
            cache_hits: 0,
            cpu_time_us: 0,
            session_keys: 0,
            os_sandbox: None,
        };
        assert_eq!(
            format_exec_audit(&big).as_deref(),
            Some("nucage: 14 calls · 4.8 MB → 5.0 KB (99.9% saved) · 3752ms")
        );

        let cached = nucage::ExecAudit {
            upstream_calls: 1,
            hosts: vec!["api.github.com".into()],
            response_bytes: 2048,
            output_bytes: 256,
            elapsed_ms: 12,
            truncated: false,
            cache_hits: 3,
            cpu_time_us: 0,
            session_keys: 2,
            os_sandbox: None,
        };
        assert_eq!(
            format_exec_audit(&cached).as_deref(),
            Some("nucage: 1 call · 2.0 KB → 256 B (87.5% saved) · 12ms · 3 cached · 2 cached keys")
        );

        let session_only = nucage::ExecAudit {
            upstream_calls: 0,
            hosts: vec![],
            response_bytes: 0,
            output_bytes: 128,
            elapsed_ms: 2,
            truncated: false,
            cache_hits: 0,
            cpu_time_us: 0,
            session_keys: 1,
            os_sandbox: None,
        };
        assert_eq!(
            format_exec_audit(&session_only).as_deref(),
            Some("nucage: 0 calls · 2ms · 1 cached key")
        );
    }
}
