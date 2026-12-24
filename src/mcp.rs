use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nucage::{
    Catalog, HostHttpClient, OpenApiConfig, RestConfig, Sandbox, ToolRegistry, UpstreamConfig,
    UpstreamServerConfig as Us, Upstreams,
};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Clone, Debug, Deserialize, Default)]
#[serde(default)]
pub struct McpServerConfig {
    pub command: String,
    pub args: Vec<String>,
    pub env: HashMap<String, String>,
    pub url: Option<String>,
    pub headers: HashMap<String, String>,
    pub disabled: bool,
    /// "stdio" is native; "http", "openapi", and "rest" are supported in Code Mode.
    #[serde(rename = "type")]
    pub transport: Option<String>,
    pub timeout: Option<u64>,
    #[serde(rename = "alwaysAllow")]
    pub always_allow: Vec<String>,
    pub spec: Option<String>,
    #[serde(alias = "baseUrl")]
    pub base_url: Option<String>,
    #[serde(alias = "readOnly")]
    pub read_only: Option<bool>,
    #[serde(alias = "allowMethods")]
    pub allow_methods: Vec<String>,
    #[serde(alias = "includeTags")]
    pub include_tags: Vec<String>,
    #[serde(alias = "includePaths")]
    pub include_paths: Vec<String>,
    #[serde(alias = "allowPrivateNet")]
    pub allow_private_net: bool,
    #[serde(alias = "timeoutMs")]
    pub timeout_ms: Option<u64>,
    #[serde(alias = "maxConcurrency")]
    pub max_concurrency: Option<usize>,
    #[serde(alias = "maxRetries")]
    pub max_retries: Option<usize>,
    #[serde(alias = "cacheTtlSecs")]
    pub cache_ttl_secs: Option<u64>,
    pub endpoints: BTreeMap<String, String>,
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct McpFile {
    #[serde(rename = "mcpServers", alias = "servers")]
    servers: BTreeMap<String, McpServerConfig>,
    #[serde(rename = "allowHosts", alias = "allow_hosts")]
    allow_hosts: Vec<String>,
    presets: Vec<String>,
    #[serde(rename = "cacheTtlSecs", alias = "cache_ttl_secs")]
    cache_ttl_secs: Option<u64>,
    #[serde(rename = "allowPrivateNet", alias = "allow_private_net")]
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
    fn start(server: &str, cfg: &McpServerConfig) -> Result<Self, String> {
        if let Some(k) = &cfg.transport
            && !k.eq_ignore_ascii_case("stdio")
        {
            return Err(format!("transport '{k}' is not supported (stdio only)"));
        }
        if cfg.command.trim().is_empty() {
            return Err("no command configured".into());
        }
        let mut cmd = Command::new(&cfg.command);
        cmd.args(&cfg.args).envs(&cfg.env);
        cmd.stdin(Stdio::piped()).stdout(Stdio::piped());
        cmd.stderr(Stdio::null());
        let err = |e| format!("failed to start '{}': {e}", cfg.command);
        let mut child = cmd.spawn().map_err(err)?;
        let stdin = child.stdin.take().ok_or("server has no stdin")?;
        let stdout = child.stdout.take().ok_or("server has no stdout")?;
        let (tx, lines) = mpsc::channel();
        std::thread::spawn(move || {
            let mut it = BufReader::new(stdout).lines().map_while(Result::ok);
            let _ = it.try_for_each(|l| tx.send(l));
        });
        let timeout = Duration::from_secs(cfg.timeout.unwrap_or(120).clamp(1, 600));
        let mut c = Self {
            server: server.into(),
            child,
            stdin,
            lines,
            next_id: 1,
            timeout,
            tools: Vec::new(),
        };
        let (to, ver) = (Duration::from_secs(15), env!("CARGO_PKG_VERSION"));
        let info = json!({"name": "termx", "version": ver});
        let pv = "2024-11-05";
        let init = json!({"protocolVersion": pv, "capabilities": {}, "clientInfo": info});
        c.req("initialize", init, to)?;
        let note = json!({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}});
        c.write(&note)?;
        let res = c.req("tools/list", json!({}), to)?;
        let empty = || json!({"type": "object", "properties": {}});
        for it in res["tools"].as_array().into_iter().flatten() {
            if let Some(name) = it["name"].as_str() {
                c.tools.push(McpTool {
                    full_name: tool_name(&c.server, name),
                    tool: name.into(),
                    description: it["description"].as_str().unwrap_or("").into(),
                    schema: it.get("inputSchema").cloned().unwrap_or_else(empty),
                });
            }
        }
        Ok(c)
    }
    fn req(&mut self, method: &str, params: Value, to: Duration) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        self.write(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        let (deadline, s) = (Instant::now() + to, self.server.clone());
        loop {
            let rem = deadline.saturating_duration_since(Instant::now());
            let line = self.lines.recv_timeout(rem).map_err(|e| match e {
                RecvTimeoutError::Timeout => format!("MCP server '{s}' timed out on {method}"),
                RecvTimeoutError::Disconnected => {
                    format!("MCP server '{s}' closed its stdout")
                }
            })?;
            if let Ok(v) = serde_json::from_str::<Value>(&line)
                && v["id"].as_u64() == Some(id)
            {
                if let Some(e) = v.get("error") {
                    let msg = crate::ui::truncate(&e.to_string(), 500);
                    return Err(format!("MCP server '{s}' error: {msg}"));
                }
                return Ok(v.get("result").cloned().unwrap_or(Value::Null));
            }
        }
    }
    fn write(&mut self, value: &Value) -> Result<(), String> {
        let mut buf = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        buf.push(b'\n');
        let r = self.stdin.write_all(&buf).and_then(|_| self.stdin.flush());
        r.map_err(|e| format!("failed to write to MCP server '{}': {e}", self.server))
    }
    fn call(&mut self, tool: &str, args: &Value) -> Result<String, String> {
        let p = json!({"name": tool, "arguments": args});
        let res = self.req("tools/call", p, self.timeout)?;
        let items = res["content"].as_array().into_iter().flatten();
        let mut parts = Vec::new();
        for i in items {
            if i["type"] == "text"
                && let Some(t) = i["text"].as_str()
            {
                parts.push(t);
            }
        }
        let txt = parts.join("\n");
        match (res["isError"].as_bool().unwrap_or(false), txt.is_empty()) {
            (true, true) => Err("MCP tool returned an error".into()),
            (true, false) => Err(txt),
            (false, true) => Ok(res.to_string()),
            (false, false) => Ok(txt),
        }
    }
}

impl Drop for McpClient {
    fn drop(&mut self) {
        let _ = (self.child.kill(), self.child.wait());
    }
}

/// Running MCP servers and tools (direct stdio clients or in-process `nucage::Sandbox`).
#[derive(Default)]
pub struct McpManager {
    clients: Vec<McpClient>,
    tools: Vec<(String, usize, String)>,
    pub errors: Vec<String>,
    allowed: Vec<String>,
    codemode: bool,
    codemode_servers: usize,
    upstream_tools: usize,
    native_tools: usize,
    allowed_hosts: Vec<String>,
    sandbox: Option<Arc<Sandbox>>,
}

macro_rules! mcp_getters {
    ($($fn:ident(&$s:ident $(, $a:ident: $at:ty)*) -> $ret:ty { $($body:tt)* }),* $(,)?) => {
        $(pub fn $fn(&$s $(, $a: $at)*) -> $ret { $($body)* })*
    };
}

impl McpManager {
    pub fn empty() -> Self {
        Self::default()
    }
    #[allow(dead_code)]
    pub fn start(root: &Path, trust: bool) -> Self {
        Self::start_with_options(root, trust, false)
    }
    #[allow(dead_code)]
    pub fn start_with_options(root: &Path, trust: bool, enabled: bool) -> Self {
        let opts = CodeModeOptions {
            enabled,
            ..Default::default()
        };
        Self::start_with_codemode(root, trust, opts)
    }
    pub fn start_with_codemode(root: &Path, trust: bool, opts: CodeModeOptions) -> Self {
        let lsp = Arc::new(Mutex::new(crate::lsp::LspManager::new(root.to_path_buf())));
        Self::start_with_native(root, trust, opts, lsp)
    }
    pub fn start_with_native(
        root: &Path,
        trust: bool,
        opts: CodeModeOptions,
        lsp: Arc<Mutex<crate::lsp::LspManager>>,
    ) -> Self {
        let no_mcp = std::env::var("TERMX_NO_MCP").ok().as_deref() == Some("1");
        if no_mcp && !opts.enabled {
            return Self::empty();
        }
        let loaded = if no_mcp {
            McpFile::default()
        } else {
            load_mcp_configs(root, trust)
        };
        if opts.enabled {
            return Self::start_codemode(root, loaded, opts, lsp);
        }
        let mut mgr = Self::empty();
        for (name, cfg) in loaded.servers.into_iter().filter(|(_, c)| !c.disabled) {
            match McpClient::start(&name, &cfg) {
                Ok(client) => {
                    let idx = mgr.clients.len();
                    for t in &client.tools {
                        if mgr.tools.iter().any(|(f, _, _)| f == &t.full_name) {
                            continue;
                        }
                        mgr.tools.push((t.full_name.clone(), idx, t.tool.clone()));
                        if cfg.always_allow.iter().any(|r| r == "*" || r == &t.tool) {
                            mgr.allowed.push(t.full_name.clone());
                        }
                    }
                    mgr.clients.push(client);
                }
                Err(e) => mgr.errors.push(format!("{name}: {e}")),
            }
        }
        mgr
    }
    fn start_codemode(
        root: &Path,
        mut loaded: McpFile,
        opts: CodeModeOptions,
        lsp: Arc<Mutex<crate::lsp::LspManager>>,
    ) -> Self {
        let mut mgr = Self {
            codemode: true,
            ..Self::empty()
        };
        let native = crate::nucage_tools::build_native_tools(root.to_path_buf(), lsp);
        let ttl = opts.http_cache_ttl_secs.or(loaded.cache_ttl_secs);
        let priv_net = opts.allow_private_net || loaded.allow_private_net;
        let hosts = merge_unique_ci(&loaded.allow_hosts, &opts.allow_hosts);
        loaded.presets.extend(opts.presets);
        let (mut up_cfg, mut always) = (UpstreamConfig::default(), HashMap::new());
        for (n, cfg) in loaded.servers.into_iter().filter(|(_, c)| !c.disabled) {
            match to_nucage_server(&cfg, ttl) {
                Ok(s) => {
                    always.insert(n.clone(), cfg.always_allow);
                    up_cfg.servers.insert(n, s);
                }
                Err(e) => mgr.errors.push(format!("{n}: {e}")),
            }
        }
        for p in merge_unique_ci(&[], &nucage::parse_preset_names(&loaded.presets)) {
            match nucage::build_preset(&p, ttl) {
                Ok((n, cfg)) => {
                    up_cfg.servers.entry(n).or_insert(Us::Rest(cfg));
                }
                Err(e) => mgr.errors.push(format!("preset '{p}': {e:#}")),
            }
        }
        let (mut conn, mut reg) = (Vec::new(), ToolRegistry::empty());
        let mut cat = Catalog::empty();
        if !up_cfg.servers.is_empty() {
            // `connect_config_resilient` owns a Tokio runtime, so run it off caller workers.
            let h = std::thread::spawn(move || Upstreams::connect_config_resilient(up_cfg));
            match h.join() {
                Ok(Ok((up, errs))) => {
                    mgr.errors.extend(errs);
                    (conn, mgr.codemode_servers) = (up.server_names(), up.server_count());
                    (reg, cat) = ToolRegistry::from_upstreams(up);
                }
                Ok(Err(e)) => mgr.errors.push(format!("codemode: {e:#}")),
                Err(_) => mgr
                    .errors
                    .push("codemode: upstream connection thread panicked".into()),
            }
        }
        mgr.native_tools = native.len();
        let reg = reg.with_native_tools(&mut cat, native);
        mgr.upstream_tools = cat.tools.len();
        let (to, mut http) = (Sandbox::default_timeout(), None);
        if !hosts.is_empty() {
            let max = nucage::MAX_UPSTREAM_BYTES;
            match HostHttpClient::new(hosts.clone(), priv_net, to, max, 8) {
                Ok(c) => http = Some(Arc::new(c.with_cache_ttl(ttl.map(Duration::from_secs)))),
                Err(e) => mgr
                    .errors
                    .push(format!("codemode: failed to build host HTTP client: {e:#}")),
            }
        }
        if mgr.upstream_tools > 0 || http.is_some() {
            let has_http = http.is_some();
            match Sandbox::with_host_http(Arc::new(reg), cat, http, to) {
                Ok(sb) => {
                    if has_http {
                        mgr.allowed_hosts = hosts;
                    }
                    mgr.sandbox = Some(Arc::new(sb));
                    mgr.allowed.push("search_tools".into());
                    let has_ex = |r: &Vec<String>| r.iter().any(|x| x == "*" || x == "execute_nu");
                    if !conn.is_empty() && conn.iter().all(|n| always.get(n).is_some_and(has_ex)) {
                        mgr.allowed.push("execute_nu".into());
                    }
                }
                Err(e) => mgr
                    .errors
                    .push(format!("codemode: failed to build sandbox: {e:#}")),
            }
        }
        mgr
    }
    mcp_getters!(
        is_codemode(&self) -> bool { self.codemode },
        sandbox(&self) -> Option<Arc<Sandbox>> { self.sandbox.clone() },
        upstream_tool_count(&self) -> usize {
            self.upstream_tools.saturating_sub(self.native_tools)
        },
        native_tool_count(&self) -> usize { self.native_tools },
        allowed_hosts(&self) -> &[String] { &self.allowed_hosts },
        allowed_tools(&self) -> Vec<String> { self.allowed.clone() },
        sandbox_stats(&self) -> Option<nucage::SandboxStats> {
            self.sandbox.as_ref().map(|s| s.stats())
        },
        session_keys(&self) -> Vec<String> {
            self.sandbox.as_ref().map(|s| s.session_keys()).unwrap_or_default()
        },
        server_count(&self) -> usize {
            if self.codemode { self.codemode_servers } else { self.clients.len() }
        },
        tool_count(&self) -> usize {
            let n = usize::from(self.sandbox.is_some()) * 2;
            if self.codemode { n } else { self.tools.len() }
        },
        load_session_cache(&self, path: &Path) -> usize {
            self.sandbox.as_ref().filter(|_| path.is_file())
                .and_then(|sb| sb.load_session(path).ok()).unwrap_or(0)
        },
        descriptions(&self) -> Vec<String> {
            if self.codemode {
                self.sandbox.as_ref().map(|_| vec!["search_tools".into(), "execute_nu".into()])
                    .unwrap_or_default()
            } else {
                self.tools.iter().map(|(f, _, _)| f.clone()).collect()
            }
        },
    );
    pub fn save_session_cache(&self, path: &Path) {
        if let Some(sb) = &self.sandbox
            && !sb.session_keys().is_empty()
        {
            if let Some(p) = path.parent() {
                let _ = std::fs::create_dir_all(p);
            }
            let _ = sb.save_session(path);
        }
    }
    /// OpenAI tool schemas for exposed MCP tools (or the 2 `nucage` meta-tools in Code Mode).
    pub fn schemas(&self) -> Vec<Value> {
        if self.codemode {
            let Some(sb) = &self.sandbox else {
                return Vec::new();
            };
            let mut desc = nucage::execute_nu_description(sb.catalog());
            if !self.allowed_hosts.is_empty() {
                let hs = self.allowed_hosts.join(", ");
                desc.push_str(&format!("\nAllowed HTTP hosts via `http get <url>`: {hs}."));
            }
            let qd = "Keyword or namespace to search for";
            let dd = "Return full JSON schemas for top 3 matches";
            let cd = "Nushell pipeline calling upstream tools";
            let sp = json!({"type":"object","required":["query"],"properties":{
                "query":{"type":"string","description":qd},
                "detail":{"type":"boolean","description":dd}
            }});
            let ep = json!({"type":"object","required":["code"],"properties":{
                "code":{"type":"string","description":cd}
            }});
            return vec![
                fn_schema("search_tools", nucage::SEARCH_TOOLS_DESCRIPTION, sp),
                fn_schema("execute_nu", &desc, ep),
            ];
        }
        let mut out = Vec::new();
        for c in &self.clients {
            for t in &c.tools {
                let d = format!("[MCP:{}] {}", c.server, t.description);
                out.push(fn_schema(&t.full_name, &d, t.schema.clone()));
            }
        }
        out
    }
    pub fn call(&mut self, full_name: &str, args: &Value) -> Result<String, String> {
        let hit = self.tools.iter().find(|(f, _, _)| f == full_name);
        let (_, idx, tool) = hit.ok_or_else(|| format!("unknown MCP tool '{full_name}'"))?;
        let cli = self.clients.get_mut(*idx).ok_or("MCP client disappeared")?;
        cli.call(tool, args)
    }
}

fn fn_schema(name: &str, desc: &str, params: Value) -> Value {
    json!({"type":"function","function":{"name":name,"description":desc,"parameters":params}})
}

/// Format a compact compression/cache telemetry line for `execute_nu`.
pub fn format_exec_audit(a: &nucage::ExecAudit) -> Option<String> {
    let empty = a.upstream_calls == 0 && a.cache_hits == 0;
    if empty && a.response_bytes == 0 && a.session_keys == 0 {
        return None;
    }
    let pl = |n| if n == 1 { "" } else { "s" };
    let mut p = Vec::new();
    if a.upstream_calls > 0 || a.cache_hits == 0 {
        p.push(format!("{} call{}", a.upstream_calls, pl(a.upstream_calls)));
    }
    if a.response_bytes > 0 {
        let (raw, out) = (fmt_bytes(a.response_bytes), fmt_bytes(a.output_bytes));
        let saved = if a.response_bytes > a.output_bytes {
            let pct = (1.0 - a.output_bytes as f64 / a.response_bytes as f64) * 100.0;
            format!(" ({pct:.1}% saved)")
        } else {
            String::new()
        };
        p.push(format!("{raw} → {out}{saved}"));
    }
    p.push(format!("{}ms", a.elapsed_ms));
    if a.cache_hits > 0 {
        p.push(format!("{} cached", a.cache_hits));
    }
    if a.session_keys > 0 {
        let k = a.session_keys;
        p.push(format!("{k} cached key{}", pl(k)));
    }
    Some(format!("nucage: {}", p.join(" · ")))
}

fn fmt_bytes(bytes: usize) -> String {
    match bytes as f64 {
        b if b >= 1_048_576.0 => format!("{:.1} MB", b / 1_048_576.0),
        b if b >= 1024.0 => format!("{:.1} KB", b / 1024.0),
        _ => format!("{bytes} B"),
    }
}

fn merge_unique_ci(first: &[String], second: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let it = first.iter().chain(second).flat_map(|s| s.split(','));
    for s in it.map(str::trim) {
        if !s.is_empty() && !out.iter().any(|e| e.eq_ignore_ascii_case(s)) {
            out.push(s.into());
        }
    }
    out
}

fn trim_opt(v: &Option<String>) -> Option<String> {
    let s = v.as_deref()?.trim();
    (!s.is_empty()).then(|| s.to_string())
}

fn to_btree(m: &HashMap<String, String>) -> BTreeMap<String, String> {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

fn to_nucage_server(cfg: &McpServerConfig, def_ttl: Option<u64>) -> Result<Us, String> {
    let tr = cfg
        .transport
        .as_deref()
        .map(|t| t.trim().to_ascii_lowercase());
    let (spec, url, t) = (trim_opt(&cfg.spec), trim_opt(&cfg.url), tr.as_deref());
    let to_ms = cfg.timeout.map(|s| s.saturating_mul(1000));
    let timeout_ms = cfg.timeout_ms.or(to_ms);
    let cache_ttl_secs = cfg.cache_ttl_secs.or(def_ttl);
    let read_only = cfg.read_only.unwrap_or(true);
    let headers = to_btree(&cfg.headers);

    if t == Some("openapi") || (t.is_none() && spec.is_some()) {
        return Ok(Us::OpenApi(OpenApiConfig {
            spec: spec.ok_or("no spec configured")?,
            base_url: trim_opt(&cfg.base_url),
            headers,
            read_only,
            allow_methods: cfg.allow_methods.clone(),
            include_tags: cfg.include_tags.clone(),
            include_paths: cfg.include_paths.clone(),
            allow_private_net: cfg.allow_private_net,
            timeout_ms,
            max_concurrency: cfg.max_concurrency,
            max_retries: cfg.max_retries,
            cache_ttl_secs,
        }));
    }
    if t == Some("rest") || (t.is_none() && spec.is_none() && !cfg.endpoints.is_empty()) {
        if cfg.endpoints.is_empty() {
            return Err("no endpoints configured".into());
        }
        let base = trim_opt(&cfg.base_url).or(url);
        let base_url = base.ok_or("no base_url configured")?;
        return Ok(Us::Rest(RestConfig {
            base_url,
            headers,
            read_only,
            allow_methods: cfg.allow_methods.clone(),
            allow_private_net: cfg.allow_private_net,
            timeout_ms,
            max_concurrency: cfg.max_concurrency,
            max_retries: cfg.max_retries,
            cache_ttl_secs,
            endpoints: cfg.endpoints.clone(),
        }));
    }
    let http = matches!(t, Some("http" | "streamable-http" | "streamable_http"));
    let empty_cmd = cfg.endpoints.is_empty() && cfg.command.trim().is_empty();
    let inf = t.is_none() && spec.is_none() && empty_cmd;
    if http || (inf && url.is_some()) {
        let url = url.ok_or("no url configured")?;
        return Ok(Us::Http { url, headers });
    }
    if let Some(k) = t
        && k != "stdio"
    {
        return Err(format!(
            "transport '{k}' is not supported (stdio, http, openapi, or rest)"
        ));
    }
    if cfg.command.trim().is_empty() {
        return Err("no command configured".into());
    }
    let mut command = vec![cfg.command.clone()];
    command.extend(cfg.args.iter().cloned());
    let env = to_btree(&cfg.env);
    Ok(Us::Stdio {
        command,
        env,
        cwd: None,
    })
}

fn load_mcp_configs(root: &Path, trust: bool) -> McpFile {
    let mut files = Vec::new();
    if let Some(h) = std::env::var_os("HOME") {
        files.push(PathBuf::from(h).join(".config/termx/mcp.json"));
    }
    if trust {
        files.extend([root.join(".mcp.json"), root.join(".termx/mcp.json")]);
    }
    let mut out = McpFile::default();
    for path in files {
        let Ok(data) = std::fs::read_to_string(&path) else {
            continue;
        };
        let parsed = serde_json::from_str::<McpFile>(&data);
        let Ok(file) = parsed.inspect_err(|e| {
            eprintln!("warning: invalid MCP config {}: {e}", path.display());
        }) else {
            continue;
        };
        out.servers.extend(file.servers);
        out.allow_hosts = merge_unique_ci(&out.allow_hosts, &file.allow_hosts);
        out.presets = merge_unique_ci(&out.presets, &file.presets);
        out.cache_ttl_secs = file.cache_ttl_secs.or(out.cache_ttl_secs);
        out.allow_private_net |= file.allow_private_net;
    }
    out
}

fn clean_id(v: &str) -> String {
    let f = |c: char| match c.is_ascii_alphanumeric() || matches!(c, '_' | '-') {
        true => c.to_ascii_lowercase(),
        false => '_',
    };
    v.chars().map(f).collect()
}

fn tool_name(server: &str, tool: &str) -> String {
    let mut name = format!("mcp__{}__{}", clean_id(server), clean_id(tool));
    name.truncate(64);
    name
}
