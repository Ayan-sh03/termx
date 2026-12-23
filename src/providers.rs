use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::llm_client::ApiFlavor;

const DEFAULT_OPENCODE_GO_BASE_URL: &str = "https://opencode.ai/inference/go/v1";
const DEFAULT_OPENCODE_ZEN_BASE_URL: &str = "https://opencode.ai/zen/v1";
const DEFAULT_ANTHROPIC_BASE_URL: &str = "https://api.anthropic.com/v1";
const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
const DEFAULT_OPENROUTER_BASE_URL: &str = "https://openrouter.ai/api/v1";
const DEFAULT_OLLAMA_BASE_URL: &str = "http://localhost:11434/v1";

const EXPIRY_LEEWAY_SECS: i64 = 60;
const MODELS_TIMEOUT_SECS: u64 = 15;
const AUTH_TIMEOUT_SECS: u64 = 30;
const DEVICE_CODE_GRANT: &str = "urn:ietf:params:oauth:grant-type:device_code";
const USER_AGENT: &str = concat!("termx/", env!("CARGO_PKG_VERSION"));

const PRESETS: &[ProviderPreset] = &[
    ProviderPreset {
        id: "opencode-go",
        base_url: DEFAULT_OPENCODE_GO_BASE_URL,
        api: ApiFlavor::Chat,
        env_keys: &["OPENCODE_API_KEY", "OPENCODE_ZEN_API_KEY"],
        default_model: "kimi-k3.1-pro",
        requires_key: true,
    },
    ProviderPreset {
        id: "opencode-zen",
        base_url: DEFAULT_OPENCODE_ZEN_BASE_URL,
        api: ApiFlavor::Chat,
        env_keys: &["OPENCODE_ZEN_API_KEY", "OPENCODE_API_KEY"],
        default_model: "claude-sonnet-4-5",
        requires_key: true,
    },
    ProviderPreset {
        id: "anthropic",
        base_url: DEFAULT_ANTHROPIC_BASE_URL,
        api: ApiFlavor::Messages,
        env_keys: &["ANTHROPIC_API_KEY"],
        default_model: "claude-sonnet-4-5",
        requires_key: true,
    },
    ProviderPreset {
        id: "openai",
        base_url: DEFAULT_OPENAI_BASE_URL,
        api: ApiFlavor::Chat,
        env_keys: &["OPENAI_API_KEY"],
        default_model: "gpt-5",
        requires_key: true,
    },
    ProviderPreset {
        id: "openrouter",
        base_url: DEFAULT_OPENROUTER_BASE_URL,
        api: ApiFlavor::Chat,
        env_keys: &["OPENROUTER_API_KEY"],
        default_model: "anthropic/claude-sonnet-4.5",
        requires_key: true,
    },
    ProviderPreset {
        id: "ollama",
        base_url: DEFAULT_OLLAMA_BASE_URL,
        api: ApiFlavor::Chat,
        env_keys: &[],
        default_model: "qwen2.5-coder:32b",
        requires_key: false,
    },
];

/// Built-in LLM provider configuration preset.
#[derive(Clone, Debug)]
pub struct ProviderPreset {
    pub id: &'static str,
    pub base_url: &'static str,
    pub api: ApiFlavor,
    pub env_keys: &'static [&'static str],
    pub default_model: &'static str,
    pub requires_key: bool,
}

/// Resolve a built-in provider preset by canonical ID or alias.
pub fn resolve_preset(name: &str) -> Option<ProviderPreset> {
    let canonical = match name.trim().to_lowercase().as_str() {
        "opencode-go" | "opencode" | "go" => "opencode-go",
        "opencode-zen" | "zen" => "opencode-zen",
        "anthropic" | "claude" => "anthropic",
        "openai" => "openai",
        "openrouter" => "openrouter",
        "ollama" | "local" => "ollama",
        _ => return None,
    };
    PRESETS
        .iter()
        .find(|preset| preset.id == canonical)
        .cloned()
}

/// Return all built-in provider presets.
pub fn list_presets() -> Vec<ProviderPreset> {
    PRESETS.to_vec()
}

/// Return the OpenCode Go base URL, honoring `OPENCODE_GO_BASE_URL` if set.
pub fn opencode_go_base_url() -> String {
    std::env::var("OPENCODE_GO_BASE_URL")
        .ok()
        .map(|val| val.trim().trim_end_matches('/').to_string())
        .filter(|val| !val.is_empty())
        .unwrap_or_else(|| DEFAULT_OPENCODE_GO_BASE_URL.to_string())
}

fn normalize_provider_id(provider: &str) -> String {
    if let Some(preset) = resolve_preset(provider) {
        preset.id.to_string()
    } else {
        provider.trim().to_lowercase()
    }
}

/// Credential persisted in [`AuthStore`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StoredCredential {
    ApiKey {
        key: String,
    },
    OAuth {
        access_token: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refresh_token: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        expires_at: Option<i64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token_url: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        client_id: Option<String>,
    },
}

impl StoredCredential {
    fn token(&self) -> &str {
        match self {
            Self::ApiKey { key } => key.as_str(),
            Self::OAuth { access_token, .. } => access_token.as_str(),
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            Self::ApiKey { .. } => "api_key",
            Self::OAuth { .. } => "oauth",
        }
    }

    fn is_expired(&self, now_secs: i64) -> bool {
        match self {
            Self::ApiKey { .. } => false,
            Self::OAuth { expires_at, .. } => expires_at
                .map(|exp| exp <= now_secs + EXPIRY_LEEWAY_SECS)
                .unwrap_or(false),
        }
    }
}

/// Persistent credential and OAuth token store (default `~/.config/termx/auth.json`).
#[derive(Clone, Debug)]
pub struct AuthStore {
    path: PathBuf,
    credentials: BTreeMap<String, StoredCredential>,
}

impl AuthStore {
    /// Default path for the credential store (`~/.config/termx/auth.json`).
    pub fn default_path() -> PathBuf {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
            let trimmed = xdg.trim();
            if !trimmed.is_empty() {
                return PathBuf::from(trimmed).join("termx").join("auth.json");
            }
        }
        let home = std::env::var("HOME")
            .ok()
            .filter(|val| !val.trim().is_empty())
            .unwrap_or_else(|| ".".to_string());
        PathBuf::from(home)
            .join(".config")
            .join("termx")
            .join("auth.json")
    }

    /// Load credentials from the default store path, returning an empty store on error.
    pub fn load() -> Self {
        Self::load_from(Self::default_path())
    }

    /// Load credentials from a specific path, returning an empty store if missing or unreadable.
    pub fn load_from(path: PathBuf) -> Self {
        let credentials = fs::read_to_string(&path)
            .ok()
            .and_then(|raw| serde_json::from_str::<BTreeMap<String, StoredCredential>>(&raw).ok())
            .unwrap_or_default();
        Self { path, credentials }
    }

    /// Persist credentials to disk with `0o600` permissions on Unix.
    pub fn save(&self) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create auth directory {}", parent.display()))?;
        }
        let serialized =
            serde_json::to_string_pretty(&self.credentials).context("failed to serialize auth")?;
        write_secure_file(&self.path, &serialized)
    }

    /// Retrieve a stored credential, normalizing provider aliases.
    pub fn get(&self, provider: &str) -> Option<&StoredCredential> {
        let id = normalize_provider_id(provider);
        self.credentials.get(&id)
    }

    /// Return the raw API key or OAuth access token for a provider.
    pub fn token(&self, provider: &str) -> Option<String> {
        self.get(provider)
            .map(|cred| cred.token().to_string())
            .filter(|token| !token.is_empty())
    }

    /// Return `true` if the provider holds an OAuth credential expiring within 60 seconds.
    pub fn is_expired(&self, provider: &str) -> bool {
        let now = Utc::now().timestamp();
        self.get(provider)
            .map(|cred| cred.is_expired(now))
            .unwrap_or(false)
    }

    /// Store an API key for a provider and save the store.
    pub fn set_api_key(&mut self, provider: &str, key: String) -> Result<()> {
        let id = normalize_provider_id(provider);
        self.credentials
            .insert(id, StoredCredential::ApiKey { key });
        self.save()
    }

    /// Store an OAuth credential for a provider and save the store.
    pub fn set_oauth(&mut self, provider: &str, cred: StoredCredential) -> Result<()> {
        let id = normalize_provider_id(provider);
        self.credentials.insert(id, cred);
        self.save()
    }

    /// Remove a stored credential for a provider and save if removed.
    pub fn remove(&mut self, provider: &str) -> Result<bool> {
        let id = normalize_provider_id(provider);
        let removed = self.credentials.remove(&id).is_some();
        if removed {
            self.save()?;
        }
        Ok(removed)
    }

    /// List stored provider IDs paired with their credential kind (`"api_key"` or `"oauth"`).
    /// Secrets are never included.
    pub fn providers(&self) -> Vec<(String, String)> {
        self.credentials
            .iter()
            .map(|(id, cred)| (id.clone(), cred.kind().to_string()))
            .collect()
    }

    /// Refresh an expired OAuth credential if it has both `refresh_token` and `token_url`.
    /// Returns the valid access token if available.
    pub async fn refresh_if_needed(&mut self, provider: &str) -> Result<Option<String>> {
        let id = normalize_provider_id(provider);
        let now = Utc::now().timestamp();
        let Some(existing) = self.credentials.get(&id).cloned() else {
            return Ok(None);
        };

        if !existing.is_expired(now) {
            return Ok(Some(existing.token().to_string()));
        }

        let StoredCredential::OAuth {
            refresh_token: Some(refresh_token),
            token_url: Some(token_url),
            client_id,
            ..
        } = existing
        else {
            return Ok(None);
        };

        let updated = refresh_oauth_token(&token_url, &refresh_token, client_id.as_deref()).await?;
        let new_token = updated.token().to_string();
        self.credentials.insert(id, updated);
        self.save()?;
        Ok(Some(new_token))
    }
}

fn write_secure_file(path: &Path, content: &str) -> Result<()> {
    fs::write(path, content)
        .with_context(|| format!("failed to write auth store {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o600);
        fs::set_permissions(path, perms)
            .with_context(|| format!("failed to set 0600 permissions on {}", path.display()))?;
    }
    Ok(())
}

#[derive(Deserialize)]
struct OAuthTokenResponse {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default)]
    expires_in: Option<i64>,
}

async fn refresh_oauth_token(
    token_url: &str,
    refresh_token: &str,
    client_id: Option<&str>,
) -> Result<StoredCredential> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(AUTH_TIMEOUT_SECS))
        .user_agent(USER_AGENT)
        .build()
        .context("failed to build HTTP client for OAuth refresh")?;

    let mut form = vec![
        ("grant_type", "refresh_token"),
        ("refresh_token", refresh_token),
    ];
    if let Some(cid) = client_id.filter(|val| !val.trim().is_empty()) {
        form.push(("client_id", cid));
    }

    let response = client
        .post(token_url)
        .form(&form)
        .send()
        .await
        .with_context(|| format!("OAuth token refresh request failed for {token_url}"))?;

    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        bail!("OAuth token refresh failed with status {status}: {body}");
    }

    let payload: OAuthTokenResponse = response
        .json()
        .await
        .context("failed to parse OAuth refresh response")?;
    let expires_at = payload
        .expires_in
        .map(|secs| Utc::now().timestamp() + secs.max(0));

    Ok(StoredCredential::OAuth {
        access_token: payload.access_token,
        refresh_token: payload
            .refresh_token
            .or_else(|| Some(refresh_token.to_string())),
        expires_at,
        token_url: Some(token_url.to_string()),
        client_id: client_id.map(ToString::to_string),
    })
}

#[derive(Deserialize)]
struct DeviceAuthResponse {
    device_code: String,
    user_code: String,
    verification_uri: String,
    #[serde(default)]
    verification_uri_complete: Option<String>,
    #[serde(default)]
    expires_in: Option<u64>,
    #[serde(default)]
    interval: Option<u64>,
}

/// Perform an RFC 8628 OAuth 2.0 Device Authorization Grant flow.
pub async fn device_code_login(
    device_auth_url: &str,
    token_url: &str,
    client_id: &str,
    scope: &str,
) -> Result<StoredCredential> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(AUTH_TIMEOUT_SECS))
        .user_agent(USER_AGENT)
        .build()
        .context("failed to build HTTP client for device code login")?;

    let auth_resp = client
        .post(device_auth_url)
        .form(&[("client_id", client_id), ("scope", scope)])
        .send()
        .await
        .with_context(|| format!("device authorization request failed for {device_auth_url}"))?;

    if !auth_resp.status().is_success() {
        let status = auth_resp.status();
        let body = auth_resp.text().await.unwrap_or_default();
        bail!("device authorization failed with status {status}: {body}");
    }

    let device: DeviceAuthResponse = auth_resp
        .json()
        .await
        .context("failed to parse device authorization response")?;

    print_device_instructions(&device);

    poll_device_token(&client, token_url, client_id, &device).await
}

fn print_device_instructions(device: &DeviceAuthResponse) {
    if let Some(complete_uri) = &device.verification_uri_complete {
        println!("Open this URL to authenticate:\n  {complete_uri}");
    } else {
        println!(
            "Open {} and enter code: {}",
            device.verification_uri, device.user_code
        );
    }
}

async fn poll_device_token(
    client: &reqwest::Client,
    token_url: &str,
    client_id: &str,
    device: &DeviceAuthResponse,
) -> Result<StoredCredential> {
    let mut interval_secs = device.interval.unwrap_or(5).max(1);
    let expires_in = device.expires_in.unwrap_or(900);
    let deadline = tokio::time::Instant::now() + Duration::from_secs(expires_in);

    loop {
        if tokio::time::Instant::now() >= deadline {
            bail!("device authorization timed out before user approval");
        }
        tokio::time::sleep(Duration::from_secs(interval_secs)).await;

        let resp = client
            .post(token_url)
            .form(&[
                ("grant_type", DEVICE_CODE_GRANT),
                ("device_code", device.device_code.as_str()),
                ("client_id", client_id),
            ])
            .send()
            .await
            .with_context(|| format!("device token polling failed for {token_url}"))?;

        let status = resp.status();
        let body = resp.text().await.unwrap_or_default();
        if status.is_success() {
            let payload: OAuthTokenResponse =
                serde_json::from_str(&body).context("failed to parse device token response")?;
            let expires_at = payload
                .expires_in
                .map(|secs| Utc::now().timestamp() + secs.max(0));
            return Ok(StoredCredential::OAuth {
                access_token: payload.access_token,
                refresh_token: payload.refresh_token,
                expires_at,
                token_url: Some(token_url.to_string()),
                client_id: Some(client_id.to_string()),
            });
        }

        let err_code = serde_json::from_str::<Value>(&body)
            .ok()
            .and_then(|val| val.get("error").and_then(Value::as_str).map(str::to_string))
            .unwrap_or_default();
        match err_code.as_str() {
            "authorization_pending" => continue,
            "slow_down" => interval_secs = interval_secs.saturating_add(5),
            "expired_token" => bail!("device authorization code expired"),
            "access_denied" => bail!("device authorization denied by user"),
            _ => bail!("device token request failed with status {status}: {body}"),
        }
    }
}

/// Status of a token read from OpenCode CLI's local credential store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpencodeTokenStatus {
    Missing,
    Active(String),
    Expired(String),
}

#[derive(Clone, Debug)]
struct OpencodeDbToken {
    token: String,
    expires_secs: Option<i64>,
}

type OpencodeDbCache = Mutex<Option<HashMap<String, Option<OpencodeDbToken>>>>;

static OPENCODE_DB_CACHE: OnceLock<OpencodeDbCache> = OnceLock::new();
static WARNED_OPENCODE_EXPIRED: AtomicBool = AtomicBool::new(false);

fn opencode_cache() -> &'static OpencodeDbCache {
    OPENCODE_DB_CACHE.get_or_init(|| Mutex::new(None))
}

/// Clear the cached `opencode.db` credential snapshot (e.g. after `opencode auth login`).
pub fn clear_opencode_token_cache() {
    if let Ok(mut guard) = opencode_cache().lock() {
        *guard = None;
    }
    WARNED_OPENCODE_EXPIRED.store(false, Ordering::Relaxed);
}

fn normalize_expires_secs(raw: i64) -> i64 {
    if raw > 1_000_000_000_000 {
        raw / 1000
    } else {
        raw
    }
}

fn extract_expires_secs(entry: &Value) -> Option<i64> {
    let raw = entry.get("expires")?;
    let num = raw.as_i64().or_else(|| raw.as_f64().map(|f| f as i64))?;
    Some(normalize_expires_secs(num))
}

fn token_status(tok: OpencodeDbToken) -> OpencodeTokenStatus {
    if tok
        .expires_secs
        .is_some_and(|exp| exp <= Utc::now().timestamp())
    {
        OpencodeTokenStatus::Expired(tok.token)
    } else {
        OpencodeTokenStatus::Active(tok.token)
    }
}

fn provider_candidates(provider: &str) -> Vec<String> {
    let trimmed = provider.trim();
    let normalized = normalize_provider_id(provider);
    let mut keys = match normalized.as_str() {
        "opencode-go" | "opencode-zen" => vec![
            trimmed.to_string(),
            normalized,
            "opencode-go".to_string(),
            "opencode".to_string(),
        ],
        _ => vec![trimmed.to_string(), normalized],
    };
    keys.retain(|k| !k.is_empty());
    keys
}

/// Inspect OpenCode CLI's local `opencode.db` / `auth.json` token and expiry status.
pub fn opencode_cli_token_status(provider: &str) -> OpencodeTokenStatus {
    let Some(dir) = opencode_cli_data_dir() else {
        return OpencodeTokenStatus::Missing;
    };
    if let Some(tok) = read_opencode_db_cached(&dir.join("opencode.db"), provider) {
        return token_status(tok);
    }
    let json_path = dir.join("auth.json");
    if let Ok(raw) = fs::read_to_string(json_path)
        && let Some(tok) = parse_opencode_auth_json_entry(&raw, provider)
    {
        return token_status(tok);
    }
    OpencodeTokenStatus::Missing
}

/// Explicitly opt-in helper that reads OpenCode CLI's local `opencode.db` / `auth.json` token.
///
/// Checks `$XDG_DATA_HOME/opencode/` or `$HOME/.local/share/opencode/`.
/// Warns once to stderr if an OAuth token appears expired, still returning `Some(token)`.
pub fn read_opencode_cli_token(provider: &str) -> Option<String> {
    match opencode_cli_token_status(provider) {
        OpencodeTokenStatus::Missing => None,
        OpencodeTokenStatus::Active(token) => Some(token),
        OpencodeTokenStatus::Expired(token) => {
            if !WARNED_OPENCODE_EXPIRED.swap(true, Ordering::Relaxed) {
                eprintln!(
                    "warning: OpenCode OAuth token appears expired; run `termx auth login opencode-go`"
                );
            }
            Some(token)
        }
    }
}

fn opencode_cli_data_dir() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed).join("opencode"));
        }
    }
    let home = std::env::var("HOME").ok()?;
    let trimmed = home.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(
        PathBuf::from(trimmed)
            .join(".local")
            .join("share")
            .join("opencode"),
    )
}

fn load_all_opencode_db_tokens(db_path: &Path) -> HashMap<String, Option<OpencodeDbToken>> {
    let mut map = HashMap::new();
    if !db_path.is_file() {
        return map;
    }
    let script = r#"
import json, sqlite3, sys
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
rows = con.execute(
    "SELECT integration_id, value FROM credential ORDER BY COALESCE(active, 0) DESC, COALESCE(time_updated, 0) DESC"
).fetchall()
out = {}
for iid, raw in rows:
    if iid in out:
        continue
    try:
        obj = json.loads(raw)
        tok = (obj.get("access") or obj.get("key") or "").strip()
        if tok:
            exp = obj.get("expires")
            out[iid] = {"token": tok, "expires": exp if isinstance(exp, (int, float)) else None}
    except Exception:
        pass
print(json.dumps(out))
"#;
    let Ok(out) = std::process::Command::new("python3")
        .arg("-c")
        .arg(script)
        .arg(db_path)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
    else {
        return map;
    };
    if !out.status.success() {
        return map;
    }
    let Ok(Value::Object(entries)) = serde_json::from_slice::<Value>(&out.stdout) else {
        return map;
    };
    for (id, entry) in entries {
        let token = entry
            .get("token")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(|t| OpencodeDbToken {
                token: t.to_string(),
                expires_secs: extract_expires_secs(&entry),
            });
        map.insert(id, token);
    }
    map
}

fn read_opencode_db_cached(db_path: &Path, provider: &str) -> Option<OpencodeDbToken> {
    let mut guard = opencode_cache().lock().ok()?;
    let cache = guard.get_or_insert_with(|| load_all_opencode_db_tokens(db_path));
    let keys = provider_candidates(provider);
    for key in &keys {
        if let Some(entry) = cache.get(key) {
            return entry.clone();
        }
    }
    None
}

/// Parse an OpenCode CLI `auth.json` payload and extract the `"access"` or `"key"` token.
#[cfg(test)]
pub fn parse_opencode_auth_json(raw: &str, provider: &str) -> Option<String> {
    parse_opencode_auth_json_entry(raw, provider).map(|entry| entry.token)
}

fn parse_opencode_auth_json_entry(raw: &str, provider: &str) -> Option<OpencodeDbToken> {
    let root: Value = serde_json::from_str(raw).ok()?;
    let obj = root.as_object()?;
    for key in provider_candidates(provider) {
        if let Some(entry) = obj.get(&key)
            && let Some(token) = extract_opencode_token(entry)
        {
            return Some(OpencodeDbToken {
                token,
                expires_secs: extract_expires_secs(entry),
            });
        }
    }
    None
}

fn extract_opencode_token(entry: &Value) -> Option<String> {
    entry
        .get("access")
        .or_else(|| entry.get("key"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|val| !val.is_empty())
        .map(ToString::to_string)
}

/// Inputs for unified provider/base-URL/API/key/model resolution.
#[derive(Clone, Debug)]
pub struct EndpointSpec<'a> {
    pub explicit_provider: Option<&'a str>,
    pub explicit_api: Option<&'a str>,
    pub explicit_base_url: Option<&'a str>,
    pub explicit_api_key: Option<&'a str>,
    pub explicit_model: Option<&'a str>,
    pub config_base_url: Option<&'a str>,
    pub config_api_key: Option<&'a str>,
    pub config_model: Option<&'a str>,
    pub use_opencode_auth: bool,
    pub allow_auto_select: bool,
}

/// Resolved LLM endpoint parameters produced by [`resolve_endpoint`].
#[derive(Clone, Debug)]
pub struct ResolvedEndpoint {
    pub provider: Option<String>,
    pub base_url: String,
    pub api: ApiFlavor,
    pub api_key: String,
    pub model: Option<String>,
    pub default_model: String,
}

/// Resolve provider preset, base URL, API flavor, API key, and model in one place.
pub fn resolve_endpoint(spec: &EndpointSpec<'_>) -> Result<ResolvedEndpoint> {
    let env_key = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let non_empty = |val: Option<&str>| {
        val.map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToString::to_string)
    };
    let requested_api = match non_empty(spec.explicit_api) {
        Some(value) => Some(ApiFlavor::parse(&value).ok_or_else(|| {
            anyhow::anyhow!("unknown API flavor '{}' (chat|responses|messages)", value)
        })?),
        None => None,
    };

    let explicit_provider = non_empty(spec.explicit_provider);
    let has_explicit_base =
        non_empty(spec.explicit_base_url).is_some() || non_empty(spec.config_base_url).is_some();
    let auth_store = AuthStore::load();
    let can_auto_select = spec.allow_auto_select
        && explicit_provider.is_none()
        && !has_explicit_base
        && env_key("OPENAI_API_KEY").is_none()
        && env_key("ANTHROPIC_API_KEY").is_none()
        && env_key("OPENAI_BASE_URL").is_none()
        && env_key("ANTHROPIC_BASE_URL").is_none();

    let auto_provider = if can_auto_select {
        if env_key("OPENCODE_API_KEY").is_some()
            || env_key("OPENCODE_ZEN_API_KEY").is_some()
            || auth_store.token("opencode-go").is_some()
        {
            Some("opencode-go".to_string())
        } else if let Some((id, _)) = auth_store
            .providers()
            .into_iter()
            .find(|(id, _)| resolve_preset(id).is_some())
        {
            Some(id)
        } else if spec.use_opencode_auth && read_opencode_cli_token("opencode-go").is_some() {
            Some("opencode-go".to_string())
        } else {
            None
        }
    } else {
        None
    };

    let provider_name = explicit_provider.or(auto_provider);
    let preset = provider_name.as_deref().and_then(resolve_preset);
    let provider = preset.as_ref().map(|p| p.id.to_string()).or(provider_name);

    let preset_base = preset.as_ref().map(|p| {
        if p.id == "opencode-go" {
            opencode_go_base_url()
        } else {
            p.base_url.to_string()
        }
    });
    let env_base = match requested_api.or_else(|| preset.as_ref().map(|p| p.api)) {
        Some(ApiFlavor::Messages) => {
            env_key("ANTHROPIC_BASE_URL").or_else(|| env_key("OPENAI_BASE_URL"))
        }
        _ => env_key("OPENAI_BASE_URL").or_else(|| env_key("ANTHROPIC_BASE_URL")),
    };
    let anthropic_only =
        env_key("ANTHROPIC_API_KEY").is_some() && env_key("OPENAI_API_KEY").is_none();
    let base_url = non_empty(spec.explicit_base_url)
        .or(env_base)
        .or_else(|| non_empty(spec.config_base_url))
        .or(preset_base)
        .unwrap_or_else(|| {
            requested_api
                .unwrap_or(if anthropic_only {
                    ApiFlavor::Messages
                } else {
                    ApiFlavor::Chat
                })
                .default_base_url()
                .to_string()
        });

    let api = requested_api
        .or_else(|| preset.as_ref().map(|p| p.api))
        .unwrap_or_else(|| {
            if base_url.to_lowercase().contains("anthropic") || anthropic_only {
                ApiFlavor::Messages
            } else {
                ApiFlavor::Chat
            }
        });

    let preset_api_key = preset.as_ref().and_then(|p| {
        p.env_keys
            .iter()
            .find_map(|key| env_key(key))
            .or_else(|| auth_store.token(p.id))
            .or_else(|| {
                spec.use_opencode_auth
                    .then(|| read_opencode_cli_token(p.id))
                    .flatten()
            })
    });
    let fallback_env_key = if preset.is_some() {
        None
    } else {
        match api {
            ApiFlavor::Messages => {
                env_key("ANTHROPIC_API_KEY").or_else(|| env_key("OPENAI_API_KEY"))
            }
            ApiFlavor::Chat | ApiFlavor::Responses => env_key("OPENAI_API_KEY"),
        }
    };
    let api_key = non_empty(spec.explicit_api_key)
        .or(preset_api_key)
        .or(fallback_env_key)
        .or_else(|| env_key("TERMX_API_KEY"))
        .or_else(|| non_empty(spec.config_api_key))
        .unwrap_or_default();

    let default_model = preset
        .as_ref()
        .map(|p| p.default_model.to_string())
        .unwrap_or_else(|| api.default_model().to_string());
    let model = non_empty(spec.explicit_model).or_else(|| non_empty(spec.config_model));

    Ok(ResolvedEndpoint {
        provider,
        base_url,
        api,
        api_key,
        model,
        default_model,
    })
}

/// Metadata for a model returned by a provider's `/models` endpoint.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default)]
    pub owned_by: Option<String>,
}

/// Discover available models by querying `GET <base_url>/models`.
pub async fn fetch_models(base_url: &str, api_key: &str) -> Result<Vec<ModelInfo>> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(MODELS_TIMEOUT_SECS))
        .user_agent(USER_AGENT)
        .build()
        .context("failed to build HTTP client for model discovery")?;

    let mut request = client.get(&url);
    if !api_key.trim().is_empty() {
        request = request.bearer_auth(api_key.trim());
    }

    let response = request
        .send()
        .await
        .with_context(|| format!("GET {url} failed"))?;
    if !response.status().is_success() {
        let status = response.status();
        let body = response.text().await.unwrap_or_default();
        bail!("model discovery failed with status {status}: {body}");
    }

    let body = response
        .text()
        .await
        .context("failed to read /models response body")?;
    parse_models_response(&body)
}

/// Parse an OpenAI-style `{"data": [...]}` or bare JSON array `/models` response.
pub fn parse_models_response(body: &str) -> Result<Vec<ModelInfo>> {
    let value: Value = serde_json::from_str(body).context("invalid JSON in /models response")?;
    let items = if let Some(arr) = value.as_array() {
        arr
    } else if let Some(arr) = value.get("data").and_then(Value::as_array) {
        arr
    } else {
        bail!("unexpected /models response format: expected array or object with 'data' array");
    };

    let mut models: Vec<ModelInfo> = items
        .iter()
        .filter_map(|item| serde_json::from_value::<ModelInfo>(item.clone()).ok())
        .collect();
    models.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(models)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn resolve_preset_and_aliases() {
        let go = resolve_preset("opencode-go").expect("opencode-go preset");
        assert_eq!(go.id, "opencode-go");
        assert_eq!(go.base_url, "https://opencode.ai/inference/go/v1");
        assert_eq!(go.api, ApiFlavor::Chat);
        assert_eq!(go.default_model, "kimi-k3.1-pro");
        assert!(go.requires_key);

        assert_eq!(resolve_preset("go").unwrap().id, "opencode-go");
        assert_eq!(resolve_preset("opencode").unwrap().id, "opencode-go");
        assert_eq!(resolve_preset("zen").unwrap().id, "opencode-zen");
        assert_eq!(resolve_preset("anthropic").unwrap().id, "anthropic");
        assert_eq!(resolve_preset("claude").unwrap().api, ApiFlavor::Messages);
        assert_eq!(resolve_preset("openai").unwrap().id, "openai");
        assert_eq!(resolve_preset("openrouter").unwrap().id, "openrouter");

        let ollama = resolve_preset("ollama").expect("ollama preset");
        assert_eq!(ollama.id, "ollama");
        assert!(!ollama.requires_key);
        assert_eq!(resolve_preset("local").unwrap().id, "ollama");

        assert!(resolve_preset("unknown-provider").is_none());
        assert_eq!(list_presets().len(), 6);
    }

    #[test]
    fn auth_store_roundtrip_expiry_and_remove() {
        let dir = TempDir::new().expect("tempdir");
        let path = dir.path().join("auth.json");

        let mut store = AuthStore::load_from(path.clone());
        store
            .set_api_key("go", "secret-go-key".to_string())
            .expect("save api key");

        let now = Utc::now().timestamp();
        store
            .set_oauth(
                "openai",
                StoredCredential::OAuth {
                    access_token: "access-123".to_string(),
                    refresh_token: Some("refresh-456".to_string()),
                    expires_at: Some(now + 30), // within 60s leeway -> expired
                    token_url: Some("https://example.com/token".to_string()),
                    client_id: Some("cid".to_string()),
                },
            )
            .expect("save oauth");

        let reloaded = AuthStore::load_from(path.clone());
        assert_eq!(
            reloaded.token("opencode-go").as_deref(),
            Some("secret-go-key")
        );
        assert_eq!(reloaded.token("opencode").as_deref(), Some("secret-go-key"));
        assert!(!reloaded.is_expired("opencode-go"));
        assert!(reloaded.is_expired("openai"));

        let providers = reloaded.providers();
        assert_eq!(
            providers,
            vec![
                ("openai".to_string(), "oauth".to_string()),
                ("opencode-go".to_string(), "api_key".to_string()),
            ]
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).expect("metadata").permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let mut mutable = reloaded;
        assert!(mutable.remove("opencode").expect("remove existing"));
        assert!(!mutable.remove("opencode-go").expect("remove missing"));
        assert!(AuthStore::load_from(path).token("opencode-go").is_none());
    }

    #[test]
    fn parse_models_response_data_wrapper_and_bare_array() {
        let wrapped = r#"{
            "object": "list",
            "data": [
                {"id": "z-model", "owned_by": "org-b"},
                {"id": "a-model", "owned_by": "org-a"}
            ]
        }"#;
        let models = parse_models_response(wrapped).expect("parse wrapped");
        assert_eq!(
            models,
            vec![
                ModelInfo {
                    id: "a-model".to_string(),
                    owned_by: Some("org-a".to_string()),
                },
                ModelInfo {
                    id: "z-model".to_string(),
                    owned_by: Some("org-b".to_string()),
                },
            ]
        );

        let bare = r#"[{"id": "m2"}, {"id": "m1"}]"#;
        let bare_models = parse_models_response(bare).expect("parse bare");
        assert_eq!(bare_models.len(), 2);
        assert_eq!(bare_models[0].id, "m1");
        assert_eq!(bare_models[0].owned_by, None);
        assert_eq!(bare_models[1].id, "m2");
    }

    #[test]
    fn parse_opencode_auth_json_variants() {
        let with_go_key = r#"{"opencode-go": {"type": "api", "key": "sk-go-123"}}"#;
        assert_eq!(
            parse_opencode_auth_json(with_go_key, "opencode-go").as_deref(),
            Some("sk-go-123")
        );
        assert_eq!(
            parse_opencode_auth_json(with_go_key, "go").as_deref(),
            Some("sk-go-123")
        );

        let with_opencode_access = r#"{"opencode": {"type": "oauth", "access": "tok-access-456"}}"#;
        assert_eq!(
            parse_opencode_auth_json(with_opencode_access, "opencode-go").as_deref(),
            Some("tok-access-456")
        );
        assert_eq!(
            parse_opencode_auth_json(with_opencode_access, "opencode").as_deref(),
            Some("tok-access-456")
        );

        let empty = r#"{"other": {"key": "nope"}}"#;
        assert!(parse_opencode_auth_json(empty, "opencode-go").is_none());
    }
}
