use std::collections::{BTreeMap, HashMap};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::{env, fs, time::Duration};

use anyhow::{Context, Result, anyhow, bail, ensure};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::llm_client::ApiFlavor::{self, Chat, Messages};
use StoredCredential::{ApiKey, OAuth};

const ROWS: &[&str] = &[
    "opencode-go|https://opencode.ai/inference/go/v1|kimi-k3.1-pro",
    "opencode-zen|https://opencode.ai/zen/v1|claude-sonnet-4-5",
    "anthropic|https://api.anthropic.com/v1|claude-sonnet-4-5",
    "openai|https://api.openai.com/v1|gpt-5",
    "openrouter|https://openrouter.ai/api/v1|anthropic/claude-sonnet-4.5",
    "ollama|http://localhost:11434/v1|qwen2.5-coder:32b",
];
const KEYS: &[&[&str]] = &[
    &["OPENCODE_API_KEY", "OPENCODE_ZEN_API_KEY"],
    &["OPENCODE_ZEN_API_KEY", "OPENCODE_API_KEY"],
    &["ANTHROPIC_API_KEY"],
    &["OPENAI_API_KEY"],
    &["OPENROUTER_API_KEY"],
    &[],
];

#[derive(Clone, Debug)]
pub struct ProviderPreset {
    pub id: &'static str,
    pub base_url: &'static str,
    pub api: ApiFlavor,
    pub env_keys: &'static [&'static str],
    pub default_model: &'static str,
    pub requires_key: bool,
}
pub fn resolve_preset(name: &str) -> Option<ProviderPreset> {
    let i = match name.trim().to_lowercase().as_str() {
        "opencode-go" | "opencode" | "go" => 0,
        "opencode-zen" | "zen" => 1,
        "anthropic" | "claude" => 2,
        "openai" => 3,
        "openrouter" => 4,
        "ollama" | "local" => 5,
        _ => return None,
    };
    let mut s = ROWS[i].split('|');
    let (id, base_url, default_model) = (s.next()?, s.next()?, s.next()?);
    let (api, env_keys) = (if i == 2 { Messages } else { Chat }, KEYS[i]);
    Some(ProviderPreset {
        id,
        base_url,
        api,
        env_keys,
        default_model,
        requires_key: !env_keys.is_empty(),
    })
}
pub fn list_presets() -> Vec<ProviderPreset> {
    let ids = "opencode-go opencode-zen anthropic openai openrouter ollama";
    ids.split(' ').filter_map(resolve_preset).collect()
}
pub fn opencode_go_base_url() -> String {
    let def = || ROWS[0].split('|').nth(1).unwrap().into();
    env_val("OPENCODE_GO_BASE_URL").map_or_else(def, |s| s.trim_end_matches('/').into())
}

fn env_val(k: &str) -> Option<String> {
    ne(env::var(k).ok().as_deref())
}
fn ne(v: Option<&str>) -> Option<String> {
    v.map(str::trim).filter(|s| !s.is_empty()).map(Into::into)
}
fn pick<const N: usize>(xs: [Option<String>; N]) -> Option<String> {
    xs.into_iter().flatten().next()
}
fn norm_id(p: &str) -> String {
    resolve_preset(p).map_or_else(|| p.trim().to_lowercase(), |x| x.id.into())
}
fn xdg_dir(key: &str, rel: &str, app: &str) -> Option<PathBuf> {
    let root = env_val(key).or_else(|| env_val("HOME").map(|h| format!("{h}/{rel}")))?;
    Some(PathBuf::from(root).join(app))
}
fn http(secs: u64) -> Result<reqwest::Client> {
    let b = reqwest::Client::builder().timeout(Duration::from_secs(secs));
    Ok(b.user_agent(concat!("termx/", env!("CARGO_PKG_VERSION")))
        .build()?)
}
async fn post_form(c: &reqwest::Client, u: &str, f: &[(&str, &str)]) -> Result<(u16, String)> {
    let r = c.post(u).form(f).send().await?;
    Ok((r.status().as_u16(), r.text().await.unwrap_or_default()))
}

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
            Self::ApiKey { key } => key,
            Self::OAuth { access_token, .. } => access_token,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AuthStore {
    path: PathBuf,
    credentials: BTreeMap<String, StoredCredential>,
}
impl AuthStore {
    pub fn default_path() -> PathBuf {
        let base = xdg_dir("XDG_CONFIG_HOME", ".config", "termx")
            .unwrap_or_else(|| ".config/termx".into());
        base.join("auth.json")
    }
    pub fn load() -> Self {
        Self::load_from(Self::default_path())
    }
    pub fn load_from(path: PathBuf) -> Self {
        let raw = fs::read_to_string(&path).unwrap_or_default();
        let credentials = serde_json::from_str(&raw).unwrap_or_default();
        Self { path, credentials }
    }
    pub fn save(&self) -> Result<()> {
        self.path.parent().map(fs::create_dir_all).transpose()?;
        fs::write(&self.path, serde_json::to_string_pretty(&self.credentials)?)?;
        #[cfg(unix)]
        fs::set_permissions(&self.path, fs::Permissions::from_mode(0o600))?;
        Ok(())
    }
    pub fn get(&self, provider: &str) -> Option<&StoredCredential> {
        self.credentials.get(&norm_id(provider))
    }
    pub fn token(&self, provider: &str) -> Option<String> {
        let t = self.get(provider)?.token();
        (!t.is_empty()).then(|| t.into())
    }
    pub fn is_expired(&self, provider: &str) -> bool {
        let lim = Utc::now().timestamp() + 60;
        matches!(self.get(provider), Some(OAuth { expires_at: Some(e), .. }) if *e <= lim)
    }
    pub fn set_api_key(&mut self, provider: &str, key: String) -> Result<()> {
        self.set_oauth(provider, ApiKey { key })
    }
    pub fn set_oauth(&mut self, provider: &str, cred: StoredCredential) -> Result<()> {
        self.credentials.insert(norm_id(provider), cred);
        self.save()
    }
    pub fn remove(&mut self, provider: &str) -> Result<bool> {
        let hit = self.credentials.remove(&norm_id(provider)).is_some();
        hit.then(|| self.save()).transpose()?;
        Ok(hit)
    }
    pub fn providers(&self) -> Vec<(String, String)> {
        let f = |(i, c): (&String, &_)| {
            let a = matches!(c, ApiKey { .. });
            (i.clone(), if a { "api_key" } else { "oauth" }.into())
        };
        self.credentials.iter().map(f).collect()
    }
    pub async fn refresh_if_needed(&mut self, provider: &str) -> Result<Option<String>> {
        let id = norm_id(provider);
        let (rt, url, cid) = match self.credentials.get(&id) {
            Some(c) if !self.is_expired(&id) => return Ok(Some(c.token().into())),
            Some(OAuth {
                refresh_token: Some(r),
                token_url: Some(u),
                client_id: c,
                ..
            }) => (r.clone(), u.clone(), c.clone()),
            _ => return Ok(None),
        };
        let mut form = vec![("grant_type", "refresh_token"), ("refresh_token", &rt)];
        if let Some(c) = cid.as_deref().filter(|v| !v.trim().is_empty()) {
            form.push(("client_id", c));
        }
        let (st, body) = post_form(&http(30)?, &url, &form).await?;
        ensure!(st / 100 == 2, "OAuth refresh failed ({st}): {body}");
        let next = parse_oauth(&body, Some(&rt), &url, cid.as_deref())?;
        let tok = next.token().into();
        self.set_oauth(&id, next)?;
        Ok(Some(tok))
    }
}

fn parse_oauth(s: &str, rt: Option<&str>, u: &str, id: Option<&str>) -> Result<StoredCredential> {
    let v: Value = serde_json::from_str(s).context("failed to parse OAuth token")?;
    let g = |k| v[k].as_str().map(str::to_string);
    let now = Utc::now().timestamp();
    let expires_at = v["expires_in"].as_i64().map(|n| now + n.max(0));
    Ok(OAuth {
        access_token: g("access_token").unwrap_or_default(),
        refresh_token: g("refresh_token").or_else(|| rt.map(Into::into)),
        expires_at,
        token_url: Some(u.into()),
        client_id: id.map(Into::into),
    })
}

pub async fn device_code_login(
    device_auth_url: &str,
    token_url: &str,
    client_id: &str,
    scope: &str,
) -> Result<StoredCredential> {
    let cl = http(30)?;
    let init = [("client_id", client_id), ("scope", scope)];
    let (st, body) = post_form(&cl, device_auth_url, &init).await?;
    ensure!(st / 100 == 2, "device auth failed ({st}): {body}");
    let dev: Value = serde_json::from_str(&body).context("invalid device auth JSON")?;
    let f = |k| dev[k].as_str().unwrap_or("");
    let (u, c) = (f("verification_uri"), f("user_code"));
    match dev["verification_uri_complete"].as_str() {
        Some(uri) => println!("Open this URL to authenticate:\n  {uri}"),
        None => println!("Open {u} and enter code: {c}"),
    }
    let mut secs = dev["interval"].as_u64().unwrap_or(5).max(1);
    let end = tokio::time::Instant::now()
        + Duration::from_secs(dev["expires_in"].as_u64().unwrap_or(900));
    let poll = [
        ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
        ("device_code", f("device_code")),
        ("client_id", client_id),
    ];
    while tokio::time::Instant::now() < end {
        tokio::time::sleep(Duration::from_secs(secs)).await;
        let (st, txt) = post_form(&cl, token_url, &poll).await?;
        if st / 100 == 2 {
            return parse_oauth(&txt, None, token_url, Some(client_id));
        }
        match serde_json::from_str::<Value>(&txt).unwrap_or(Value::Null)["error"].as_str() {
            Some("authorization_pending") => {}
            Some("slow_down") => secs = secs.saturating_add(5),
            Some("expired_token") => bail!("device authorization code expired"),
            Some("access_denied") => bail!("device authorization denied by user"),
            _ => bail!("device token request failed ({st}): {txt}"),
        }
    }
    bail!("device authorization timed out before user approval")
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpencodeTokenStatus {
    Missing,
    Active(String),
    Expired(String),
}
type TokenEntry = (String, Option<i64>);
static OPENCODE_DB_CACHE: Mutex<Option<HashMap<String, TokenEntry>>> = Mutex::new(None);
static WARNED_OPENCODE_EXPIRED: AtomicBool = AtomicBool::new(false);

pub fn clear_opencode_token_cache() {
    if let Ok(mut g) = OPENCODE_DB_CACHE.lock() {
        *g = None;
    }
    WARNED_OPENCODE_EXPIRED.store(false, Ordering::Relaxed);
}
fn parse_entry(v: &Value, keys: &[&str]) -> Option<TokenEntry> {
    let tok = keys.iter().find_map(|k| ne(v[*k].as_str()))?;
    let x = &v["expires"];
    let e = x.as_i64().or_else(|| x.as_f64().map(|f| f as i64));
    let exp = e.map(|n| if n > 1_000_000_000_000 { n / 1000 } else { n });
    Some((tok, exp))
}
fn load_opencode_db(db: &Path) -> HashMap<String, TokenEntry> {
    let py = "import json,sqlite3,sys\ncon=sqlite3.connect(f'file:{sys.argv[1]}?mode=ro',uri=True)\nout={}\nfor i,r in con.execute('SELECT integration_id,value FROM credential ORDER BY COALESCE(active,0) DESC,COALESCE(time_updated,0) DESC'):\n if i in out: continue\n try:\n  o=json.loads(r); t=(o.get('access') or o.get('key') or '').strip(); e=o.get('expires')\n  if t: out[i]={'token':t,'expires':e if isinstance(e,(int,float)) else None}\n except Exception: pass\nprint(json.dumps(out))";
    let mut c = Command::new("python3");
    c.args(["-c", py]).arg(db);
    c.stdin(Stdio::null()).stderr(Stdio::null());
    if db.is_file()
        && let Ok(o) = c.output()
        && o.status.success()
        && let Ok(Value::Object(m)) = serde_json::from_slice(&o.stdout)
    {
        let f = |(k, v)| Some((k, parse_entry(&v, &["token"])?));
        return m.into_iter().filter_map(f).collect();
    }
    HashMap::new()
}
pub fn opencode_cli_token_status(provider: &str) -> OpencodeTokenStatus {
    use OpencodeTokenStatus::*;
    let Some(dir) = xdg_dir("XDG_DATA_HOME", ".local/share", "opencode") else {
        return Missing;
    };
    let n = norm_id(provider);
    let mut ks = vec![provider.trim(), n.as_str()];
    if n == "opencode-go" || n == "opencode-zen" {
        ks.extend(["opencode-go", "opencode"]);
    }
    ks.retain(|k| !k.is_empty());
    let db = OPENCODE_DB_CACHE.lock().ok().and_then(|mut g| {
        let c = g.get_or_insert_with(|| load_opencode_db(&dir.join("opencode.db")));
        ks.iter().find_map(|&k| c.get(k).cloned())
    });
    let tok = db.or_else(|| {
        let raw = fs::read_to_string(dir.join("auth.json")).ok()?;
        let obj: Value = serde_json::from_str(&raw).ok()?;
        let f = |&k: &&str| parse_entry(obj.get(k)?, &["access", "key"]);
        ks.iter().find_map(f)
    });
    match tok {
        Some((t, Some(e))) if e <= Utc::now().timestamp() => Expired(t),
        Some((t, _)) => Active(t),
        None => Missing,
    }
}
pub fn read_opencode_cli_token(provider: &str) -> Option<String> {
    use OpencodeTokenStatus::*;
    match opencode_cli_token_status(provider) {
        Missing => None,
        Active(t) => Some(t),
        Expired(t) => {
            if !WARNED_OPENCODE_EXPIRED.swap(true, Ordering::Relaxed) {
                let m = "OpenCode OAuth token appears expired; run `termx auth login opencode-go`";
                eprintln!("warning: {m}");
            }
            Some(t)
        }
    }
}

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
#[derive(Clone, Debug)]
pub struct ResolvedEndpoint {
    pub provider: Option<String>,
    pub base_url: String,
    pub api: ApiFlavor,
    pub api_key: String,
    pub model: Option<String>,
    pub default_model: String,
}
pub fn resolve_endpoint(spec: &EndpointSpec<'_>) -> Result<ResolvedEndpoint> {
    let err = |v| anyhow!("unknown API flavor '{v}' (chat|responses|messages)");
    let req_api = ne(spec.explicit_api)
        .map(|v| ApiFlavor::parse(&v).ok_or_else(|| err(v)))
        .transpose()?;
    let (ok, ak) = (env_val("OPENAI_API_KEY"), env_val("ANTHROPIC_API_KEY"));
    let (ob, ab) = (env_val("OPENAI_BASE_URL"), env_val("ANTHROPIC_BASE_URL"));
    let anth_only = ak.is_some() && ok.is_none();
    let (eb, cb) = (ne(spec.explicit_base_url), ne(spec.config_base_url));
    let store = AuthStore::load();
    let cli = |id| {
        spec.use_opencode_auth
            .then(|| read_opencode_cli_token(id))
            .flatten()
    };
    let no_env = [&eb, &cb, &ok, &ak, &ob, &ab].iter().all(|v| v.is_none());
    let mut pname = ne(spec.explicit_provider);
    if pname.is_none() && spec.allow_auto_select && no_env {
        let oc = env_val("OPENCODE_API_KEY").or_else(|| env_val("OPENCODE_ZEN_API_KEY"));
        let mut ks = store.credentials.keys();
        pname = if oc.is_some() || store.token("opencode-go").is_some() {
            Some("opencode-go".into())
        } else if let Some(id) = ks.find(|k| resolve_preset(k).is_some()) {
            Some(id.clone())
        } else {
            cli("opencode-go").map(|_| "opencode-go".into())
        };
    }
    let preset = pname.as_deref().and_then(resolve_preset);
    let provider = preset.as_ref().map(|p| p.id.into()).or(pname);
    let p_api = preset.as_ref().map(|p| p.api);
    let p_base = preset.as_ref().map(|p| match p.id {
        "opencode-go" => opencode_go_base_url(),
        _ => p.base_url.into(),
    });
    let want_msg = req_api.or(p_api) == Some(Messages);
    let (b1, b2) = if want_msg { (ab, ob) } else { (ob, ab) };
    let def_api = req_api.unwrap_or(if anth_only { Messages } else { Chat });
    let base_url =
        pick([eb, b1.or(b2), cb, p_base]).unwrap_or_else(|| def_api.default_base_url().into());
    let is_anth = base_url.to_lowercase().contains("anthropic") || anth_only;
    let fb = if is_anth { Messages } else { Chat };
    let api = req_api.or(p_api).unwrap_or(fb);
    let p_key = preset.as_ref().and_then(|p| {
        let ek = p.env_keys.iter().find_map(|k| env_val(k));
        ek.or_else(|| store.token(p.id)).or_else(|| cli(p.id))
    });
    let env_key = match (&preset, api) {
        (Some(_), _) => None,
        (None, Messages) => ak.or(ok),
        (None, _) => ok,
    };
    let (ek, tk) = (ne(spec.explicit_api_key), env_val("TERMX_API_KEY"));
    let api_key = pick([ek, p_key, env_key, tk, ne(spec.config_api_key)]).unwrap_or_default();
    let dm = preset.map_or_else(|| api.default_model(), |p| p.default_model);
    let model = ne(spec.explicit_model).or_else(|| ne(spec.config_model));
    Ok(ResolvedEndpoint {
        provider,
        base_url,
        api,
        api_key,
        model,
        default_model: dm.into(),
    })
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default)]
    pub owned_by: Option<String>,
}
pub async fn fetch_models(base_url: &str, api_key: &str) -> Result<Vec<ModelInfo>> {
    let url = format!("{}/models", base_url.trim_end_matches('/'));
    let mut req = http(15)?.get(&url);
    if !api_key.trim().is_empty() {
        req = req.bearer_auth(api_key.trim());
    }
    let r = req.send().await?;
    let (st, body) = (r.status(), r.text().await.unwrap_or_default());
    ensure!(st.is_success(), "model discovery failed ({st}): {body}");
    parse_models_response(&body)
}
pub fn parse_models_response(body: &str) -> Result<Vec<ModelInfo>> {
    let v: Value = serde_json::from_str(body).context("invalid JSON in /models response")?;
    let items = v.as_array().or_else(|| v["data"].as_array());
    let items = items.ok_or_else(|| anyhow!("unexpected /models response format"))?;
    let parse = |i: &Value| serde_json::from_value(i.clone()).ok();
    let mut out: Vec<ModelInfo> = items.iter().filter_map(parse).collect();
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}
