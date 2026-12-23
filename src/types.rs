use chrono::{self, Utc};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String, // "function"
    pub function: FunctionCall,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String, // raw JSON string
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ImageAttachment {
    pub media_type: String,
    pub base64_data: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Message {
    pub role: String, // "user" | "assistant" | "tool" | "system"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Model thinking/reasoning text preserved across turns when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Provider-specific signature for thinking blocks (e.g. Anthropic `signature`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_signature: Option<String>,
    /// Attached images (e.g. from `@screenshot.png`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageAttachment>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: Some(content.into()),
            ..Default::default()
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(content.into()),
            ..Default::default()
        }
    }

    pub fn user_with_images(content: impl Into<String>, images: Vec<ImageAttachment>) -> Self {
        Self {
            role: "user".into(),
            content: Some(content.into()),
            images,
            ..Default::default()
        }
    }

    #[allow(dead_code)]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: Some(content.into()),
            ..Default::default()
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(content.into()),
            tool_call_id: Some(tool_call_id.into()),
            ..Default::default()
        }
    }
}

/// Token accounting for a session (cumulative).
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub cache_read_tokens: u64,
    #[serde(default)]
    pub cache_creation_tokens: u64,
    /// Prompt tokens reported by the most recent LLM request (for context-window compaction).
    #[serde(default)]
    pub last_prompt_tokens: u64,
}

impl Usage {
    pub fn is_zero(&self) -> bool {
        self.total_tokens == 0 && self.requests == 0
    }

    pub fn add(&mut self, other: &Usage) {
        self.prompt_tokens += other.prompt_tokens;
        self.completion_tokens += other.completion_tokens;
        self.total_tokens += other.total_tokens;
        self.requests += other.requests;
        self.cache_read_tokens += other.cache_read_tokens;
        self.cache_creation_tokens += other.cache_creation_tokens;
        if other.last_prompt_tokens > 0 {
            self.last_prompt_tokens = other.last_prompt_tokens;
        }
    }
}

/// A single item in the agent's todo list.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Todo {
    pub id: String,
    pub content: String,
    /// pending | in_progress | completed | cancelled
    pub status: String,
    /// high | medium | low
    #[serde(default)]
    pub priority: String,
}

impl Todo {
    pub fn new(
        id: impl Into<String>,
        content: impl Into<String>,
        status: impl Into<String>,
        priority: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            content: content.into(),
            status: status.into(),
            priority: priority.into(),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Session {
    pub id: String,
    pub messages: Vec<Message>,
    pub created_at: chrono::DateTime<Utc>,
    pub updated_at: chrono::DateTime<Utc>,
    pub title: Option<String>,
    pub model: Option<String>,
    /// Working directory the session was created in.
    #[serde(default)]
    pub cwd: String,
    /// TODO list maintained by the agent.
    #[serde(default)]
    pub todos: Vec<Todo>,
    /// Cumulative token usage.
    #[serde(default)]
    pub usage: Usage,
    /// Latest conversation summary produced by compaction.
    #[serde(default)]
    pub summary: Option<String>,
    /// Set for sessions spawned by the `task` (subagent) tool.
    #[serde(default)]
    pub parent_id: Option<String>,
}

impl Session {
    pub fn new_with_cwd(
        title: Option<&str>,
        model: Option<&str>,
        cwd: impl Into<String>,
    ) -> Session {
        Session {
            id: uuid::Uuid::new_v4().to_string(),
            messages: Vec::<Message>::new(),
            created_at: Utc::now(),
            updated_at: Utc::now(),
            title: title.map(|s| s.to_string()),
            model: model.map(|s| s.to_string()),
            cwd: cwd.into(),
            todos: Vec::new(),
            usage: Usage::default(),
            summary: None,
            parent_id: None,
        }
    }
}
