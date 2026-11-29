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

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Message {
    pub role: String, // "user" | "assistant" | "tool" | "system"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    #[allow(dead_code)]
    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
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
