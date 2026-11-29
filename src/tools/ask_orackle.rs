use std::env;
use std::sync::Arc;

use crate::agent::LlmClientTrait;
use crate::llm_client::LlmClient;
use crate::types::Message;

/// Ask a read-only expert model for a second opinion. Uses the session's
/// provider when available so config-only base URLs work too.
pub async fn ask_orackle(
    query: &str,
    model: Option<&str>,
    client: Option<Arc<dyn LlmClientTrait + Send + Sync>>,
) -> Result<String, String> {
    if query.trim().is_empty() {
        return Err("query is required".to_string());
    }
    let system = Message::system(
        "You are Orackle, a read-only expert coding agent. Analyse the problem, identify the \
         root cause, propose concrete alternatives, and call out pitfalls. You cannot read files \
         or run commands; rely on the context you are given. Be concise and actionable.",
    );
    let user = Message::user(format!(
        "The main coding agent is stuck and needs strategic guidance:\n\n{}",
        query
    ));

    let messages = [system, user];
    let response = if let Some(client) = client {
        client
            .chat_once_no_stream(&messages)
            .await
            .map_err(|e| format!("Orackle request failed: {}", e))?
    } else {
        let base_url =
            env::var("OPENAI_BASE_URL").map_err(|_| "OPENAI_BASE_URL is not set".to_string())?;
        let api_key =
            env::var("OPENAI_API_KEY").map_err(|_| "OPENAI_API_KEY is not set".to_string())?;
        let model = model
            .map(|m| m.to_string())
            .or_else(|| env::var("OPENAI_MODEL").ok())
            .unwrap_or_else(|| "glm-4.6".to_string());
        let llm = LlmClient::new(base_url, api_key, model)
            .map_err(|e| format!("failed to create LLM client: {}", e))?;
        llm.chat_plain(&messages)
            .await
            .map_err(|e| format!("Orackle request failed: {}", e))?
    };
    match response.content {
        Some(text) if !text.trim().is_empty() => Ok(text.trim().to_string()),
        _ => Ok("Orackle returned no insights.".to_string()),
    }
}
