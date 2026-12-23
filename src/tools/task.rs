use serde_json::Value;

use crate::agent::{Agent, AgentOptions, noop_sink};
use crate::config::{Config, load_instructions};
use crate::custom_agents;
use crate::permissions::PermissionMode;

use crate::session::Session;
use crate::tool_registry::ToolRegistry;
use crate::tools::{ToolContext, ToolOutcome};
use crate::types::Message;

pub const MAX_DEPTH: usize = 2;

/// Run an isolated subagent with its own context and return its final report.
pub async fn run(args: &Value, ctx: &ToolContext) -> ToolOutcome {
    if ctx.depth >= MAX_DEPTH {
        return ToolOutcome::error(format!(
            "subagent nesting limit reached (max depth {})",
            MAX_DEPTH
        ));
    }
    let description = args
        .get("description")
        .and_then(|v| v.as_str())
        .unwrap_or("subagent task");
    let prompt = args.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let kind = args
        .get("subagent_type")
        .or_else(|| args.get("agent"))
        .and_then(|v| v.as_str())
        .unwrap_or("general");
    let isolation = args
        .get("isolation")
        .and_then(|v| v.as_str())
        .unwrap_or("none");
    if prompt.trim().is_empty() {
        return ToolOutcome::error("task requires a prompt");
    }
    let (kind, custom) = match kind {
        "general" | "explore" | "plan" => (kind.to_string(), None),
        other => match custom_agents::load(&ctx.project_root, other) {
            Ok(agent) => (agent.name.clone(), Some(agent)),
            Err(err) => return ToolOutcome::error(err),
        },
    };
    let llm = custom
        .as_ref()
        .and_then(|agent| agent.profile.as_deref().or(agent.model.as_deref()))
        .and_then(|profile| ctx.role_llms.get(profile).cloned())
        .or_else(|| ctx.role_llms.get(&kind).cloned())
        .or_else(|| ctx.llm.clone());
    let Some(llm) = llm else {
        return ToolOutcome::error("subagent support is not available in this session");
    };
    let worktree = if isolation == "worktree" {
        match crate::worktree::Worktree::create(&ctx.project_root, description) {
            Ok(wt) => Some(wt),
            Err(err) => return ToolOutcome::error(err),
        }
    } else {
        None
    };

    let permission = custom.as_ref().and_then(|agent| agent.permission);
    let allow_writes = if custom.is_some() {
        permission == Some(PermissionMode::Allow) && ctx.permissions.mode == PermissionMode::Allow
    } else {
        match permission {
            Some(PermissionMode::Allow) => true,
            Some(_) => false,
            None => kind == "general",
        }
    };
    let mut disabled_tools = ctx.disabled_tools.clone();
    if let Some(tools) = custom.as_ref().and_then(|agent| agent.tools.as_ref()) {
        for name in ToolRegistry::new().tool_names() {
            if !tools.contains(&name) && !disabled_tools.contains(&name) {
                disabled_tools.push(name);
            }
        }
    }
    let readonly = matches!(
        permission,
        Some(PermissionMode::ReadOnly | PermissionMode::Ask | PermissionMode::Deny)
    );
    let effective_cwd = worktree
        .as_ref()
        .map(|wt| wt.path.clone())
        .unwrap_or_else(|| ctx.cwd.clone());
    let options = AgentOptions {
        max_steps: ctx.max_steps.clamp(5, 30),
        permissions: ctx.permissions.subagent(allow_writes),
        step_timeout: ctx.step_timeout,
        observation_clip: ctx.observation_clip,
        plan_mode: kind == "plan" || ctx.plan_mode || readonly,
        auto_compact: true,
        compact_threshold_chars: ctx.compact_threshold_chars,
        compact_keep_messages: 8,
        depth: ctx.depth + 1,
        stream: true,
        save_sessions: ctx.save_sessions,
        disabled_tools,
        denied_commands: ctx.denied_commands.clone(),
        compact_threshold_tokens: None,
        include_legacy_tools: false,
        hooks: Default::default(),
        role_llms: ctx.role_llms.clone(),
        stream_bash: false,
        cwd: Some(effective_cwd.clone()),
    };
    let label = format!("{}:{}", kind, description);
    let child_sink: crate::agent::EventSink = match &ctx.sink {
        Some(parent) => {
            let parent = parent.clone();
            let label = label.clone();
            std::sync::Arc::new(move |event: crate::agent::AgentEvent| match event {
                crate::agent::AgentEvent::ToolStart { name, args } => {
                    let summary = crate::ui::args_summary(&name, &args);
                    let detail = if summary.is_empty() {
                        name
                    } else {
                        format!("{} {}", name, summary)
                    };
                    (parent)(crate::agent::AgentEvent::SubagentEvent {
                        label: label.clone(),
                        detail,
                    });
                }
                crate::agent::AgentEvent::Info(msg) => {
                    (parent)(crate::agent::AgentEvent::SubagentEvent {
                        label: label.clone(),
                        detail: msg,
                    });
                }
                _ => {}
            })
        }
        None => noop_sink(),
    };
    let mut agent = Agent::from_shared(llm, ToolRegistry::new(), options)
        .with_sink(child_sink)
        .with_mcp(ctx.mcp.clone())
        .with_lsp(ctx.lsp.clone());
    if let Some(snapshots) = &ctx.snapshots {
        agent = agent.with_snapshots(snapshots.clone());
    }

    let mut system = custom
        .as_ref()
        .map(|agent| agent.system_prompt.clone())
        .unwrap_or_else(|| subagent_prompt(&kind));
    let mut task_prompt = prompt.to_string();
    if let Some(wt) = &worktree {
        let wt_note = format!(
            "You are operating inside an isolated git worktree at '{}' (branch '{}'). Keep all file reads and edits inside this directory.",
            wt.path.display(),
            wt.branch
        );
        system.push_str(&format!("\n\n# Isolated worktree\n\n{}\n", wt_note));
        task_prompt = format!("[Worktree: {}]\n\n{}", wt.path.display(), task_prompt);
    }
    if let Ok(files) = load_instructions(&Config::default(), &ctx.project_root)
        && !files.is_empty()
    {
        system.push_str("\n\n# Project instructions\n");
        for (path, content) in files {
            system.push_str(&format!("\n## {}\n\n{}\n", path.display(), content.trim()));
        }
    }

    let cwd = effective_cwd.display().to_string();
    let session_model = custom
        .as_ref()
        .and_then(|agent| agent.model.as_deref())
        .unwrap_or(&ctx.model);
    let mut session = Session::new_with_cwd(Some(description), Some(session_model), cwd);
    session.parent_id = Some(ctx.session_id.clone());
    session.add_message(Message::system(system));

    let result = Box::pin(agent.run_agent_loop(task_prompt, &mut session)).await;
    if ctx.save_sessions {
        let _ = session.save_session();
    }

    let wt_suffix = match worktree {
        Some(wt) if wt.has_changes() => format!(
            "\n\nWorktree preserved: {} (branch: {})\n{}",
            wt.path.display(),
            wt.branch,
            wt.diff_summary()
        ),
        Some(wt) => {
            let _ = wt.cleanup(true);
            String::new()
        }
        None => String::new(),
    };

    match result {
        Ok(text) => {
            let text = if text.trim().is_empty() {
                "(subagent returned no text)".to_string()
            } else {
                text.trim().to_string()
            };
            ToolOutcome::ok(format!(
                "Subagent '{}' [{}] finished ({} messages, {} tokens).\n\n{}{}",
                description,
                kind,
                session.messages.len(),
                session.usage.total_tokens,
                text,
                wt_suffix
            ))
        }
        Err(err) => ToolOutcome::error(format!(
            "Subagent '{}' failed: {}{}",
            description, err, wt_suffix
        )),
    }
}

fn subagent_prompt(kind: &str) -> String {
    match kind {
        "explore" => {
            "You are an exploration subagent. You are READ-ONLY: you may read files, search, list \
             directories and fetch URLs, but you must not modify anything. Investigate the \
             question thoroughly, cite concrete file paths and line numbers, and finish with a \
             concise report. You cannot ask the user questions."
                .to_string()
        }
        "plan" => "You are a planning subagent. You are READ-ONLY. Investigate the codebase, then \
             produce a concrete implementation plan: ordered steps, files to change, risks, and \
             verification commands. Do not modify files. Finish with the plan only."
            .to_string(),
        _ => "You are a focused implementation subagent. Complete the assigned task using the \
             available tools. Work autonomously, verify your changes, and finish with a short \
             report of what you changed and any remaining issues. You cannot ask the user \
             questions; make reasonable decisions and state assumptions."
            .to_string(),
    }
}
