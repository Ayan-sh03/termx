use serde_json::Value;

use crate::agent::{Agent, AgentEvent, AgentOptions, EventSink, noop_sink};
use crate::config::{Config, load_instructions};
use crate::custom_agents;
use crate::permissions::PermissionMode;
use crate::session::Session;
use crate::tool_registry::ToolRegistry;
use crate::tools::{ToolContext, ToolOutcome, opt_str, str_arg, str_or};
use crate::types::Message;

pub const MAX_DEPTH: usize = 2;

/// Run an isolated subagent with its own context and return its final report.
pub async fn run(args: &Value, ctx: &ToolContext) -> ToolOutcome {
    if ctx.depth >= MAX_DEPTH {
        return ToolOutcome::error(format!(
            "subagent nesting limit reached (max depth {MAX_DEPTH})"
        ));
    }
    let description = str_or(args, "description", "subagent task");
    let prompt = str_arg(args, "prompt");
    if prompt.trim().is_empty() {
        return ToolOutcome::error("task requires a prompt");
    }
    let kind = opt_str(args, "subagent_type")
        .or_else(|| opt_str(args, "agent"))
        .unwrap_or("general");
    let (kind, custom) = match kind {
        "general" | "explore" | "plan" => (kind.to_string(), None),
        other => match custom_agents::load(&ctx.project_root, other) {
            Ok(agent) => (agent.name.clone(), Some(agent)),
            Err(err) => return ToolOutcome::error(err),
        },
    };
    let llm = custom
        .as_ref()
        .and_then(|a| a.profile.as_deref().or(a.model.as_deref()))
        .and_then(|p| ctx.role_llms.get(p).cloned())
        .or_else(|| ctx.role_llms.get(&kind).cloned())
        .or_else(|| ctx.llm.clone());
    let Some(llm) = llm else {
        return ToolOutcome::error("subagent support is not available in this session");
    };
    let worktree = if str_or(args, "isolation", "none") == "worktree" {
        match crate::worktree::Worktree::create(&ctx.project_root, description) {
            Ok(wt) => Some(wt),
            Err(err) => return ToolOutcome::error(err),
        }
    } else {
        None
    };
    let permission = custom.as_ref().and_then(|a| a.permission);
    let allow_writes = if custom.is_some() {
        permission == Some(PermissionMode::Allow) && ctx.permissions.mode == PermissionMode::Allow
    } else {
        permission.map_or(kind == "general", |p| p == PermissionMode::Allow)
    };
    let mut disabled_tools = ctx.disabled_tools.clone();
    if let Some(tools) = custom.as_ref().and_then(|a| a.tools.as_ref()) {
        for n in ToolRegistry::new().tool_names() {
            if !tools.contains(&n) && !disabled_tools.contains(&n) {
                disabled_tools.push(n);
            }
        }
    }
    let readonly = matches!(
        permission,
        Some(PermissionMode::ReadOnly | PermissionMode::Ask | PermissionMode::Deny)
    );
    let effective_cwd = worktree
        .as_ref()
        .map_or_else(|| ctx.cwd.clone(), |wt| wt.path.clone());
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
    let label = format!("{kind}:{description}");
    let child_sink: EventSink = match &ctx.sink {
        Some(parent) => {
            let (parent, label) = (parent.clone(), label.clone());
            std::sync::Arc::new(move |ev| match ev {
                AgentEvent::ToolStart { name, args } => {
                    let s = crate::ui::args_summary(&name, &args);
                    let detail = if s.is_empty() {
                        name
                    } else {
                        format!("{name} {s}")
                    };
                    parent(AgentEvent::SubagentEvent {
                        label: label.clone(),
                        detail,
                    });
                }
                AgentEvent::Info(detail) => parent(AgentEvent::SubagentEvent {
                    label: label.clone(),
                    detail,
                }),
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
        .map_or_else(|| subagent_prompt(&kind), |a| a.system_prompt.clone());
    let mut task_prompt = prompt.to_string();
    if let Some(wt) = &worktree {
        system.push_str(&format!(
            "\n\n# Isolated worktree\n\nYou are operating inside an isolated git worktree at '{}' (branch '{}'). Keep all file reads and edits inside this directory.\n",
            wt.path.display(), wt.branch
        ));
        task_prompt = format!("[Worktree: {}]\n\n{task_prompt}", wt.path.display());
    }
    if let Ok(files) = load_instructions(&Config::default(), &ctx.project_root)
        && !files.is_empty()
    {
        system.push_str("\n\n# Project instructions\n");
        for (path, content) in files {
            system.push_str(&format!("\n## {}\n\n{}\n", path.display(), content.trim()));
        }
    }
    let model = custom
        .as_ref()
        .and_then(|a| a.model.as_deref())
        .unwrap_or(&ctx.model);
    let mut session = Session::new_with_cwd(
        Some(description),
        Some(model),
        effective_cwd.display().to_string(),
    );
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
            let body = if text.trim().is_empty() {
                "(subagent returned no text)"
            } else {
                text.trim()
            };
            ToolOutcome::ok(format!(
                "Subagent '{description}' [{kind}] finished ({} messages, {} tokens).\n\n{body}{wt_suffix}",
                session.messages.len(),
                session.usage.total_tokens
            ))
        }
        Err(err) => {
            ToolOutcome::error(format!("Subagent '{description}' failed: {err}{wt_suffix}"))
        }
    }
}

fn subagent_prompt(kind: &str) -> String {
    match kind {
        "explore" => "You are an exploration subagent. You are READ-ONLY: you may read files, search, list directories and fetch URLs, but you must not modify anything. Investigate the question thoroughly, cite concrete file paths and line numbers, and finish with a concise report. You cannot ask the user questions.",
        "plan" => "You are a planning subagent. You are READ-ONLY. Investigate the codebase, then produce a concrete implementation plan: ordered steps, files to change, risks, and verification commands. Do not modify files. Finish with the plan only.",
        _ => "You are a focused implementation subagent. Complete the assigned task using the available tools. Work autonomously, verify your changes, and finish with a short report of what you changed and any remaining issues. You cannot ask the user questions; make reasonable decisions and state assumptions.",
    }.to_string()
}
