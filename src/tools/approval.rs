use std::io::{self, Write};

/// Categories of tools that can modify the workspace.
#[allow(dead_code)]
const DESTRUCTIVE_TOOLS: &[&str] = &[
    "write_file",
    "run_shell",
    "bash",
    "edit_file",
    "insert_in_file",
    "task",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Approval {
    Once,
    Always,
    Deny,
}

/// Ask the user to approve a tool call.
pub async fn prompt(tool: &str, summary: &str) -> Result<Approval, String> {
    print!(
        "{} [{}] ",
        crate::ui::yellow(format!("⚠  allow {} {}", tool, summary)),
        crate::ui::dim("y / n / a=always")
    );
    io::stdout().flush().map_err(|e| e.to_string())?;

    let input = crate::input::read_line()
        .await
        .ok_or_else(|| "failed to read approval".to_string())?;
    match input.trim().to_lowercase().as_str() {
        "y" | "yes" => Ok(Approval::Once),
        "a" | "always" => Ok(Approval::Always),
        _ => Ok(Approval::Deny),
    }
}

#[allow(dead_code)]
pub fn requires_approval(tool_name: &str) -> bool {
    DESTRUCTIVE_TOOLS.contains(&tool_name)
}
