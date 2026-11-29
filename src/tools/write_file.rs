use std::fs;
use std::path::Path;

/// Write a file, creating parent directories when needed.
pub fn write_file(path: &str, content: &str) -> Result<String, String> {
    if path.trim().is_empty() {
        return Err("path is required".to_string());
    }
    if let Some(parent) = Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create {}: {}", parent.display(), e))?;
    }
    fs::write(path, content).map_err(|e| format!("failed to write '{}': {}", path, e))?;
    let lines = content.lines().count();
    Ok(format!(
        "Wrote {} ({} line{}, {} bytes)",
        path,
        lines,
        if lines == 1 { "" } else { "s" },
        content.len()
    ))
}
