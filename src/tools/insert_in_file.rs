use std::fs;

/// Insert content before or after a unique anchor string.
pub fn insert_in_file(
    path: &str,
    anchor: &str,
    content: &str,
    position: &str,
) -> Result<String, String> {
    if path.trim().is_empty() {
        return Err("path is required".to_string());
    }
    if anchor.is_empty() {
        return Err("anchor must not be empty".to_string());
    }
    let file_content =
        fs::read_to_string(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;

    let count = file_content.matches(anchor).count();
    if count == 0 {
        return Err(format!("anchor '{}' not found in '{}'", anchor, path));
    }
    if count > 1 {
        return Err(format!(
            "anchor '{}' appears {} times in '{}'; use a more specific anchor",
            anchor, count, path
        ));
    }

    let insertion = match position {
        "before" => format!("{}\n{}", content.trim_end_matches('\n'), anchor),
        "after" => format!("{}\n{}", anchor, content.trim_start_matches('\n')),
        _ => return Err("position must be 'before' or 'after'".to_string()),
    };
    let new_content = file_content.replacen(anchor, &insertion, 1);
    fs::write(path, new_content).map_err(|e| format!("failed to write '{}': {}", path, e))?;
    Ok(format!(
        "Inserted content {} '{}' in {}",
        position, anchor, path
    ))
}
