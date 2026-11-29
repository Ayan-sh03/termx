use std::fs;

/// Replace an exact string once. Fails when the text is missing or ambiguous.
#[allow(dead_code)]
pub fn edit_file(path: &str, old_str: &str, new_str: &str) -> Result<String, String> {
    edit_file_with(path, old_str, new_str, false)
}

/// Replace an exact string in a file.
///
/// * missing text is an error (with a hint)
/// * multiple matches are an error unless `replace_all` is set
pub fn edit_file_with(
    path: &str,
    old_str: &str,
    new_str: &str,
    replace_all: bool,
) -> Result<String, String> {
    if path.trim().is_empty() {
        return Err("path is required".to_string());
    }
    if old_str.is_empty() {
        return Err("old_str must not be empty".to_string());
    }
    let content =
        fs::read_to_string(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;

    let count = content.matches(old_str).count();
    if count == 0 {
        return Err(format!(
            "old_str was not found in '{}'. Read the file and copy the exact text, including whitespace.",
            path
        ));
    }
    if count > 1 && !replace_all {
        return Err(format!(
            "old_str appears {} times in '{}'. Include more surrounding context or set replace_all=true.",
            count, path
        ));
    }

    let updated = if replace_all {
        content.replace(old_str, new_str)
    } else {
        content.replacen(old_str, new_str, 1)
    };
    fs::write(path, updated).map_err(|e| format!("failed to write '{}': {}", path, e))?;

    Ok(format!(
        "Edited {} ({} replacement{})",
        path,
        if replace_all { count } else { 1 },
        if replace_all && count != 1 { "s" } else { "" }
    ))
}
