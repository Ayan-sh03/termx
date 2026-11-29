use std::fs;
use std::path::Path;

/// List a directory, directories suffixed with `/`. Errors yield an empty list
/// for backwards compatibility; use `list_dir_checked` for Result semantics.
pub fn list_dir(path: &str) -> Vec<String> {
    list_dir_checked(path).unwrap_or_default()
}

pub fn list_dir_checked(path: &str) -> Result<Vec<String>, String> {
    let path = if path.trim().is_empty() { "." } else { path };
    let mut entries: Vec<String> = Vec::new();
    let items = fs::read_dir(path).map_err(|e| format!("failed to read '{}': {}", path, e))?;
    for item in items {
        let item = match item {
            Ok(i) => i,
            Err(_) => continue,
        };
        let p = item.path();
        let name = item.file_name().to_string_lossy().to_string();
        let is_dir = item.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let is_link = Path::new(&p).is_symlink();
        let name = if is_dir {
            format!("{}/", name)
        } else if is_link {
            format!("{}@", name)
        } else {
            name
        };
        entries.push(name);
    }
    entries.sort();
    Ok(entries)
}
