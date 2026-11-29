use std::fs::{File, metadata};
use std::io::{BufRead, BufReader};

const MAX_FILE_SIZE: u64 = 10 * 1024 * 1024; // 10MB
const DEFAULT_MAX_LINES: usize = 2000;

/// Read a file (with line numbers) or list a directory.
pub fn read_file(
    path: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> Result<String, String> {
    if path.trim().is_empty() {
        return Err("path is required".to_string());
    }
    let meta = metadata(path).map_err(|e| format!("failed to stat '{}': {}", path, e))?;
    if meta.is_dir() {
        let entries = crate::tools::list_dir(path);
        if entries.is_empty() {
            return Ok(format!("Directory {} is empty", path));
        }
        return Ok(format!(
            "Directory {} ({} entries):\n{}",
            path,
            entries.len(),
            entries.join("\n")
        ));
    }
    if !meta.is_file() {
        return Err(format!("'{}' is not a regular file", path));
    }
    if meta.len() > MAX_FILE_SIZE {
        return Err(format!(
            "file is too large: {} bytes (max {} bytes)",
            meta.len(),
            MAX_FILE_SIZE
        ));
    }

    let start = start_line.unwrap_or(1).max(1);
    let end = end_line
        .unwrap_or_else(|| start.saturating_add(DEFAULT_MAX_LINES - 1))
        .max(start);

    let file = File::open(path).map_err(|e| format!("failed to open '{}': {}", path, e))?;
    let reader = BufReader::new(file);

    let mut lines = Vec::new();
    let mut line_num = 1usize;
    let mut more = false;

    for line in reader.lines() {
        if line_num > end {
            more = true;
            break;
        }
        let line = line.map_err(|_| {
            format!(
                "'{}' contains binary or invalid UTF-8 data; use bash (e.g. `file`, `xxd`) instead",
                path
            )
        })?;
        if line_num >= start {
            lines.push(format!("{}: {}", line_num, line));
        }
        line_num += 1;
    }

    if lines.is_empty() {
        return Ok(format!(
            "No lines in range {}-{} of {} (file has {} lines)",
            start,
            end,
            path,
            line_num.saturating_sub(1)
        ));
    }

    let mut out = lines.join("\n");
    if more && end_line.is_none() {
        out.push_str(&format!(
            "\n… more lines follow (showing {}-{}); use start_line/end_line to page",
            start, end
        ));
    }
    Ok(out)
}
