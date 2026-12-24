use std::fs::{File, metadata};
use std::io::{BufRead, BufReader};
use std::time::UNIX_EPOCH;

const MAX_FILE_SIZE: u64 = 10 * 1024 * 1024;
const DEFAULT_MAX_LINES: usize = 2000;

/// Lightweight file freshness stamp for stale-file detection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileStamp {
    pub len: u64,
    pub modified_nanos: Option<u128>,
}

/// Return the current byte length and modification timestamp for `path`.
pub fn file_stamp(path: &str) -> Option<FileStamp> {
    let meta = metadata(path).ok()?;
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok());
    Some(FileStamp {
        len: meta.len(),
        modified_nanos: mtime.map(|d| d.as_nanos()),
    })
}

/// Read a file (with line numbers) or list a directory.
pub fn read_file(
    path: &str,
    start_line: Option<usize>,
    end_line: Option<usize>,
) -> Result<String, String> {
    if path.trim().is_empty() {
        return Err("path is required".into());
    }
    let meta = metadata(path).map_err(|e| format!("failed to stat '{path}': {e}"))?;
    if meta.is_dir() {
        let e = crate::tools::list_dir(path);
        return Ok(if e.is_empty() {
            format!("Directory {path} is empty")
        } else {
            format!("Directory {path} ({} entries):\n{}", e.len(), e.join("\n"))
        });
    }
    if !meta.is_file() {
        return Err(format!("'{path}' is not a regular file"));
    }
    if meta.len() > MAX_FILE_SIZE {
        return Err(format!(
            "file is too large: {} bytes (max {MAX_FILE_SIZE} bytes)",
            meta.len()
        ));
    }
    let start = start_line.unwrap_or(1).max(1);
    let end = end_line
        .unwrap_or_else(|| start.saturating_add(DEFAULT_MAX_LINES - 1))
        .max(start);
    let f = File::open(path).map_err(|e| format!("failed to open '{path}': {e}"))?;
    let (mut lines, mut line_num, mut more) = (Vec::new(), 1usize, false);
    for line in BufReader::new(f).lines() {
        if line_num > end {
            more = true;
            break;
        }
        let bin = format!(
            "'{path}' contains binary or invalid UTF-8 data; \
             use bash (e.g. `file`, `xxd`) instead"
        );
        let line = line.map_err(|_| bin)?;
        if line_num >= start {
            lines.push(format!("{line_num}: {line}"));
        }
        line_num += 1;
    }
    if lines.is_empty() {
        let total = line_num.saturating_sub(1);
        return Ok(format!(
            "No lines in range {start}-{end} of {path} (file has {total} lines)"
        ));
    }
    let mut out = lines.join("\n");
    if more && end_line.is_none() {
        let hint = "use start_line/end_line to page";
        out.push_str(&format!(
            "\n… more lines follow (showing {start}-{end}); {hint}"
        ));
    }
    Ok(out)
}
