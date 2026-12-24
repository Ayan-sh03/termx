use std::fs;

use tempfile::TempDir;

use crate::tools::*;

#[test]
fn file_and_shell_tools_smoke() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("sample file.txt");
    let p = path.to_str().unwrap();
    assert!(write_file(p, "Line 1\nAnchor\nLine 3").is_ok());
    assert_eq!(
        read_file(p, Some(1), Some(2)).unwrap(),
        "1: Line 1\n2: Anchor"
    );
    assert!(edit_file(p, "Anchor", "Edited").is_ok());
    assert!(insert_in_file(p, "Edited", "Added", "after").is_ok());
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains("Edited") && text.contains("Added"));
    assert!(insert_in_file(p, "missing", "x", "before").is_err());
    assert!(read_file("/nonexistent/file.txt", None, None).is_err());
    assert!(write_file("", "x").is_err());
    assert!(!list_dir(".").is_empty());
    let hits = search_in_files("Edited", dir.path().to_str().unwrap(), Some(true)).unwrap();
    assert!(hits.contains("sample file.txt"));
    assert!(run_shell("echo ok").unwrap().contains("ok"));
    assert!(requires_approval("write_file") && !requires_approval("read_file"));
}
