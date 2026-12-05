//! A dash in this tree is the plain hyphen.
//!
//! The rule had held in prose and nowhere in a pipeline, which is why it drifted:
//! two repositories of fourteen checked it, and those two were the only two that
//! measured zero. This is the check for this one, over everything git tracks
//! rather than over the Rust sources, because the copy a reader sees is as often
//! a workflow, a chart or a line of documentation.
//!
//! The four code points are written as escapes on purpose. A guard naming the
//! character it forbids is a guard that fails on itself first, and the fix for
//! that failure is to weaken the guard.
//!
//! There is no exemption list, and the one case that would need one is dormant:
//! the copies of the design charter in this project carry no typographic dash
//! because the charter itself does not. The day it gains one, the exemption goes
//! here with the path and the reason, because a copy that corrects its source is
//! a copy that drifts.
//!
//! The same scan refuses a planning reference: a story, epic or wave number,
//! a requirement or acceptance-criterion identifier. Those belong in the pull
//! request; in a file they outlive the plan they named.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Dashes that are not the plain hyphen, with the name to print when one is found.
const FORBIDDEN_DASHES: &[(char, &str)] = &[
    ('\u{2012}', "figure dash"),
    ('\u{2013}', "en dash"),
    ('\u{2014}', "em dash"),
    ('\u{2015}', "horizontal bar"),
];

/// Files a scan may not read as text, by extension.
const BINARY_EXTENSIONS: &[&str] = &[
    "onnx", "png", "jpg", "jpeg", "gif", "ico", "pdf", "woff", "woff2", "ttf", "otf", "mp4",
    "webm", "wav", "zip", "gz", "tar", "bin", "mmdb",
];

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(1)
        .expect("this crate sits one level below the workspace root")
        .to_path_buf()
}

/// Every file git tracks, which is exactly the set that reaches a reader.
fn tracked_files(root: &Path) -> Vec<PathBuf> {
    let out = Command::new("git")
        .arg("ls-files")
        .arg("-z")
        .current_dir(root)
        .output()
        .expect("git ls-files runs at the workspace root");
    assert!(
        out.status.success(),
        "git ls-files failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout)
        .expect("git prints paths as UTF-8")
        .split('\0')
        .filter(|p| !p.is_empty())
        .map(|p| root.join(p))
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_none_or(|e| !BINARY_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
        })
        .collect()
}

#[test]
fn tracked_files_carry_no_typographic_dash() {
    let root = workspace_root();
    let files = tracked_files(&root);
    assert!(
        !files.is_empty(),
        "the scan found no tracked file at {}, so it was asserting nothing",
        root.display()
    );

    let mut offences: Vec<String> = Vec::new();
    for path in &files {
        let Ok(bytes) = std::fs::read(path) else {
            continue;
        };
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        for (number, line) in text.lines().enumerate() {
            for (dash, name) in FORBIDDEN_DASHES {
                if line.contains(*dash) {
                    offences.push(format!(
                        "{}:{}: {name}: {}",
                        path.strip_prefix(&root).unwrap_or(path).display(),
                        number + 1,
                        line.trim()
                    ));
                }
            }
        }
    }

    assert!(
        offences.is_empty(),
        "a dash in this tree is the plain hyphen, in code, comments, workflows, \
         documentation and user-facing copy alike:\n{}",
        offences.join("\n")
    );
}

/// Whether a byte belongs to a word.
fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Whether a word starts at `at`: the byte before it is not part of one.
fn starts_word(bytes: &[u8], at: usize) -> bool {
    at.checked_sub(1)
        .and_then(|before| bytes.get(before))
        .is_none_or(|b| !is_word_byte(*b))
}

/// Whether a word ends at `at`: the byte there is not part of one.
fn ends_word(bytes: &[u8], at: usize) -> bool {
    bytes.get(at).is_none_or(|b| !is_word_byte(*b))
}

/// How many ASCII digits run from `from`.
fn digits(bytes: &[u8], from: usize) -> usize {
    bytes.get(from..).map_or(0, |rest| {
        rest.iter().take_while(|b| b.is_ascii_digit()).count()
    })
}

/// The kind of planning reference a line names, if it names one: a tracker
/// item (a capital D, a number, a dot, a number), a requirement identifier
/// (FR or NFR and at most three digits, outside quotes, since a quoted value
/// or a long number starting the same way is a French VAT number), an
/// acceptance criterion (AC and a number), or a story, an epic or a wave
/// followed by its number in any case.
///
/// The patterns are spelled out in prose here and assembled at run time in
/// the tests below, so the guard never names what it forbids.
fn planning_reference(line: &str) -> Option<&'static str> {
    let bytes = line.as_bytes();
    let lower = line.to_ascii_lowercase();
    let lower = lower.as_bytes();
    for at in 0..bytes.len() {
        if !starts_word(bytes, at) {
            continue;
        }
        let rest = bytes.get(at..).unwrap_or_default();
        if rest.first() == Some(&b'D') {
            let major = digits(bytes, at + 1);
            if major > 0 && bytes.get(at + 1 + major) == Some(&b'.') {
                let minor = digits(bytes, at + 2 + major);
                if minor > 0 && ends_word(bytes, at + 2 + major + minor) {
                    return Some("tracker item");
                }
            }
        }
        let quoted = at
            .checked_sub(1)
            .and_then(|before| bytes.get(before))
            .is_some_and(|b| matches!(*b, b'"' | b'\'' | b'`'));
        let requirement = if rest.starts_with(b"NFR") {
            Some(at + 3)
        } else if rest.starts_with(b"FR") {
            Some(at + 2)
        } else {
            None
        };
        if let Some(number) = requirement.filter(|_| !quoted) {
            let count = digits(bytes, number);
            if (1..=3).contains(&count) && ends_word(bytes, number + count) {
                return Some("requirement identifier");
            }
        }
        if rest.starts_with(b"AC") {
            let after = bytes.get(at + 2..).unwrap_or_default();
            let number = if after.starts_with(b" #") {
                at + 4
            } else if matches!(after.first(), Some(&(b'-' | b' '))) {
                at + 3
            } else {
                at + 2
            };
            let count = digits(bytes, number);
            if count > 0 && ends_word(bytes, number + count) {
                return Some("acceptance criterion");
            }
        }
        let lowered = lower.get(at..).unwrap_or_default();
        for word in [&b"story"[..], &b"epic"[..], &b"wave"[..]] {
            if !lowered.starts_with(word) {
                continue;
            }
            let mut number = at + word.len();
            if matches!(lower.get(number), Some(&(b' ' | b'-'))) {
                number += 1;
            }
            if lower.get(number).is_some_and(u8::is_ascii_digit) {
                return Some("story, epic or wave");
            }
        }
    }
    None
}

#[test]
fn the_planning_reading_tells_a_reference_from_prose() {
    let tracker = format!("a hot-reload ({}{}.{}) re-uses it", 'D', 1, 8);
    assert_eq!(planning_reference(&tracker), Some("tracker item"));
    let requirement = format!("held to {}{}{} at all times", "NF", 'R', 9);
    assert_eq!(
        planning_reference(&requirement),
        Some("requirement identifier")
    );
    let functional = format!("/// the full alert ({}{}{})", 'F', 'R', 30);
    assert_eq!(
        planning_reference(&functional),
        Some("requirement identifier")
    );
    let criterion = format!("the SSE path - {}{} #{}", 'A', 'C', 6);
    assert_eq!(planning_reference(&criterion), Some("acceptance criterion"));
    let story = format!("lands with the {}tory {}.{}", 's', 34, 3);
    assert_eq!(planning_reference(&story), Some("story, epic or wave"));
    let epic = format!("{}pic-{} closed it", 'E', 12);
    assert_eq!(planning_reference(&epic), Some("story, epic or wave"));
    let glued = format!("see {}PIC{} for the rest", 'E', 7);
    assert_eq!(planning_reference(&glued), Some("story, epic or wave"));
    let wave = format!("the {}ave-{} attack suites", 'W', 2);
    assert_eq!(planning_reference(&wave), Some("story, epic or wave"));

    assert_eq!(planning_reference("d3.js renders the chart"), None);
    assert_eq!(
        planning_reference("an ED25519 key and an AES256 cipher"),
        None
    );
    assert_eq!(planning_reference("the story the trail tells"), None);
    assert_eq!(planning_reference("the history 3 entries back"), None);
    assert_eq!(planning_reference("FRANCE and FRA are not numbers"), None);
    assert_eq!(planning_reference("version 1.12 of the crate"), None);
    let vat = format!("for example {}{}{}", 'F', 'R', "12345678901");
    assert_eq!(planning_reference(&vat), None);
    let quoted = format!("parse(\"{}{}{}\")", 'F', 'R', 1);
    assert_eq!(planning_reference(&quoted), None);
}

#[test]
fn tracked_files_name_no_planning_reference() {
    let root = workspace_root();
    let files = tracked_files(&root);
    assert!(
        !files.is_empty(),
        "the scan found no tracked file at {}, so it was asserting nothing",
        root.display()
    );

    let mut offences: Vec<String> = Vec::new();
    for path in &files {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        for (number, line) in text.lines().enumerate() {
            if let Some(kind) = planning_reference(line) {
                offences.push(format!(
                    "{}:{}: {kind}: {}",
                    path.strip_prefix(&root).unwrap_or(path).display(),
                    number + 1,
                    line.trim()
                ));
            }
        }
    }

    assert!(
        offences.is_empty(),
        "a planning reference belongs in the pull request, never in the tree: \
         say what the code does instead:\n{}",
        offences.join("\n")
    );
}
