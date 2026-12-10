//! Helpers shared by every deerpunk-gold crate (no format code).

/// JSON-escape a string for an inline props JSON value.
pub fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}
