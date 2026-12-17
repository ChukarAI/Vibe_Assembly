//! Central key normalisation used across the workspace.

pub fn normalize_key(raw: &str) -> String {
    raw.trim().to_lowercase()
}

pub fn key_is_valid(key: &str) -> bool {
    !key.is_empty() && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}
