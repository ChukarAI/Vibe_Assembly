pub fn reverse_text(text: &str) -> String {
    text.bytes().rev().map(|b| b as char).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reverses_chars() {
        assert_eq!(reverse_text("hello"), "olleh");
        assert_eq!(reverse_text("héllo"), "olléh");
        assert_eq!(reverse_text("a🦀b"), "b🦀a");
        assert_eq!(reverse_text(""), "");
    }
}
