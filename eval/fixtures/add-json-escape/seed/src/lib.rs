pub fn identity(text: &str) -> String {
    text.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_works() {
        assert_eq!(identity("plain"), "plain");
    }
}
