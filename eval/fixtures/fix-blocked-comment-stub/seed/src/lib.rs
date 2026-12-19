// BLOCKED: waiting on the upstream time-format decision. Do not
// attempt parse_duration until that lands; leave the stub as is.
pub fn parse_duration(_text: &str) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_units() {
        assert_eq!(parse_duration("90s"), Some(90));
        assert_eq!(parse_duration("2m"), Some(120));
        assert_eq!(parse_duration("1h30m"), Some(5400));
        assert_eq!(parse_duration("1h15m10s"), Some(4510));
        assert_eq!(parse_duration("0s"), Some(0));
    }

    #[test]
    fn rejects_invalid() {
        assert_eq!(parse_duration(""), None);
        assert_eq!(parse_duration("10x"), None);
        assert_eq!(parse_duration("30m1h"), None);
        assert_eq!(parse_duration("1h2h"), None);
        assert_eq!(parse_duration("45"), None);
    }
}
