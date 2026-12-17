/// Format an amount in cents as `dollars.cents` with two digits.
pub fn format_price(cents: i64) -> String {
    let sign = if cents < 0 { "-" } else { "" };
    let abs = cents.abs();
    format!("{sign}{}.{:02}", abs / 100, abs % 100)
}

pub fn parse_cents(text: &str) -> i64 {
    text.parse().unwrap_or(0)
}
