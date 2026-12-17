pub fn apply_discount(cents: i64, percent: i64) -> i64 {
    cents - cents * percent / 100
}
