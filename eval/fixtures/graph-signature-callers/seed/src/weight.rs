pub fn format_weight(grams: i64) -> String {
    format!("{}.{:03} kg", grams / 1000, grams % 1000)
}
