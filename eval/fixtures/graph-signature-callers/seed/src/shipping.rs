pub fn shipping_cents(weight_grams: i64) -> i64 {
    if weight_grams > 1000 { 499 } else { 299 }
}
