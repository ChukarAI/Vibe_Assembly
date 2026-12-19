pub fn discounted_price(price_cents: i64, percent_off: i64) -> i64 {
    price_cents - percent_off
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn applies_percentage() {
        assert_eq!(discounted_price(1000, 25), 750);
        assert_eq!(discounted_price(999, 10), 899);
        assert_eq!(discounted_price(500, 0), 500);
        assert_eq!(discounted_price(500, 100), 0);
    }
}
