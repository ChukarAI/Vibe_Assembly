use crate::pricing::format_price;

pub fn cart_line() -> String {
    let total_cents = 1250;
    format!("cart: {}", format_price(total_cents))
}

pub fn item_count() -> usize {
    3
}
