use crate::pricing::format_price;

pub fn receipt_line() -> String {
    let paid_cents = 4250;
    format!("receipt: {}", format_price(paid_cents))
}

pub fn receipt_code() -> &'static str {
    "R-9"
}
