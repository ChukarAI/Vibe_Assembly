use crate::pricing::format_price;

pub fn invoice_line() -> String {
    let due_cents = 3000;
    format!("invoice: {}", format_price(due_cents))
}

pub fn invoice_number() -> u32 {
    1042
}
