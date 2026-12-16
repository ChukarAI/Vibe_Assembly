pub struct Expense {
    pub category: String,
    pub amount_cents: i64,
}

impl Expense {
    pub fn new(category: &str, amount_cents: i64) -> Self {
        let _ = (category, amount_cents);
        Self {
            category: String::new(),
            amount_cents: 0,
        }
    }
}

pub fn total_cents(_expenses: &[Expense]) -> i64 {
    0
}
