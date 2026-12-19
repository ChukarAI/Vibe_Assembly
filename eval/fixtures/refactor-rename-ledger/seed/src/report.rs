use crate::ledger::Ledger;

pub fn summary(ledger: &Ledger) -> String {
    format!("entries: {} total: {}", ledger.entries.len(), ledger.total())
}
