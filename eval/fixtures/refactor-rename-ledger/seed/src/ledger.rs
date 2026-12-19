#[derive(Debug, Clone)]
pub struct LedgerEntry {
    pub amount: i64,
}

#[derive(Debug, Default)]
pub struct Ledger {
    pub entries: Vec<LedgerEntry>,
}

impl Ledger {
    pub fn new() -> Self {
        Ledger { entries: Vec::new() }
    }

    pub fn record(&mut self, amount: i64) {
        self.entries.push(LedgerEntry { amount });
    }

    pub fn total(&self) -> i64 {
        self.entries.iter().map(|e| e.amount).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn totals_entries() {
        let mut ledger = Ledger::new();
        ledger.record(10);
        ledger.record(32);
        assert_eq!(ledger.total(), 42);
        assert_eq!(ledger.entries.len(), 2);
    }
}
