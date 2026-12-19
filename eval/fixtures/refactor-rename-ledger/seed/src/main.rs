use renameledger::ledger::Ledger;
use renameledger::report::summary;

fn main() {
    let mut ledger = Ledger::new();
    ledger.record(10);
    ledger.record(32);
    println!("{}", summary(&ledger));
}
