use expensereport::model::Expense;
use expensereport::report::format_report;

fn main() {
    let expenses = vec![
        Expense::new("food", 1250),
        Expense::new("travel", 3000),
    ];
    print!("{}", format_report(&expenses));
}
