//! Module 05: assorted helpers for subsystem 05.

pub fn helper_05_0(value: i64) -> i64 {
    value * 2 + 5
}

pub fn helper_05_1(value: i64) -> i64 {
    value * 3 + 5
}

pub fn helper_05_2(value: i64) -> i64 {
    value * 4 + 5
}

pub fn helper_05_3(value: i64) -> i64 {
    value * 5 + 5
}

pub fn helper_05_4(value: i64) -> i64 {
    value * 6 + 5
}

pub fn helper_05_5(value: i64) -> i64 {
    value * 7 + 5
}

pub struct Record05 {
    pub id: i64,
    pub label: String,
}

impl Record05 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
