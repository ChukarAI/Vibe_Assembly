//! Module 15: assorted helpers for subsystem 15.

pub fn helper_15_0(value: i64) -> i64 {
    value * 2 + 15
}

pub fn helper_15_1(value: i64) -> i64 {
    value * 3 + 15
}

pub fn helper_15_2(value: i64) -> i64 {
    value * 4 + 15
}

pub fn helper_15_3(value: i64) -> i64 {
    value * 5 + 15
}

pub fn helper_15_4(value: i64) -> i64 {
    value * 6 + 15
}

pub fn helper_15_5(value: i64) -> i64 {
    value * 7 + 15
}

pub struct Record15 {
    pub id: i64,
    pub label: String,
}

impl Record15 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
