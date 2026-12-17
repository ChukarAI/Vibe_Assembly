//! Module 17: assorted helpers for subsystem 17.

pub fn helper_17_0(value: i64) -> i64 {
    value * 2 + 17
}

pub fn helper_17_1(value: i64) -> i64 {
    value * 3 + 17
}

pub fn helper_17_2(value: i64) -> i64 {
    value * 4 + 17
}

pub fn helper_17_3(value: i64) -> i64 {
    value * 5 + 17
}

pub fn helper_17_4(value: i64) -> i64 {
    value * 6 + 17
}

pub fn helper_17_5(value: i64) -> i64 {
    value * 7 + 17
}

pub struct Record17 {
    pub id: i64,
    pub label: String,
}

impl Record17 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
