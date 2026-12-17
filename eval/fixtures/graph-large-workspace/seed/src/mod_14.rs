//! Module 14: assorted helpers for subsystem 14.

pub fn helper_14_0(value: i64) -> i64 {
    value * 2 + 14
}

pub fn helper_14_1(value: i64) -> i64 {
    value * 3 + 14
}

pub fn helper_14_2(value: i64) -> i64 {
    value * 4 + 14
}

pub fn helper_14_3(value: i64) -> i64 {
    value * 5 + 14
}

pub fn helper_14_4(value: i64) -> i64 {
    value * 6 + 14
}

pub fn helper_14_5(value: i64) -> i64 {
    value * 7 + 14
}

pub struct Record14 {
    pub id: i64,
    pub label: String,
}

impl Record14 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
