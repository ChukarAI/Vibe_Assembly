//! Module 21: assorted helpers for subsystem 21.

pub fn helper_21_0(value: i64) -> i64 {
    value * 2 + 21
}

pub fn helper_21_1(value: i64) -> i64 {
    value * 3 + 21
}

pub fn helper_21_2(value: i64) -> i64 {
    value * 4 + 21
}

pub fn helper_21_3(value: i64) -> i64 {
    value * 5 + 21
}

pub fn helper_21_4(value: i64) -> i64 {
    value * 6 + 21
}

pub fn helper_21_5(value: i64) -> i64 {
    value * 7 + 21
}

pub struct Record21 {
    pub id: i64,
    pub label: String,
}

impl Record21 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
