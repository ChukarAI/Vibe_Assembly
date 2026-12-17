//! Module 13: assorted helpers for subsystem 13.

pub fn helper_13_0(value: i64) -> i64 {
    value * 2 + 13
}

pub fn helper_13_1(value: i64) -> i64 {
    value * 3 + 13
}

pub fn helper_13_2(value: i64) -> i64 {
    value * 4 + 13
}

pub fn helper_13_3(value: i64) -> i64 {
    value * 5 + 13
}

pub fn helper_13_4(value: i64) -> i64 {
    value * 6 + 13
}

pub fn helper_13_5(value: i64) -> i64 {
    value * 7 + 13
}

pub struct Record13 {
    pub id: i64,
    pub label: String,
}

impl Record13 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
