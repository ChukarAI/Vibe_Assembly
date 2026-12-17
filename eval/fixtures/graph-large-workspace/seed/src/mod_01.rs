//! Module 01: assorted helpers for subsystem 01.

pub fn helper_01_0(value: i64) -> i64 {
    value * 2 + 1
}

pub fn helper_01_1(value: i64) -> i64 {
    value * 3 + 1
}

pub fn helper_01_2(value: i64) -> i64 {
    value * 4 + 1
}

pub fn helper_01_3(value: i64) -> i64 {
    value * 5 + 1
}

pub fn helper_01_4(value: i64) -> i64 {
    value * 6 + 1
}

pub fn helper_01_5(value: i64) -> i64 {
    value * 7 + 1
}

pub struct Record01 {
    pub id: i64,
    pub label: String,
}

impl Record01 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
