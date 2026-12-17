//! Module 04: assorted helpers for subsystem 04.

pub fn helper_04_0(value: i64) -> i64 {
    value * 2 + 4
}

pub fn helper_04_1(value: i64) -> i64 {
    value * 3 + 4
}

pub fn helper_04_2(value: i64) -> i64 {
    value * 4 + 4
}

pub fn helper_04_3(value: i64) -> i64 {
    value * 5 + 4
}

pub fn helper_04_4(value: i64) -> i64 {
    value * 6 + 4
}

pub fn helper_04_5(value: i64) -> i64 {
    value * 7 + 4
}

pub struct Record04 {
    pub id: i64,
    pub label: String,
}

impl Record04 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
