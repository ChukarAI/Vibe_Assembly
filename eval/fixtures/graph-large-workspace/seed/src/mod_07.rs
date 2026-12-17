//! Module 07: assorted helpers for subsystem 07.

pub fn helper_07_0(value: i64) -> i64 {
    value * 2 + 7
}

pub fn helper_07_1(value: i64) -> i64 {
    value * 3 + 7
}

pub fn helper_07_2(value: i64) -> i64 {
    value * 4 + 7
}

pub fn helper_07_3(value: i64) -> i64 {
    value * 5 + 7
}

pub fn helper_07_4(value: i64) -> i64 {
    value * 6 + 7
}

pub fn helper_07_5(value: i64) -> i64 {
    value * 7 + 7
}

pub struct Record07 {
    pub id: i64,
    pub label: String,
}

impl Record07 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
