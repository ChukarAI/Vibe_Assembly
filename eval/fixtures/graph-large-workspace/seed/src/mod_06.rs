//! Module 06: assorted helpers for subsystem 06.

pub fn helper_06_0(value: i64) -> i64 {
    value * 2 + 6
}

pub fn helper_06_1(value: i64) -> i64 {
    value * 3 + 6
}

pub fn helper_06_2(value: i64) -> i64 {
    value * 4 + 6
}

pub fn helper_06_3(value: i64) -> i64 {
    value * 5 + 6
}

pub fn helper_06_4(value: i64) -> i64 {
    value * 6 + 6
}

pub fn helper_06_5(value: i64) -> i64 {
    value * 7 + 6
}

pub struct Record06 {
    pub id: i64,
    pub label: String,
}

impl Record06 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
