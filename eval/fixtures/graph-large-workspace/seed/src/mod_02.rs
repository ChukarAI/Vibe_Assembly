//! Module 02: assorted helpers for subsystem 02.

pub fn helper_02_0(value: i64) -> i64 {
    value * 2 + 2
}

pub fn helper_02_1(value: i64) -> i64 {
    value * 3 + 2
}

pub fn helper_02_2(value: i64) -> i64 {
    value * 4 + 2
}

pub fn helper_02_3(value: i64) -> i64 {
    value * 5 + 2
}

pub fn helper_02_4(value: i64) -> i64 {
    value * 6 + 2
}

pub fn helper_02_5(value: i64) -> i64 {
    value * 7 + 2
}

pub struct Record02 {
    pub id: i64,
    pub label: String,
}

impl Record02 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
