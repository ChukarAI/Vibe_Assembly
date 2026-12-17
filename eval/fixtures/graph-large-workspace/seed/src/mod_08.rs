//! Module 08: assorted helpers for subsystem 08.

pub fn helper_08_0(value: i64) -> i64 {
    value * 2 + 8
}

pub fn helper_08_1(value: i64) -> i64 {
    value * 3 + 8
}

pub fn helper_08_2(value: i64) -> i64 {
    value * 4 + 8
}

pub fn helper_08_3(value: i64) -> i64 {
    value * 5 + 8
}

pub fn helper_08_4(value: i64) -> i64 {
    value * 6 + 8
}

pub fn helper_08_5(value: i64) -> i64 {
    value * 7 + 8
}

pub struct Record08 {
    pub id: i64,
    pub label: String,
}

impl Record08 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
