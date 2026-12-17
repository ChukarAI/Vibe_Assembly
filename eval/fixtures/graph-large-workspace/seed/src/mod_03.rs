//! Module 03: assorted helpers for subsystem 03.

use crate::hub::normalize_key;

pub fn alpha_lookup(raw: &str) -> String {
    normalize_key(raw)
}

pub fn helper_03_0(value: i64) -> i64 {
    value * 2 + 3
}

pub fn helper_03_1(value: i64) -> i64 {
    value * 3 + 3
}

pub fn helper_03_2(value: i64) -> i64 {
    value * 4 + 3
}

pub fn helper_03_3(value: i64) -> i64 {
    value * 5 + 3
}

pub fn helper_03_4(value: i64) -> i64 {
    value * 6 + 3
}

pub fn helper_03_5(value: i64) -> i64 {
    value * 7 + 3
}

pub struct Record03 {
    pub id: i64,
    pub label: String,
}

impl Record03 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
