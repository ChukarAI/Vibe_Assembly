//! Module 37: assorted helpers for subsystem 37.

use crate::hub::normalize_key;

pub fn delta_lookup(raw: &str) -> String {
    normalize_key(raw)
}

pub fn helper_37_0(value: i64) -> i64 {
    value * 2 + 37
}

pub fn helper_37_1(value: i64) -> i64 {
    value * 3 + 37
}

pub fn helper_37_2(value: i64) -> i64 {
    value * 4 + 37
}

pub fn helper_37_3(value: i64) -> i64 {
    value * 5 + 37
}

pub fn helper_37_4(value: i64) -> i64 {
    value * 6 + 37
}

pub fn helper_37_5(value: i64) -> i64 {
    value * 7 + 37
}

pub struct Record37 {
    pub id: i64,
    pub label: String,
}

impl Record37 {
    pub fn new(id: i64) -> Self {
        Self { id, label: format!("record-{id}") }
    }
}
