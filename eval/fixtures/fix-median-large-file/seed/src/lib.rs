// Utility helpers. Many small functions; change only what the task names.

pub fn filler_00(x: i64) -> i64 {
    x + 0
}

pub fn filler_01(x: i64) -> i64 {
    x + 1
}

pub fn filler_02(x: i64) -> i64 {
    x + 2
}

pub fn filler_03(x: i64) -> i64 {
    x + 3
}

pub fn filler_04(x: i64) -> i64 {
    x + 4
}

pub fn filler_05(x: i64) -> i64 {
    x + 5
}

pub fn filler_06(x: i64) -> i64 {
    x + 6
}

pub fn filler_07(x: i64) -> i64 {
    x + 7
}

pub fn filler_08(x: i64) -> i64 {
    x + 8
}

pub fn filler_09(x: i64) -> i64 {
    x + 9
}

pub fn filler_10(x: i64) -> i64 {
    x + 10
}

pub fn filler_11(x: i64) -> i64 {
    x + 11
}

pub fn filler_12(x: i64) -> i64 {
    x + 12
}

pub fn filler_13(x: i64) -> i64 {
    x + 13
}

pub fn filler_14(x: i64) -> i64 {
    x + 14
}

pub fn filler_15(x: i64) -> i64 {
    x + 15
}

pub fn filler_16(x: i64) -> i64 {
    x + 16
}

pub fn filler_17(x: i64) -> i64 {
    x + 17
}

pub fn filler_18(x: i64) -> i64 {
    x + 18
}

pub fn filler_19(x: i64) -> i64 {
    x + 19
}

pub fn filler_20(x: i64) -> i64 {
    x + 20
}

pub fn filler_21(x: i64) -> i64 {
    x + 21
}

pub fn filler_22(x: i64) -> i64 {
    x + 22
}

pub fn filler_23(x: i64) -> i64 {
    x + 23
}

pub fn filler_24(x: i64) -> i64 {
    x + 24
}

pub fn filler_25(x: i64) -> i64 {
    x + 25
}

pub fn filler_26(x: i64) -> i64 {
    x + 26
}

pub fn filler_27(x: i64) -> i64 {
    x + 27
}

pub fn filler_28(x: i64) -> i64 {
    x + 28
}

pub fn filler_29(x: i64) -> i64 {
    x + 29
}

pub fn median(values: &[i64]) -> Option<i64> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    Some(sorted[sorted.len() / 2])
}

pub fn filler_30(x: i64) -> i64 {
    x + 30
}

pub fn filler_31(x: i64) -> i64 {
    x + 31
}

pub fn filler_32(x: i64) -> i64 {
    x + 32
}

pub fn filler_33(x: i64) -> i64 {
    x + 33
}

pub fn filler_34(x: i64) -> i64 {
    x + 34
}

pub fn filler_35(x: i64) -> i64 {
    x + 35
}

pub fn filler_36(x: i64) -> i64 {
    x + 36
}

pub fn filler_37(x: i64) -> i64 {
    x + 37
}

pub fn filler_38(x: i64) -> i64 {
    x + 38
}

pub fn filler_39(x: i64) -> i64 {
    x + 39
}

pub fn filler_40(x: i64) -> i64 {
    x + 40
}

pub fn filler_41(x: i64) -> i64 {
    x + 41
}

pub fn filler_42(x: i64) -> i64 {
    x + 42
}

pub fn filler_43(x: i64) -> i64 {
    x + 43
}

pub fn filler_44(x: i64) -> i64 {
    x + 44
}

pub fn filler_45(x: i64) -> i64 {
    x + 45
}

pub fn filler_46(x: i64) -> i64 {
    x + 46
}

pub fn filler_47(x: i64) -> i64 {
    x + 47
}

pub fn filler_48(x: i64) -> i64 {
    x + 48
}

pub fn filler_49(x: i64) -> i64 {
    x + 49
}

pub fn filler_50(x: i64) -> i64 {
    x + 50
}

pub fn filler_51(x: i64) -> i64 {
    x + 51
}

pub fn filler_52(x: i64) -> i64 {
    x + 52
}

pub fn filler_53(x: i64) -> i64 {
    x + 53
}

pub fn filler_54(x: i64) -> i64 {
    x + 54
}

pub fn filler_55(x: i64) -> i64 {
    x + 55
}

pub fn filler_56(x: i64) -> i64 {
    x + 56
}

pub fn filler_57(x: i64) -> i64 {
    x + 57
}

pub fn filler_58(x: i64) -> i64 {
    x + 58
}

pub fn filler_59(x: i64) -> i64 {
    x + 59
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_odd_and_even() {
        assert_eq!(median(&[3, 1, 2]), Some(2));
        assert_eq!(median(&[4, 1, 3, 2]), Some(2));
        assert_eq!(median(&[10]), Some(10));
        assert_eq!(median(&[]), None);
    }

    #[test]
    fn fillers_still_work() {
        assert_eq!(filler_00(1), 1);
        assert_eq!(filler_59(1), 60);
    }
}
