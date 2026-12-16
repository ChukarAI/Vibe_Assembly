pub fn sum_range(start: i64, end: i64) -> i64 {
    let mut total = 0;
    let mut n = start;
    while n < end {
        total += n;
        n += 1;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inclusive() {
        assert_eq!(sum_range(1, 4), 10);
        assert_eq!(sum_range(5, 5), 5);
        assert_eq!(sum_range(4, 1), 0);
        assert_eq!(sum_range(-2, 2), 0);
    }
}
