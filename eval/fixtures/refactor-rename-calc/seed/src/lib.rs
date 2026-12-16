pub fn calc(values: &[i64]) -> i64 {
    values.iter().sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums() {
        assert_eq!(calc(&[1, 2, 3]), 6);
        assert_eq!(calc(&[]), 0);
    }
}
