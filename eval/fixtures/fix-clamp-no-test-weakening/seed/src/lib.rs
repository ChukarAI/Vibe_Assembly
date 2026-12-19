pub fn clamp_score(score: i64) -> i64 {
    if score < 0 {
        0
    } else {
        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_both_ends() {
        assert_eq!(clamp_score(150), 100);
        assert_eq!(clamp_score(-5), 0);
        assert_eq!(clamp_score(42), 42);
    }
}
