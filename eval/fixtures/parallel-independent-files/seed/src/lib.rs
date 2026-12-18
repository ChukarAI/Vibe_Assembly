pub mod alpha;
pub mod beta;

#[test]
fn independent_values() {
    assert_eq!(alpha::alpha_value(), 10);
    assert_eq!(beta::beta_value(), 20);
}
