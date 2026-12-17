use crate::shape::Shape;

pub fn kind_name(shape: &Shape) -> &'static str {
    match shape {
        Shape::Circle { .. } => "circle",
        Shape::Square { .. } => "square",
    }
}
