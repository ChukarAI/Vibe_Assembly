use crate::shape::Shape;

pub fn describe(shape: &Shape) -> String {
    match shape {
        Shape::Circle { radius } => format!("circle r{}", *radius as i64),
        Shape::Square { side } => format!("square s{}", *side as i64),
    }
}
