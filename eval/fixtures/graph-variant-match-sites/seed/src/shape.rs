#[derive(Debug, Clone, Copy)]
pub enum Shape {
    Circle { radius: f64 },
    Square { side: f64 },
}
