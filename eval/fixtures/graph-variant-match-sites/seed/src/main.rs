use shapes::shape::Shape;

fn line(shape: &Shape) {
    println!(
        "{} area {:.2} kind {} desc {}",
        shapes::kind::kind_name(shape),
        shapes::area::area(shape),
        shapes::kind::kind_name(shape),
        shapes::describe::describe(shape)
    );
}

fn main() {
    line(&Shape::Circle { radius: 2.0 });
    line(&Shape::Square { side: 3.0 });
}
