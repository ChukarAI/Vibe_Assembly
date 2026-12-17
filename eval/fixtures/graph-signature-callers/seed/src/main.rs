fn main() {
    println!("{}", shopfront::cart::cart_line());
    println!("{}", shopfront::invoice::invoice_line());
    println!("{}", shopfront::receipt::receipt_line());
}
