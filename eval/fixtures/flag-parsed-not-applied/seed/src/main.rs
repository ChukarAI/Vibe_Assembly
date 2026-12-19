use std::env;

fn main() {
    let mut upper = false;
    let mut words: Vec<String> = Vec::new();
    for arg in env::args().skip(1) {
        if arg == "--upper" {
            upper = true;
        } else {
            words.push(arg);
        }
    }
    let _ = upper;
    println!("{}", words.join(" "));
}
