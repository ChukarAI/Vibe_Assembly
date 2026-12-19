use atomicvariant::label::label;
use atomicvariant::status::Status;
use atomicvariant::waiting::is_waiting;

fn main() {
    let job = Status::Pending;
    println!("{} waiting={}", label(&job), is_waiting(&job));
    let done = Status::Done;
    println!("{} waiting={}", label(&done), is_waiting(&done));
}
