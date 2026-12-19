use crate::status::Status;

pub fn is_waiting(status: &Status) -> bool {
    matches!(status, Status::Pending)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waiting_states() {
        assert!(is_waiting(&Status::Pending));
        assert!(!is_waiting(&Status::Done));
    }
}
