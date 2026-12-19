use crate::status::Status;

pub fn label(status: &Status) -> String {
    match status {
        Status::Pending => "pending".to_string(),
        Status::Done => "done".to_string(),
        Status::Failed => "failed".to_string(),
    }
}
