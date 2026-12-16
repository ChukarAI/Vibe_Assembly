pub struct TodoList {
    items: Vec<String>,
}

impl TodoList {
    pub fn new() -> Self {
        Self { items: Vec::new() }
    }

    pub fn add(&mut self, item: &str) {
        self.items.push(item.to_string());
    }

    pub fn list(&self) -> &[String] {
        &self.items
    }
}

impl Default for TodoList {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds_and_lists() {
        let mut todos = TodoList::new();
        todos.add("write code");
        todos.add("ship it");
        assert_eq!(todos.list(), ["write code", "ship it"]);
    }
}
