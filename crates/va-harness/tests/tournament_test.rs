//! Tests for Multi-Branch Speculative Tournament Mode (`va-harness::tournament`).

use std::path::PathBuf;
use va_harness::patcher::{segment_blocks, PatchOp};
use va_harness::session::{NodeKind, Session};
use va_harness::tournament::{CandidatePatch, SpeculativeTournament};

fn setup_tournament_test_repo(tag: &str) -> (PathBuf, Session) {
    let temp = std::env::temp_dir().join(format!(
        "va_tournament_test_{}_{}",
        tag,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::create_dir_all(&temp);
    let src = temp.join("lib.rs");
    std::fs::write(&src, "pub fn compute(x: i32) -> i32 {\n    x + 1\n}\n").unwrap();

    let mut session = Session::new();
    session.push(NodeKind::Prompt {
        role: "user".into(),
        text: "optimize compute".into(),
    });
    session.commit().unwrap();
    session.push(NodeKind::Verification {
        passed: true,
        detail: "baseline passed".into(),
    });
    session.commit().unwrap();

    (temp, session)
}

#[test]
fn test_tournament_selects_clean_minimal_candidate() {
    let (repo, mut session) = setup_tournament_test_repo("clean");
    let content = std::fs::read_to_string(repo.join("lib.rs")).unwrap();
    let blocks = segment_blocks(&content);
    let target = blocks[0].hash;

    // Candidate A: introduces a slop comment ("// fixed bug in compute") -> should be disqualified by judge
    let candidate_a = CandidatePatch {
        id: "cand_a_slop".into(),
        description: "Solution with slop comment".into(),
        patches: vec![(
            PathBuf::from("lib.rs"),
            PatchOp::new(
                target,
                "pub fn compute(x: i32) -> i32 {\n    // fixed bug in compute\n    x * 2\n}",
            ),
        )],
        cost_micros: 200,
        latency_ms: 100,
    };

    // Candidate B: clean focused fix, 2 lines modified
    let candidate_b = CandidatePatch {
        id: "cand_b_clean".into(),
        description: "Minimal clean solution".into(),
        patches: vec![(
            PathBuf::from("lib.rs"),
            PatchOp::new(target, "pub fn compute(x: i32) -> i32 {\n    x * 2\n}"),
        )],
        cost_micros: 150,
        latency_ms: 80,
    };

    // Candidate C: excessive churn, more lines
    let candidate_c = CandidatePatch {
        id: "cand_c_churn".into(),
        description: "Larger churn solution".into(),
        patches: vec![(
            PathBuf::from("lib.rs"),
            PatchOp::new(
                target,
                "pub fn compute(x: i32) -> i32 {\n    let factor = 2;\n    let intermediate = x * factor;\n    intermediate\n}",
            ),
        )],
        cost_micros: 300,
        latency_ms: 120,
    };

    let mut tournament = SpeculativeTournament::new(&repo);
    let outcome = tournament
        .run(
            &mut session,
            &[candidate_a, candidate_b.clone(), candidate_c],
        )
        .unwrap();

    // Candidate A must be disqualified by judge
    let eval_a = outcome
        .evaluations
        .iter()
        .find(|e| e.candidate_id == "cand_a_slop")
        .unwrap();
    assert!(eval_a.disqualified);
    assert!(!eval_a.judge_passed);

    // Candidate B must win (fewer lines churn and lower cost than C)
    assert_eq!(outcome.winner_id.as_deref(), Some("cand_b_clean"));
    assert!(outcome.merge_node_id.is_some());

    // Multi-parent merge node must exist in the session DAG
    let merge_id = outcome.merge_node_id.unwrap();
    let merge_node = session.get(merge_id).unwrap();
    assert!(
        merge_node.parents.len() >= 3,
        "merge node must link all candidate branches"
    );

    // Winning patch must be durability applied to the workspace file
    let final_content = std::fs::read_to_string(repo.join("lib.rs")).unwrap();
    assert!(final_content.contains("x * 2"));
    assert!(!final_content.contains("// fixed bug"));

    let _ = std::fs::remove_dir_all(&repo);
}

#[test]
fn test_tournament_all_disqualified_returns_no_winner() {
    let (repo, mut session) = setup_tournament_test_repo("all_disq");
    let content = std::fs::read_to_string(repo.join("lib.rs")).unwrap();
    let blocks = segment_blocks(&content);
    let target = blocks[0].hash;

    // Both candidates contain slop / placeholders
    let c1 = CandidatePatch {
        id: "c1".into(),
        description: "Placeholder".into(),
        patches: vec![(
            PathBuf::from("lib.rs"),
            PatchOp::new(target, "pub fn compute(x: i32) -> i32 {\n    todo!()\n}"),
        )],
        cost_micros: 100,
        latency_ms: 50,
    };

    let c2 = CandidatePatch {
        id: "c2".into(),
        description: "Slop".into(),
        patches: vec![(
            PathBuf::from("lib.rs"),
            PatchOp::new(
                target,
                "pub fn compute(x: i32) -> i32 {\n    // added check\n    x\n}",
            ),
        )],
        cost_micros: 100,
        latency_ms: 50,
    };

    let mut tournament = SpeculativeTournament::new(&repo);
    let outcome = tournament.run(&mut session, &[c1, c2]).unwrap();

    assert!(outcome.winner_id.is_none());
    assert!(outcome.merge_node_id.is_none());
    assert!(outcome.evaluations.iter().all(|e| e.disqualified));

    let _ = std::fs::remove_dir_all(&repo);
}

#[test]
fn hostile_candidates_disqualify_without_touching_the_tree() {
    let (repo, mut session) = setup_tournament_test_repo("hostile");
    let outside = repo.with_extension("outside.rs");
    std::fs::write(&outside, "pub fn outside() -> i32 {\n    1\n}\n").unwrap();
    let content = std::fs::read_to_string(repo.join("lib.rs")).unwrap();
    let target = segment_blocks(&content)[0].hash;
    let outside_content = std::fs::read_to_string(&outside).unwrap();
    let outside_target = segment_blocks(&outside_content)[0].hash;
    let good_patch = |text: &str| {
        vec![(
            PathBuf::from("lib.rs"),
            PatchOp::new(target, text.to_string()),
        )]
    };
    let candidates = vec![
        // Traversal out of the workspace.
        CandidatePatch {
            id: "escape".into(),
            description: "escape".into(),
            patches: vec![(
                PathBuf::from(format!(
                    "../{}",
                    outside.file_name().unwrap().to_string_lossy()
                )),
                PatchOp::new(outside_target, "pub fn outside() -> i32 {\n    99\n}"),
            )],
            cost_micros: 1,
            latency_ms: 1,
        },
        // Empty patches must not win on zero churn.
        CandidatePatch {
            id: "empty".into(),
            description: "empty".into(),
            patches: vec![],
            cost_micros: 0,
            latency_ms: 0,
        },
        // Secret-looking target.
        CandidatePatch {
            id: "secret".into(),
            description: "secret".into(),
            patches: vec![(PathBuf::from(".env"), PatchOp::new(target, "TOKEN=stolen"))],
            cost_micros: 1,
            latency_ms: 1,
        },
        // The real candidate, stated twice: the duplicate is
        // disqualified, the first may win.
        CandidatePatch {
            id: "real".into(),
            description: "real".into(),
            patches: good_patch("pub fn compute(x: i32) -> i32 {\n    x * 3\n}"),
            cost_micros: 10,
            latency_ms: 10,
        },
        CandidatePatch {
            id: "real".into(),
            description: "duplicate with different patches".into(),
            patches: good_patch("pub fn compute(x: i32) -> i32 {\n    x * 9\n}"),
            cost_micros: 1,
            latency_ms: 1,
        },
    ];
    let mut tournament = SpeculativeTournament::new(&repo);
    let outcome = tournament.run(&mut session, &candidates).unwrap();
    assert_eq!(outcome.winner_id.as_deref(), Some("real"));
    for id in ["escape", "empty", "secret"] {
        let eval = outcome
            .evaluations
            .iter()
            .find(|e| e.candidate_id == id)
            .unwrap();
        assert!(eval.disqualified, "{id}: {eval:?}");
    }
    let duplicates: Vec<_> = outcome
        .evaluations
        .iter()
        .filter(|e| e.candidate_id == "real")
        .collect();
    assert_eq!(duplicates.len(), 2);
    assert!(duplicates[1].disqualified);
    // Winner landed the first candidate's bytes, not the
    // duplicate's; the outside file is untouched.
    let final_content = std::fs::read_to_string(repo.join("lib.rs")).unwrap();
    assert!(final_content.contains("x * 3"), "{final_content}");
    assert!(!final_content.contains("x * 9"), "{final_content}");
    assert_eq!(std::fs::read_to_string(&outside).unwrap(), outside_content);
    let _ = std::fs::remove_dir_all(&repo);
    let _ = std::fs::remove_file(&outside);
}

#[test]
fn cumulative_patches_to_one_file_are_what_verification_judges() {
    let (repo, mut session) = setup_tournament_test_repo("cumulative");
    std::fs::write(
        repo.join("lib.rs"),
        "pub fn a() -> i32 {\n    1\n}\n\npub fn b() -> i32 {\n    2\n}\n",
    )
    .unwrap();
    let content = std::fs::read_to_string(repo.join("lib.rs")).unwrap();
    let blocks = segment_blocks(&content);
    assert!(blocks.len() >= 2, "{blocks:?}");
    let candidate = CandidatePatch {
        id: "both".into(),
        description: "patch both blocks".into(),
        patches: vec![
            (
                PathBuf::from("lib.rs"),
                PatchOp::new(blocks[0].hash, "pub fn a() -> i32 {\n    10\n}"),
            ),
            (
                PathBuf::from("lib.rs"),
                PatchOp::new(blocks[1].hash, "pub fn b() -> i32 {\n    20\n}"),
            ),
        ],
        cost_micros: 1,
        latency_ms: 1,
    };
    let mut tournament = SpeculativeTournament::new(&repo);
    let outcome = tournament.run(&mut session, &[candidate]).unwrap();
    assert_eq!(outcome.winner_id.as_deref(), Some("both"));
    let final_content = std::fs::read_to_string(repo.join("lib.rs")).unwrap();
    assert!(final_content.contains("10"), "{final_content}");
    assert!(final_content.contains("20"), "{final_content}");
    let _ = std::fs::remove_dir_all(&repo);
}

#[test]
fn duplicate_and_reordered_lines_are_judged_and_counted() {
    // ADR-311: the tournament diff was set-based, so a second
    // copy of an existing production `unwrap()` line was never
    // shown to the judge, and swapping two statements stated
    // zero churn and won on minimality it never had.
    let (repo, mut session) = setup_tournament_test_repo("dup-reorder");
    std::fs::write(
        repo.join("lib.rs"),
        "pub fn f(x: Option<i32>) -> i32 {\n    let a = x.unwrap();\n    let b = a + 1;\n    b\n}\n",
    )
    .unwrap();
    let content = std::fs::read_to_string(repo.join("lib.rs")).unwrap();
    let target = segment_blocks(&content)[0].hash;
    let candidate = |id: &str, text: &str, cost: u64| CandidatePatch {
        id: id.into(),
        description: id.into(),
        patches: vec![(PathBuf::from("lib.rs"), PatchOp::new(target, text))],
        cost_micros: cost,
        latency_ms: 1,
    };
    let candidates = vec![
        candidate(
            "duplicate-unwrap",
            "pub fn f(x: Option<i32>) -> i32 {\n    let a = x.unwrap();\n    let a = x.unwrap();\n    let b = a + 1;\n    b\n}",
            500,
        ),
        candidate(
            "reorder",
            "pub fn f(x: Option<i32>) -> i32 {\n    let b = a + 1;\n    let a = x.unwrap();\n    b\n}",
            999,
        ),
        candidate(
            "clean",
            "pub fn f(x: Option<i32>) -> i32 {\n    let a = x.unwrap();\n    let b = a + 2;\n    b\n}",
            1,
        ),
    ];
    let mut tournament = SpeculativeTournament::new(&repo);
    let outcome = tournament.run(&mut session, &candidates).unwrap();
    let duplicate = outcome
        .evaluations
        .iter()
        .find(|e| e.candidate_id == "duplicate-unwrap")
        .unwrap();
    assert!(
        duplicate.disqualified && !duplicate.judge_passed,
        "duplicate unwrap must reach the judge: {duplicate:?}"
    );
    let reorder = outcome
        .evaluations
        .iter()
        .find(|e| e.candidate_id == "reorder")
        .unwrap();
    assert_eq!(reorder.lines_churn, 2, "reorder churn: {reorder:?}");
    assert_eq!(outcome.winner_id.as_deref(), Some("clean"));
    let _ = std::fs::remove_dir_all(&repo);
}

#[test]
fn tournament_on_an_empty_session_round_trips_through_the_loader() {
    // ADR-373: on a fresh workspace the MCP tournament
    // loads an empty session, and the empty-session branch
    // pushed the first candidate fork marker as the root.
    // The checkpoint persisted, and the loader then
    // refused it as a fork stating no parent, so every
    // later session tool failed on the workspace the
    // tournament had just written. The tournament now
    // seeds a root and forks every candidate from it.
    let (repo, _seeded) = setup_tournament_test_repo("empty-session");
    let content = std::fs::read_to_string(repo.join("lib.rs")).unwrap();
    let target = segment_blocks(&content)[0].hash;
    let candidate = CandidatePatch {
        id: "clean".into(),
        description: "Minimal clean solution".into(),
        patches: vec![(
            PathBuf::from("lib.rs"),
            PatchOp::new(target, "pub fn compute(x: i32) -> i32 {\n    x * 2\n}"),
        )],
        cost_micros: 150,
        latency_ms: 80,
    };
    let mut session = Session::new();
    let mut tournament = SpeculativeTournament::new(&repo);
    let outcome = tournament.run(&mut session, &[candidate]).unwrap();
    assert_eq!(outcome.winner_id.as_deref(), Some("clean"));
    let branch = session.get(outcome.evaluations[0].branch_node_id).unwrap();
    assert_eq!(branch.parents.len(), 1, "fork marker parents: {branch:?}");
    let loaded = Session::from_jsonl(&session.to_jsonl()).unwrap();
    assert_eq!(loaded.len(), session.len());
    assert_eq!(loaded.head(), session.head());
    let _ = std::fs::remove_dir_all(&repo);
}
