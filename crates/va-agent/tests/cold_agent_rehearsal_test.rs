//! Cold-agent rehearsal (ADR-438): a stranger agent with only
//! the README bootstrap and `--help` drives the shipped binary
//! in a fresh workspace with no Router. Every step must state
//! an exact `next_action` the next step follows without a
//! guess: up -> init -> doctor -> offline-mock run -> orient
//! -> prior-art -> incident record/list -> archive baseline
//! record/check -> savings. A forced guess at any step is a
//! bug this test pins shut.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn temp_root(name: &str) -> PathBuf {
    let root =
        std::env::temp_dir().join(format!("va-cold-rehearsal-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    root
}

fn run_agent(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_vibe-assembly-agent"))
        .args(args)
        .current_dir(dir)
        // No Router: a dead port, stated explicitly so the
        // rehearsal never probes a developer's live gateway.
        .env("VIBE_ROUTER_PORT", "20199")
        .env_remove("VIBE_ROUTER_URL")
        .env_remove("VIBE_ROUTER_HOST")
        .output()
        .unwrap()
}

fn stdout_json(output: &Output) -> serde_json::Value {
    serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "stdout is not JSON ({e}): {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

#[test]
fn cold_agent_bootstrap_rehearsal_needs_no_guesses() {
    let root = temp_root("bootstrap");

    // README bootstrap step 1: readiness probe in an empty
    // directory. No workspace, no Router: ADR-544, the
    // document must prescribe init (doctor / first task /
    // offline-mock all refuse here), and ready/live_ready
    // must not imply a task can run.
    let up = run_agent(&root, &["up", "--json"]);
    assert!(
        up.status.success(),
        "up: {}",
        String::from_utf8_lossy(&up.stderr)
    );
    let up = stdout_json(&up);
    assert_eq!(up["workspace_present"], false, "{up}");
    assert_eq!(up["ready"], false, "{up}");
    assert_eq!(up["live_ready"], false, "{up}");
    assert_eq!(up["router_verdict"], "offline", "{up}");
    assert_eq!(up["next_action"], "init_workspace", "{up}");
    assert!(
        up["next_action_detail"]
            .as_str()
            .unwrap()
            .contains("vibe-assembly-agent init ."),
        "{up}"
    );

    // An existing project the stranger stands in: seed in
    // place with `init .`, source files untouched.
    std::fs::create_dir_all(root.join("src")).unwrap();
    std::fs::write(
        root.join("src/router.rs"),
        "pub fn route_request() { dispatch_model(); }\npub fn dispatch_model() { pick_endpoint(); }\npub fn pick_endpoint() {}\n",
    )
    .unwrap();
    std::fs::write(
        root.join("src/billing.rs"),
        "pub fn charge_invoice() { apply_tax(); }\npub fn apply_tax() {}\n",
    )
    .unwrap();
    let init = run_agent(&root, &["init", ".", "--json"]);
    assert!(
        init.status.success(),
        "init: {}",
        String::from_utf8_lossy(&init.stderr)
    );
    let init = stdout_json(&init);
    assert_eq!(init["next_action"], "doctor", "{init}");
    // ADR-544: exactly one --json in the prescribed command.
    let detail = init["next_action_detail"].as_str().unwrap();
    assert!(detail.contains("doctor --json"), "{init}");
    assert!(!detail.contains("--json --json"), "{init}");

    // Doctor with no Router fails exactly one check and its
    // detail names the offline-mock path, so the stranger is
    // never left guessing whether the workspace is usable.
    let doctor = run_agent(&root, &["doctor", "--json"]);
    assert_eq!(doctor.status.code(), Some(1), "doctor exit");
    let doctor = stdout_json(&doctor);
    assert_eq!(doctor["next_action"], "fix_doctor_check", "{doctor}");
    assert!(
        doctor["next_action_detail"]
            .as_str()
            .unwrap()
            .contains("--offline-mock"),
        "{doctor}"
    );

    // First success with no endpoint, exactly as README states.
    let run = run_agent(
        &root,
        &[
            "run",
            "--task",
            "hello",
            "--mode",
            "chat",
            "--offline-mock",
            "--json",
        ],
    );
    assert!(
        run.status.success(),
        "run: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let run = stdout_json(&run);
    assert_eq!(run["status"], "ok", "{run}");
    assert_eq!(run["next_action"], "none_complete", "{run}");

    // Orientation before cutting: the revealed map must spend
    // its budget on source, never on the .ai contract blocks
    // the archive surfaces own, and must state one exact
    // next_action from the documented vocabulary.
    let orient = run_agent(
        &root,
        &[
            "orient",
            "--query",
            "how does routing dispatch to a model endpoint",
            "--budget-bytes",
            "4000",
            "--json",
        ],
    );
    assert!(
        orient.status.success(),
        "orient: {}",
        String::from_utf8_lossy(&orient.stderr)
    );
    let orient = stdout_json(&orient);
    let revealed: Vec<&str> = orient["files_revealed"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f.as_str().unwrap())
        .collect();
    assert!(revealed.contains(&"src/router.rs"), "{orient}");
    assert!(
        revealed.iter().all(|f| !f.starts_with(".ai/")),
        "orient budget spent on contract blocks: {revealed:?}"
    );
    assert!(
        ["expand", "cut_slice", "budget_exhausted"]
            .contains(&orient["next_action"].as_str().unwrap()),
        "{orient}"
    );
    assert!(
        !orient.to_string().contains("-0.0"),
        "negative zero in orient document: {orient}"
    );

    // Prior-art before implementing: fresh archive answers
    // proceed, with absent sources stated.
    let prior = run_agent(&root, &["prior-art", "--query", "retry backoff", "--json"]);
    assert!(prior.status.success());
    let prior = stdout_json(&prior);
    assert_eq!(prior["next_action"], "proceed", "{prior}");
    assert!(
        !prior["sources_absent"].as_array().unwrap().is_empty(),
        "{prior}"
    );

    // Record the failure once, list it, find it by prior-art.
    let record = run_agent(
        &root,
        &[
            "incident-record",
            "--signature",
            "cold-rehearsal-retry-storm",
            "--symptom",
            "retry loop hammered the endpoint",
            "--root-cause",
            "no backoff between attempts",
            "--verified-fix",
            "bounded exponential backoff",
            "--regression-guard",
            "cold rehearsal test",
            "--json",
        ],
    );
    assert!(
        record.status.success(),
        "incident-record: {}",
        String::from_utf8_lossy(&record.stderr)
    );
    let list = run_agent(&root, &["incident-list", "--json"]);
    assert!(list.status.success());
    let list = stdout_json(&list);
    assert_eq!(list["total"], 1, "{list}");
    let prior = run_agent(&root, &["prior-art", "--query", "retry backoff", "--json"]);
    let prior = stdout_json(&prior);
    assert_eq!(prior["next_action"], "read_precedent", "{prior}");

    // Archive baseline: no baseline states record_baseline;
    // recording then checking states no drift. Idempotent:
    // checking again changes no verdict.
    let baseline = run_agent(&root, &["archive-baseline", "--json"]);
    assert!(baseline.status.success());
    let baseline = stdout_json(&baseline);
    assert_eq!(baseline["next_action"], "record_baseline", "{baseline}");
    let recorded = run_agent(&root, &["archive-baseline", "--record", "--json"]);
    assert!(recorded.status.success());
    for _ in 0..2 {
        let check = run_agent(&root, &["archive-baseline", "--json"]);
        assert!(check.status.success());
        let check = stdout_json(&check);
        assert_eq!(check["status"], "no_drift", "{check}");
        assert_eq!(check["next_action"], "none", "{check}");
    }

    // Savings meter states its estimate method, never a
    // measured-usage claim, even with only a mock run.
    let savings = run_agent(&root, &["runs", "savings", "--period", "30", "--json"]);
    assert!(savings.status.success());
    let savings = stdout_json(&savings);
    assert_eq!(savings["kind"], "estimate", "{savings}");
    assert!(
        savings["baseline_method"]
            .as_str()
            .unwrap()
            .contains("Estimate, not measured usage"),
        "{savings}"
    );

    let _ = std::fs::remove_dir_all(&root);
}
