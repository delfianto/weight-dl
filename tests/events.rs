//! Offline subprocess contract, including flushing before the transfer finishes.
use serde_json::Value;
use std::{
    io::{BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    process::{Command, Stdio},
    sync::mpsc,
    thread,
    time::Duration,
};

fn accept(listener: &TcpListener) -> TcpStream {
    accept_request(listener).0
}

fn accept_request(listener: &TcpListener) -> (TcpStream, String) {
    let (socket, _) = listener.accept().unwrap();
    let mut lines = BufReader::new(&socket).lines();
    let request = lines.next().unwrap().unwrap();
    for line in lines {
        if line.unwrap().is_empty() {
            break;
        }
    }
    (socket, request)
}

#[test]
fn streams_before_completion_and_reports_skips() {
    let dir = std::env::temp_dir().join(format!("wdl-events-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("skip.bin"), b"x").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = mpsc::channel();
    let server = thread::spawn(move || {
        let tree = r#"[{"type":"file","path":"get.bin","size":131073},{"type":"file","path":"skip.bin","size":1}]"#;
        write!(
            accept(&listener),
            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{tree}",
            tree.len()
        )
        .unwrap();
        write!(
            accept(&listener),
            "HTTP/1.1 503 Unavailable\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
        )
        .unwrap();
        let mut socket = accept(&listener);
        write!(socket, "HTTP/1.1 200 OK\r\nContent-Length: 131073\r\n\r\n").unwrap();
        socket.write_all(&vec![1; 131072]).unwrap();
        rx.recv_timeout(Duration::from_secs(5)).unwrap();
        socket.write_all(&[1]).unwrap();
    });
    let mut child = Command::new(env!("CARGO_BIN_EXE_wdl"))
        .args([
            "owner/model",
            "--events",
            "jsonl",
            "--quiet",
            "--progress-interval",
            "20ms",
            "--endpoint",
            &endpoint,
            "--output",
        ])
        .arg(&dir)
        .env_remove("HF_TOKEN")
        .env("XDG_CONFIG_HOME", &dir)
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut events = vec![];
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let event: Value = serde_json::from_str(&line.unwrap()).unwrap();
        if event["event"] == "progress" && event["downloaded_bytes"] == 131072 {
            let _ = tx.send(());
        }
        events.push(event);
    }
    server.join().unwrap();
    assert!(child.wait().unwrap().success());
    assert_eq!(events[0]["event"], "discovery_started");
    assert_eq!(events[1]["total_bytes"], 131074);
    assert!(
        events
            .iter()
            .any(|e| e["event"] == "retry" && e["delay_ms"] == 250)
    );
    for (kind, name) in [("file_completed", "get.bin"), ("file_skipped", "skip.bin")] {
        let e = events.iter().find(|e| e["event"] == kind).unwrap();
        let id = e["id"].as_u64().unwrap() as usize;
        assert_eq!(events[1]["files"][id]["remote"], name);
    }
    let summary = events.last().unwrap();
    assert_eq!(summary["event"], "completed");
    assert_eq!(summary["downloaded"], 1);
    assert_eq!(summary["skipped"], 1);
    assert_eq!(summary["failed"], 0);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn fatal_errors_are_structured_and_redacted() {
    let output = Command::new(env!("CARGO_BIN_EXE_wdl"))
        .args([
            "https://invalid.example/path?private=input",
            "--events",
            "jsonl",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(output.stderr.is_empty());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(!stdout.contains("private"));
    let last: Value = serde_json::from_str(stdout.lines().last().unwrap()).unwrap();
    assert_eq!(last["event"], "error");
}

#[test]
fn dataset_transfer_reports_gate_after_public_listing() {
    let dir = std::env::temp_dir().join(format!("wdl-gate-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let tree = r#"[{"type":"file","path":"data/train.parquet","size":10},{"type":"file","path":"README.md","size":1}]"#;
        write!(
            accept(&listener),
            "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{tree}",
            tree.len()
        )
        .unwrap();
        write!(
            accept(&listener),
            "HTTP/1.1 403 Forbidden\r\nX-Error-Code: GatedRepo\r\nContent-Length: 0\r\n\r\n"
        )
        .unwrap();
    });
    let output = Command::new(env!("CARGO_BIN_EXE_wdl"))
        .args([
            "org/data",
            "--repo-type",
            "dataset",
            "--repo-dir",
            "-e",
            "*.md",
            "-y",
            "--endpoint",
            &endpoint,
            "--output",
        ])
        .arg(&dir)
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .env("HF_HOME", &dir)
        .env("XDG_CONFIG_HOME", &dir)
        .output()
        .unwrap();
    assert!(!output.status.success());
    let message = String::from_utf8(output.stderr).unwrap();
    assert!(message.contains("403 Forbidden"), "{message}");
    assert!(message.contains("data/train.parquet"));
    assert!(message.contains(&format!("{endpoint}/datasets/org/data ")));
    assert!(message.contains("request access"));
    server.join().unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn manifests_pin_the_commit_and_distinguish_remote_and_local_snapshots() {
    use sha2::{Digest, Sha256};

    fn respond(listener: &TcpListener, path: &str, status: &str, body: &[u8]) {
        let (mut socket, request) = accept_request(listener);
        assert!(request.starts_with(&format!("GET {path} ")), "{request}");
        write!(
            socket,
            "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .unwrap();
        socket.write_all(body).unwrap();
    }

    let dir = tempfile::tempdir().unwrap();
    let output_dir = dir.path().join("weights");
    std::fs::create_dir(&output_dir).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let header = br#"{"linear.weight":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let model = [
        (header.len() as u64).to_le_bytes().as_slice(),
        header,
        &[0; 4],
    ]
    .concat();
    // An existing file with the new file's size but different contents.
    std::fs::write(output_dir.join("model.safetensors"), vec![1; model.len()]).unwrap();
    let expected_hash = format!("{:x}", Sha256::digest(&model));
    let hash = expected_hash.clone();
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let config = br#"{"architecture":"test"}"#;
    let stale_config = br#"{"architecture":"old!"}"#;
    assert_eq!(config.len(), stale_config.len());
    std::fs::write(output_dir.join("config.json"), stale_config).unwrap();
    let server = thread::spawn(move || {
        use sha1::Sha1;
        let mut digest = Sha1::new();
        digest.update(format!("blob {}\0", config.len()));
        digest.update(config);
        let config_oid = format!("{:x}", digest.finalize());
        let info = format!(r#"{{"sha":"{commit}"}}"#);
        let tree = serde_json::json!([
            {"type":"file", "path":"sub/model.safetensors", "size":model.len(), "lfs":{"oid":hash}},
            {"type":"file", "path":"config.json", "size":config.len(), "oid":config_oid},
        ])
        .to_string();
        // Remote-only, successful local, and failed transfer.
        for attempt in 0..3 {
            respond(
                &listener,
                "/api/models/owner/model/revision/main?expand=sha",
                "200 OK",
                info.as_bytes(),
            );
            respond(
                &listener,
                &format!(
                    "/api/models/owner/model/tree/{commit}?recursive=true&expand=false&limit=1000"
                ),
                "200 OK",
                tree.as_bytes(),
            );
            if attempt == 1 {
                respond(
                    &listener,
                    &format!("/owner/model/resolve/{commit}/sub/model.safetensors"),
                    "200 OK",
                    &model,
                );
                respond(
                    &listener,
                    &format!("/owner/model/resolve/{commit}/config.json"),
                    "200 OK",
                    config,
                );
            } else if attempt == 2 {
                respond(
                    &listener,
                    &format!("/owner/model/resolve/{commit}/sub/model.safetensors"),
                    "404 Not Found",
                    b"",
                );
            }
        }
    });
    let run = |name, flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_wdl"))
            .args([
                "owner/model",
                "--all",
                "-y",
                "-j",
                "1",
                "--quiet",
                "--endpoint",
                &endpoint,
                "--output",
            ])
            .arg(&output_dir)
            .arg("--manifest")
            .arg(dir.path().join(name))
            .args(flags)
            .env_remove("HF_TOKEN")
            .env_remove("HUGGING_FACE_HUB_TOKEN")
            .env("HF_HOME", dir.path())
            .env("XDG_CONFIG_HOME", dir.path())
            .output()
            .unwrap()
    };
    let load = |name| {
        serde_json::from_slice::<Value>(&std::fs::read(dir.path().join(name)).unwrap()).unwrap()
    };

    let remote = run("remote.json", &["--dry-run"]);
    assert!(
        remote.status.success(),
        "{}",
        String::from_utf8_lossy(&remote.stderr)
    );
    let remote = load("remote.json");
    assert_eq!(remote["mode"], "remote");
    assert_eq!(remote["source"]["commit"], commit);
    assert_eq!(
        remote["files"]["sub/model.safetensors"]["remote_sha256"],
        expected_hash
    );
    assert!(
        remote["files"]["sub/model.safetensors"]
            .get("local")
            .is_none()
    );

    let local = run("local.json", &["--events", "jsonl"]);
    assert!(
        local.status.success(),
        "{}",
        String::from_utf8_lossy(&local.stdout)
    );
    let events: Vec<Value> = String::from_utf8(local.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for id in 0..2 {
        let kinds: Vec<_> = events
            .iter()
            .filter(|e| e["id"] == id)
            .map(|e| e["event"].as_str().unwrap())
            .collect();
        assert!(
            kinds.ends_with(&["progress", "verifying", "file_completed"]),
            "{kinds:?}"
        );
    }
    let local = load("local.json");
    let model = &local["files"]["sub/model.safetensors"]["local"];
    assert_eq!(model["path"], "model.safetensors");
    assert_eq!(model["verification"], "sha256");
    assert_eq!(
        model["inspection"]["details"]["tensors"]["linear.weight"]["dtype"],
        "F32"
    );
    let config = &local["files"]["config.json"]["local"];
    assert_eq!(config["verification"], "git_blob");
    assert_eq!(config["inspection"]["details"]["architecture"], "test");

    std::fs::remove_file(output_dir.join("model.safetensors")).unwrap();
    assert!(!run("failed.json", &[]).status.success());
    assert!(!dir.path().join("failed.json").exists());
    server.join().unwrap();
}
