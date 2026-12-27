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
    let (socket, _) = listener.accept().unwrap();
    for line in BufReader::new(&socket).lines() {
        if line.unwrap().is_empty() {
            break;
        }
    }
    socket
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
