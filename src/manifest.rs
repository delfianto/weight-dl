//! Stable, opt-in snapshots of a selected download plan and its local files.
mod gguf;
mod inspect;

use crate::{
    error::{Error, Result},
    plan::{PlannedFile, part_path},
    providers::Source,
};
use serde::Serialize;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    io::{self, BufWriter, Write},
    path::{Component, Path, PathBuf},
};

#[derive(Serialize)]
struct Manifest<'a> {
    schema_version: u32,
    source: Source,
    mode: &'static str,
    files: BTreeMap<&'a str, Entry<'a>>,
}

#[derive(Serialize)]
struct Entry<'a> {
    remote_size_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    git_blob_oid: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    remote_sha256: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    local: Option<Local<'a>>,
}

#[derive(Serialize)]
struct Local<'a> {
    path: &'a str,
    size_bytes: u64,
    verification: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    inspection: Option<Value>,
}

pub fn prepare(path: &Path, plan: &[PlannedFile]) -> Result<PathBuf> {
    let conflict = || Error::OutputConflict(path.display().to_string());
    let name = path.file_name().ok_or_else(conflict)?;
    let parent = resolved_path(path.parent().unwrap())?;
    let destination = parent.join(name);
    match fs::symlink_metadata(&destination) {
        Ok(_) => return Err(conflict()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    for file in plan {
        for path in [&file.destination, &part_path(&file.destination)] {
            let planned = resolved_path(path)?;
            if planned.starts_with(&destination) || destination.starts_with(&planned) {
                return Err(conflict());
            }
        }
    }
    Ok(destination)
}

// Resolve existing ancestors so aliases of an output directory are checked too.
fn resolved_path(path: &Path) -> io::Result<PathBuf> {
    let absolute = std::path::absolute(if path.as_os_str().is_empty() {
        Path::new(".")
    } else {
        path
    })?;
    let mut resolved = PathBuf::new();
    for part in absolute.components() {
        match part {
            Component::ParentDir => {
                resolved.pop();
            }
            Component::Normal(name) => {
                resolved.push(name);
                match resolved.canonicalize() {
                    Ok(existing) => resolved = existing,
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
            part => resolved.push(part),
        }
    }
    Ok(resolved)
}

pub async fn write(
    path: PathBuf,
    source: Source,
    plan: Vec<PlannedFile>,
    output: PathBuf,
    dry_run: bool,
) -> Result<()> {
    tokio::task::spawn_blocking(move || publish(&path, source, &plan, &output, dry_run))
        .await
        .map_err(io::Error::other)?
}

fn publish(
    path: &Path,
    source: Source,
    plan: &[PlannedFile],
    output: &Path,
    dry_run: bool,
) -> Result<()> {
    let mut files = BTreeMap::new();
    for file in plan {
        let remote_sha256 = file.download.sha256.as_deref();
        let local = if dry_run {
            None
        } else {
            let relative = file
                .destination
                .strip_prefix(output)
                .expect("planned output path");
            let local_path = relative.to_str().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 manifest path")
            })?;
            let metadata = fs::symlink_metadata(&file.destination)?;
            if !metadata.is_file() {
                return Err(Error::OutputConflict(
                    file.destination.display().to_string(),
                ));
            }
            Some(Local {
                path: local_path,
                size_bytes: metadata.len(),
                verification: match (remote_sha256, &file.download.git_blob_oid) {
                    (Some(_), _) => "sha256",
                    (None, Some(_)) => "git_blob",
                    (None, None) => "size_only",
                },
                inspection: inspect::file(&file.destination),
            })
        };
        files.insert(
            file.remote.as_str(),
            Entry {
                remote_size_bytes: (!file.download.probe_size).then_some(file.size),
                git_blob_oid: file.download.git_blob_oid.as_deref(),
                remote_sha256,
                local,
            },
        );
    }
    let snapshot = Manifest {
        schema_version: 1,
        source,
        mode: if dry_run { "remote" } else { "local" },
        files,
    };
    let parent = path.parent().expect("absolute manifest path");
    fs::create_dir_all(parent)?;
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    {
        let mut writer = BufWriter::new(temp.as_file_mut());
        serde_json::to_writer_pretty(&mut writer, &snapshot)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    temp.persist_noclobber(path).map_err(|e| e.error)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::Download;

    #[test]
    fn rejects_existing_manifest_and_planned_paths() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("new/model.bin");
        let plan = [PlannedFile {
            download: Download {
                url: "https://example.org/file".parse().unwrap(),
                probe_size: false,
                sha256: None,
                git_blob_oid: None,
            },
            remote: "model.bin".into(),
            size: 1,
            destination: target.clone(),
        }];
        for path in [
            target.clone(),
            part_path(&target),
            target.join("manifest.json"),
            dir.path().join("new"),
        ] {
            assert!(matches!(
                prepare(&path, &plan),
                Err(Error::OutputConflict(_))
            ));
        }
        let manifest = dir.path().join("manifest.json");
        fs::write(&manifest, "previous snapshot").unwrap();
        assert!(matches!(
            prepare(&manifest, &plan),
            Err(Error::OutputConflict(_))
        ));
        assert_eq!(fs::read_to_string(manifest).unwrap(), "previous snapshot");
    }
}
