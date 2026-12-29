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
    collections::{BTreeMap, BTreeSet},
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
    let destination = manifest_destination(path)?;
    let companion = companion_path(&destination);
    if companion == destination {
        return Err(Error::OutputConflict(destination.display().to_string()));
    }
    for candidate in [&destination, &companion] {
        let conflict = || Error::OutputConflict(candidate.display().to_string());
        match fs::symlink_metadata(candidate) {
            Ok(_) => return Err(conflict()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.into()),
        }
        for file in plan {
            for planned_path in [&file.destination, &part_path(&file.destination)] {
                let planned = resolved_path(planned_path)?;
                if planned.starts_with(candidate) || candidate.starts_with(&planned) {
                    return Err(conflict());
                }
            }
        }
    }
    Ok(destination)
}

fn manifest_destination(path: &Path) -> Result<PathBuf> {
    let conflict = || Error::OutputConflict(path.display().to_string());
    let name = path.file_name().ok_or_else(conflict)?;
    let parent = resolved_path(path.parent().unwrap())?;
    Ok(parent.join(name))
}

fn companion_path(path: &Path) -> PathBuf {
    path.with_extension("jinja")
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
    let mut templates = BTreeSet::new();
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
            let inspection = inspect::file(&file.destination).map(|mut inspection| {
                extract_chat_templates(&mut inspection, &mut templates);
                inspection
            });
            Some(Local {
                path: local_path,
                size_bytes: metadata.len(),
                verification: match (remote_sha256, &file.download.git_blob_oid) {
                    (Some(_), _) => "sha256",
                    (None, Some(_)) => "git_blob",
                    (None, None) => "size_only",
                },
                inspection,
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
    let template = match templates.len() {
        0 => None,
        1 => templates.into_iter().next(),
        count => return Err(Error::DistinctChatTemplates(count)),
    };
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
    let jinja_temp = if let Some(template) = template {
        let mut jinja = tempfile::NamedTempFile::new_in(parent)?;
        {
            let mut writer = BufWriter::new(jinja.as_file_mut());
            writer.write_all(template.as_bytes())?;
            writer.flush()?;
        }
        Some(jinja)
    } else {
        None
    };
    temp.persist_noclobber(path).map_err(|e| e.error)?;
    if let Some(jinja) = jinja_temp {
        let companion = companion_path(path);
        jinja.persist_noclobber(&companion).map_err(|e| {
            let _ = fs::remove_file(path);
            e.error
        })?;
    }
    Ok(())
}

fn extract_chat_templates(value: &mut Value, templates: &mut BTreeSet<String>) {
    match value {
        Value::Object(map) => {
            for key in ["tokenizer.chat_template", "chat_template"] {
                if matches!(map.get(key), Some(Value::String(_)))
                    && let Some(Value::String(template)) = map.remove(key)
                {
                    templates.insert(template);
                }
            }
            for (key, child) in map.iter_mut() {
                if key != "tensors" {
                    extract_chat_templates(child, templates);
                }
            }
        }
        Value::Array(values) => {
            for child in values {
                extract_chat_templates(child, templates);
            }
        }
        _ => {}
    }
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

    #[test]
    fn separates_gguf_chat_template_into_jinja_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("weights");
        fs::create_dir(&weights).unwrap();
        let model = weights.join("model.gguf");
        let template = "{% for message in messages %}{{ message.content }}{% endfor %}\n";
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        for (key, value) in [
            ("general.architecture", "llama"),
            ("tokenizer.chat_template", template),
        ] {
            let key_len = key.len() as u64;
            let value_len = value.len() as u64;
            bytes.extend_from_slice(&key_len.to_le_bytes());
            bytes.extend_from_slice(key.as_bytes());
            bytes.extend_from_slice(&8u32.to_le_bytes());
            bytes.extend_from_slice(&value_len.to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        fs::write(&model, &bytes).unwrap();
        let manifest = dir.path().join("model.json");
        let plan = [PlannedFile {
            download: Download {
                url: "https://example.org/model.gguf".parse().unwrap(),
                probe_size: false,
                sha256: None,
                git_blob_oid: None,
            },
            remote: "model.gguf".into(),
            size: bytes.len() as u64,
            destination: model,
        }];
        let source = Source::Civitai {
            origin: "https://example.org".into(),
            model_id: None,
            version_id: 1,
        };
        publish(&manifest, source, &plan, &weights, false).unwrap();
        let snapshot: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
        let metadata =
            &snapshot["files"]["model.gguf"]["local"]["inspection"]["details"]["metadata"];
        assert_eq!(metadata["general.architecture"], "llama");
        assert!(metadata.get("tokenizer.chat_template").is_none());
        assert_eq!(
            fs::read_to_string(dir.path().join("model.jinja")).unwrap(),
            template
        );
        assert!(matches!(
            prepare(&manifest, &plan),
            Err(Error::OutputConflict(_))
        ));
        let jinja = dir.path().join("other.jinja");
        fs::write(&jinja, "existing").unwrap();
        assert!(matches!(
            prepare(&dir.path().join("other.json"), &plan),
            Err(Error::OutputConflict(_))
        ));
    }
}
