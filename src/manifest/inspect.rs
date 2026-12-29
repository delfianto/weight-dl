use super::gguf;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader, Read},
    path::Path,
};

const MAX_SAFETENSORS_HEADER: u64 = 100_000_000;
const MAX_JSON_COMPANION: u64 = 16 * 1024 * 1024;

pub(super) fn file(path: &Path) -> Option<Value> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    let (format, parser): (&str, fn(File) -> io::Result<Value>) = if name.ends_with(".safetensors")
    {
        ("safetensors", safetensors)
    } else if name.ends_with(".gguf") {
        ("gguf", gguf::inspect)
    } else if name.ends_with(".safetensors.index.json") || name.ends_with(".bin.index.json") {
        ("shard_index", json_companion)
    } else if matches!(
        name.as_str(),
        "config.json" | "generation_config.json" | "adapter_config.json" | "model_index.json"
    ) {
        ("model_config", json_companion)
    } else {
        return None;
    };
    Some(match File::open(path).and_then(parser) {
        Ok(details) => json!({"format": format, "details": details}),
        Err(e) => json!({"format": format, "error": e.to_string()}),
    })
}

fn json_companion(file: File) -> io::Result<Value> {
    if file.metadata()?.len() > MAX_JSON_COMPANION {
        return Err(invalid("JSON companion exceeds the inspection limit"));
    }
    serde_json::from_reader(BufReader::new(file.take(MAX_JSON_COMPANION + 1))).map_err(json_error)
}

#[derive(Deserialize, Serialize)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

fn safetensors(mut file: File) -> io::Result<Value> {
    let mut length = [0; 8];
    file.read_exact(&mut length)?;
    let length = u64::from_le_bytes(length);
    let payload = file.metadata()?.len().saturating_sub(8);
    if length > MAX_SAFETENSORS_HEADER || length > payload {
        return Err(invalid(
            "SafeTensors header length exceeds the file or inspection limit",
        ));
    }
    let mut header = vec![0; length as usize];
    file.read_exact(&mut header)?;
    if header.first() != Some(&b'{') {
        return Err(invalid("expected a SafeTensors JSON header"));
    }
    let mut fields: BTreeMap<String, Value> =
        serde_json::from_slice(&header).map_err(json_error)?;
    let metadata: Option<BTreeMap<String, String>> = fields
        .remove("__metadata__")
        .map(serde_json::from_value)
        .transpose()
        .map_err(json_error)?;
    let mut tensors = BTreeMap::new();
    for (name, value) in fields {
        let tensor: Tensor = serde_json::from_value(value).map_err(json_error)?;
        let [start, end] = tensor.data_offsets;
        if start > end || end > payload - length {
            return Err(invalid("SafeTensors data offsets exceed the payload"));
        }
        tensors.insert(name, tensor);
    }
    Ok(json!({"tensor_count": tensors.len(), "metadata": metadata, "tensors": tensors}))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn json_error(_: serde_json::Error) -> io::Error {
    invalid("invalid JSON metadata")
}
