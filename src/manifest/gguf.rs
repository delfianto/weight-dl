//! Read the GGUF directory and scalar metadata without loading tensor data.
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader, Read},
};

const MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;
const MAX_ENTRIES: u64 = 1_000_000;
const MAX_STRING_BYTES: u64 = 1024 * 1024;
const STRING: u32 = 8;
const ARRAY: u32 = 9;

#[derive(Serialize)]
struct Tensor {
    dimensions: Vec<u64>,
    ggml_type_id: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    ggml_type: Option<&'static str>,
    data_offset: u64,
}

pub(super) fn inspect(mut file: File) -> io::Result<Value> {
    let limit = file.metadata()?.len().min(MAX_HEADER_BYTES);
    let mut prefix = [0; 8];
    file.read_exact(&mut prefix)?;
    if &prefix[..4] != b"GGUF" {
        return Err(invalid("invalid GGUF magic"));
    }
    let version_bytes: [u8; 4] = prefix[4..].try_into().unwrap();
    let (version, big_endian) = match u32::from_le_bytes(version_bytes) {
        version @ (2 | 3) => (version, false),
        _ if u32::from_be_bytes(version_bytes) == 3 => (3, true),
        _ => return Err(invalid("unsupported GGUF version")),
    };
    let mut reader = Header {
        input: BufReader::new(file),
        remaining: limit - 8,
        big_endian,
    };
    let tensor_count = reader.count()?;
    let metadata_count = reader.count()?;
    let mut metadata = BTreeMap::new();
    for _ in 0..metadata_count {
        let key = reader.string()?;
        let kind = reader.number::<4>()? as u32;
        if metadata.insert(key, reader.value(kind)?).is_some() {
            return Err(invalid("duplicate GGUF metadata key"));
        }
    }
    let mut tensors = BTreeMap::new();
    for _ in 0..tensor_count {
        let name = reader.string()?;
        let rank = reader.number::<4>()?;
        if !(1..=4).contains(&rank) {
            return Err(invalid("invalid GGUF tensor rank"));
        }
        let dimensions = (0..rank)
            .map(|_| reader.number::<8>())
            .collect::<io::Result<_>>()?;
        let ggml_type_id = reader.number::<4>()? as u32;
        let tensor = Tensor {
            dimensions,
            ggml_type_id,
            ggml_type: type_name(ggml_type_id),
            data_offset: reader.number::<8>()?,
        };
        if tensors.insert(name, tensor).is_some() {
            return Err(invalid("duplicate GGUF tensor name"));
        }
    }
    Ok(json!({
        "version": version,
        "byte_order": if big_endian { "big" } else { "little" },
        "tensor_count": tensor_count,
        "metadata": metadata,
        "tensors": tensors,
    }))
}

struct Header {
    input: BufReader<File>,
    remaining: u64,
    big_endian: bool,
}

impl Header {
    fn consume(&mut self, bytes: u64) -> io::Result<()> {
        self.remaining = self
            .remaining
            .checked_sub(bytes)
            .ok_or_else(|| invalid("GGUF header exceeds the file or inspection limit"))?;
        Ok(())
    }

    fn skip(&mut self, bytes: u64) -> io::Result<()> {
        self.consume(bytes)?;
        self.input.seek_relative(bytes as i64)
    }

    fn number<const N: usize>(&mut self) -> io::Result<u64> {
        self.consume(N as u64)?;
        let mut bytes = [0; 8];
        Ok(if self.big_endian {
            self.input.read_exact(&mut bytes[8 - N..])?;
            u64::from_be_bytes(bytes)
        } else {
            self.input.read_exact(&mut bytes[..N])?;
            u64::from_le_bytes(bytes)
        })
    }

    fn count(&mut self) -> io::Result<u64> {
        let count = self.number::<8>()?;
        if count > MAX_ENTRIES {
            return Err(invalid("GGUF entry count exceeds the inspection limit"));
        }
        Ok(count)
    }

    fn string(&mut self) -> io::Result<String> {
        let len = self.number::<8>()?;
        if len > MAX_STRING_BYTES {
            return Err(invalid("GGUF string exceeds the inspection limit"));
        }
        self.consume(len)?;
        let mut bytes = vec![0; len as usize];
        self.input.read_exact(&mut bytes)?;
        String::from_utf8(bytes).map_err(|_| invalid("invalid UTF-8 in GGUF header"))
    }

    fn value(&mut self, kind: u32) -> io::Result<Value> {
        Ok(match kind {
            0 => json!(self.number::<1>()?),
            1 => json!(self.number::<1>()? as i8),
            2 => json!(self.number::<2>()?),
            3 => json!(self.number::<2>()? as i16),
            4 => json!(self.number::<4>()?),
            5 => json!(self.number::<4>()? as i32),
            6 => json!(f32::from_bits(self.number::<4>()? as u32)),
            7 => match self.number::<1>()? {
                0 => json!(false),
                1 => json!(true),
                _ => return Err(invalid("invalid GGUF boolean")),
            },
            STRING => json!(self.string()?),
            ARRAY => self.array_summary()?,
            10 => json!(self.number::<8>()?),
            11 => json!(self.number::<8>()? as i64),
            12 => json!(f64::from_bits(self.number::<8>()?)),
            _ => return Err(invalid("unknown GGUF metadata type")),
        })
    }

    fn array_summary(&mut self) -> io::Result<Value> {
        let kind = self.number::<4>()? as u32;
        let count = self.count()?;
        if kind == STRING {
            for _ in 0..count {
                let len = self.number::<8>()?;
                self.skip(len)?;
            }
        } else {
            let width = match kind {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4..=6 => 4,
                10..=12 => 8,
                _ => return Err(invalid("unsupported GGUF array element type")),
            };
            self.skip(count * width)?;
        }
        Ok(json!({"element_type_id": kind, "count": count}))
    }
}

// Values from enum ggml_type. Keep the numeric ID for newer or retired types.
fn type_name(id: u32) -> Option<&'static str> {
    const NAMES: &[&str] = &[
        "F32", "F16", "Q4_0", "Q4_1", "", "", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K",
        "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S",
        "IQ2_S", "IQ4_XS", "I8", "I16", "I32", "I64", "F64", "IQ1_M", "BF16", "", "", "", "TQ1_0",
        "TQ2_0", "", "", "", "MXFP4", "NVFP4", "Q1_0", "Q2_0", "F8_E4M3",
    ];
    if id == 143 {
        return Some("PTQ1_0");
    }
    NAMES
        .get(id as usize)
        .copied()
        .filter(|name| !name.is_empty())
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, Write};

    fn fixture(big_endian: bool) -> Vec<u8> {
        let num = |value: u64, width| {
            if big_endian {
                value.to_be_bytes()[8 - width..].to_vec()
            } else {
                value.to_le_bytes()[..width].to_vec()
            }
        };
        let string = |text: &str| [num(text.len() as u64, 8), text.as_bytes().to_vec()].concat();
        [
            b"GGUF".to_vec(),
            num(3, 4),
            num(1, 8),
            num(2, 8),
            string("general.architecture"),
            num(8, 4),
            string("llama"),
            string("tokenizer.ggml.tokens"),
            num(9, 4),
            num(8, 4),
            num(1, 8),
            string("token"),
            string("blk.0.weight"),
            num(2, 4),
            num(256, 8),
            num(64, 8),
            num(12, 4),
            num(0, 8),
        ]
        .concat()
    }

    #[test]
    fn reads_tensor_directory_after_tokenizer_arrays_in_both_byte_orders() {
        for big_endian in [false, true] {
            let mut file = tempfile::tempfile().unwrap();
            file.write_all(&fixture(big_endian)).unwrap();
            file.rewind().unwrap();
            let report = inspect(file).unwrap();
            assert_eq!(report["metadata"]["general.architecture"], "llama");
            assert_eq!(
                report["metadata"]["tokenizer.ggml.tokens"],
                json!({"count":1,"element_type_id":8})
            );
            assert_eq!(report["tensors"]["blk.0.weight"]["ggml_type"], "Q4_K");
            assert_eq!(
                report["tensors"]["blk.0.weight"]["dimensions"],
                json!([256, 64])
            );
        }
    }

    #[test]
    fn rejects_truncated_metadata() {
        let mut file = tempfile::tempfile().unwrap();
        let bytes = fixture(false);
        file.write_all(&bytes[..bytes.len() - 1]).unwrap();
        file.rewind().unwrap();
        assert_eq!(
            inspect(file).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }
}
