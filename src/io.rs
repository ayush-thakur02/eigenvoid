// SPDX-License-Identifier: MIT
//! Versioned text serialization for small models.
//!
//! The format is deliberately simple and inspectable:
//!
//! ```text
//! gradient-lab model v1
//! kind linear
//! tensor w 2 2 1
//! 1.0e0 2.0e0
//! tensor b 1 1
//! 0.5e0
//! end
//! ```

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::tensor::Tensor;
use crate::{Error, Result};

const HEADER: &str = "gradient-lab model v1";

/// Writes a model with a kind label and named tensors.
pub fn save_model(path: &Path, kind: &str, tensors: &[(&str, &Tensor)]) -> Result<()> {
    validate_label(kind, "kind")?;
    if tensors.is_empty() {
        return Err(Error::input("a model must contain at least one tensor"));
    }
    let file = File::create(path).map_err(|error| Error::Io(error.to_string()))?;
    let mut writer = BufWriter::new(file);
    writeln!(writer, "{}", HEADER).map_err(io_error)?;
    writeln!(writer, "kind {kind}").map_err(io_error)?;
    for (name, tensor) in tensors {
        validate_label(name, "tensor name")?;
        write!(writer, "tensor {name} {}", tensor.rank()).map_err(io_error)?;
        for dimension in tensor.shape() {
            write!(writer, " {dimension}").map_err(io_error)?;
        }
        writeln!(writer).map_err(io_error)?;
        for (index, value) in tensor.data().iter().enumerate() {
            if index > 0 {
                write!(writer, " ").map_err(io_error)?;
            }
            write!(writer, "{value:.17e}").map_err(io_error)?;
        }
        writeln!(writer).map_err(io_error)?;
    }
    writeln!(writer, "end").map_err(io_error)?;
    writer.flush().map_err(io_error)?;
    Ok(())
}

/// Reads a model written by [`save_model`].
pub fn load_model(path: &Path) -> Result<(String, Vec<(String, Tensor)>)> {
    let file = File::open(path).map_err(|error| Error::Io(error.to_string()))?;
    let mut lines = BufReader::new(file).lines();
    let header = next_line(&mut lines)?;
    if header != HEADER {
        return Err(Error::Parse(format!(
            "unexpected header {header:?}; expected {HEADER:?}"
        )));
    }

    let mut kind: Option<String> = None;
    let mut tensors: Vec<(String, Tensor)> = Vec::new();
    let mut saw_end = false;

    while let Some(line) = lines.next() {
        let line = line.map_err(io_error)?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "end" {
            saw_end = true;
            break;
        }
        if let Some(rest) = trimmed.strip_prefix("kind ") {
            if kind.is_some() {
                return Err(Error::Parse("duplicate kind declaration".to_string()));
            }
            let value = rest.trim();
            validate_label(value, "kind")?;
            kind = Some(value.to_string());
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("tensor ") {
            let mut parts = rest.split_whitespace();
            let name = parts
                .next()
                .ok_or_else(|| Error::Parse("tensor is missing a name".to_string()))?;
            validate_label(name, "tensor name")?;
            if tensors.iter().any(|(existing, _)| existing == name) {
                return Err(Error::Parse(format!("duplicate tensor name {name:?}")));
            }
            let rank: usize = parts
                .next()
                .ok_or_else(|| Error::Parse("tensor is missing a rank".to_string()))?
                .parse()
                .map_err(|_| Error::Parse("tensor rank is not an integer".to_string()))?;
            let mut shape = Vec::with_capacity(rank);
            for _ in 0..rank {
                let dimension: usize = parts
                    .next()
                    .ok_or_else(|| {
                        Error::Parse("tensor has fewer dimensions than its rank".to_string())
                    })?
                    .parse()
                    .map_err(|_| Error::Parse("dimension is not an integer".to_string()))?;
                shape.push(dimension);
            }
            if parts.next().is_some() {
                return Err(Error::Parse(
                    "tensor header has more dimensions than its rank".to_string(),
                ));
            }
            let value_line = next_line(&mut lines)?;
            let values: std::result::Result<Vec<f64>, _> = value_line
                .split_whitespace()
                .map(str::parse::<f64>)
                .collect();
            let values = values
                .map_err(|_| Error::Parse("tensor contains a non-numeric value".to_string()))?;
            tensors.push((name.to_string(), Tensor::new(values, shape)?));
            continue;
        }
        return Err(Error::Parse(format!("unrecognized line {trimmed:?}")));
    }

    if !saw_end {
        return Err(Error::Parse("file ended before the end marker".to_string()));
    }
    let kind = kind.ok_or_else(|| Error::Parse("missing kind declaration".to_string()))?;
    if tensors.is_empty() {
        return Err(Error::Parse("model contains no tensors".to_string()));
    }
    Ok((kind, tensors))
}

fn next_line<R: BufRead>(lines: &mut std::io::Lines<R>) -> Result<String> {
    lines
        .next()
        .ok_or_else(|| Error::Parse("unexpected end of file".to_string()))?
        .map_err(io_error)
}

fn validate_label(value: &str, field: &str) -> Result<()> {
    if value.is_empty() || value.chars().any(char::is_whitespace) {
        return Err(Error::input(format!(
            "{field} must be non-empty and contain no whitespace"
        )));
    }
    Ok(())
}

fn io_error(error: std::io::Error) -> Error {
    Error::Io(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temporary_path() -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!("gradient-lab-{nanos}.model"))
    }

    #[test]
    fn round_trip_preserves_values() {
        let path = temporary_path();
        let w = Tensor::new(vec![1.0, -2.5, 3.25, 4.0], vec![2, 2]).unwrap();
        let b = Tensor::new(vec![0.125, -0.5], vec![2]).unwrap();
        save_model(&path, "softmax", &[("w", &w), ("b", &b)]).unwrap();
        let (kind, tensors) = load_model(&path).unwrap();
        assert_eq!(kind, "softmax");
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors[0].0, "w");
        assert!(tensors[0].1.all_close(&w, 0.0));
        assert!(tensors[1].1.all_close(&b, 0.0));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_bad_header() {
        let path = temporary_path();
        std::fs::write(&path, "not a model\n").unwrap();
        assert!(load_model(&path).is_err());
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn rejects_value_count_mismatch() {
        let path = temporary_path();
        std::fs::write(
            &path,
            "gradient-lab model v1\nkind linear\ntensor w 1 2\n1.0\nend\n",
        )
        .unwrap();
        assert!(load_model(&path).is_err());
        let _ = std::fs::remove_file(path);
    }
}
