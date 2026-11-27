// SPDX-License-Identifier: MIT
#![forbid(unsafe_code)]
//! `gradient-lab` is a small, dependency-free automatic differentiation engine
//! with classical machine-learning models built on top of it.
//!
//! The core is a reverse-mode tape: every operation appends a node to a
//! [`Graph`], and [`Graph::backward`] walks the tape in reverse topological
//! order to accumulate gradients. Models deliberately stay small so the
//! mathematics remains inspectable.

pub mod graph;
pub mod io;
pub mod kmeans;
pub mod models;
pub mod optim;
pub mod rng;
pub mod tensor;

use std::fmt;

/// Errors returned by the library. All public entry points return [`Result`].
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// A tensor shape was invalid, incompatible, or overflowed.
    Shape(String),
    /// A caller supplied an invalid argument or malformed data.
    InvalidInput(String),
    /// A filesystem operation failed.
    Io(String),
    /// A serialized file could not be parsed.
    Parse(String),
}

impl Error {
    pub fn shape(message: impl Into<String>) -> Self {
        Self::Shape(message.into())
    }

    pub fn input(message: impl Into<String>) -> Self {
        Self::InvalidInput(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(message) => write!(f, "shape error: {message}"),
            Error::InvalidInput(message) => write!(f, "invalid input: {message}"),
            Error::Io(message) => write!(f, "io error: {message}"),
            Error::Parse(message) => write!(f, "parse error: {message}"),
        }
    }
}

impl std::error::Error for Error {}

/// Convenience result type used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;
