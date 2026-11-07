#[derive(thiserror::Error, Debug, Clone)]
pub enum Error {
    #[error("argument error: {0}")]
    Argument(String),

    #[error("IO error: {0}")]
    Io(String),

    #[error("parse error: {0}")]
    Parse(String),

    #[error("RegEx error: {0}")]
    Regex(#[from] regex::Error),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("request error: {0}")]
    Request(String),

    #[error("other error: {0}")]
    Other(String),
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e.to_string())
    }
}

impl From<yaml_serde::Error> for Error {
    fn from(e: yaml_serde::Error) -> Self {
        Error::Parse(e.to_string())
    }
}

impl From<openjtalk_rs::error::Error> for Error {
    fn from(e: openjtalk_rs::error::Error) -> Self {
        match e {
            openjtalk_rs::error::Error::Argument(msg) => Error::Argument(msg),
            openjtalk_rs::error::Error::Io(msg) => Error::Io(msg),
            openjtalk_rs::error::Error::Tokenizer(msg) => Error::Tokenizer(msg),
            openjtalk_rs::error::Error::Request(msg) => Error::Request(msg),
        }
    }
}
