use crate::error::{Error, Result};
use clap::Parser;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RepoType {
    Model,
    Dataset,
    Space,
}

#[derive(Debug, Clone, Parser)]
#[command(
    name = "wdl",
    version,
    about = "Download Hugging Face repository files and Civitai models directly"
)]
pub struct Cli {
    /// Hugging Face OWNER/REPO, Civitai model ID, civitai:ID or Civitai URL
    pub repo: RepoArg,
    /// Hugging Face repository type (datasets and Spaces select all files by default)
    #[arg(long, value_enum, default_value = "model")]
    pub repo_type: RepoType,
    #[arg(short, long, default_value = ".")]
    pub output: PathBuf,
    /// Use OUTPUT/OWNER/REPO or OUTPUT/civitai/VERSION_ID
    #[arg(long)]
    pub repo_dir: bool,
    #[arg(short = 'r', long, default_value = "main")]
    pub revision: String,
    /// Include files matching pattern or regex (e.g. 'Q4', 'Q4_K_M', '*.gguf')
    #[arg(short = 'i', long)]
    pub include: Vec<String>,
    /// Exclude files matching pattern or regex (e.g. '*.bin', 'Q4_0')
    #[arg(short = 'e', long)]
    pub exclude: Vec<String>,
    /// Include all repository files instead of default model artifacts
    #[arg(long)]
    pub all: bool,
    /// Hugging Face bearer token
    #[arg(short = 't', long, env = "HF_TOKEN", hide_env_values = true)]
    pub token: Option<String>,
    /// Civitai bearer key (also reads CIVITAI_API_KEY or CIVITAI_TOKEN)
    #[arg(long)]
    pub civitai_api_key: Option<String>,
    /// Override the selected provider's API origin
    #[arg(long)]
    pub endpoint: Option<String>,
    #[arg(short = 'j', long, value_parser = parse_positive_usize)]
    pub jobs: Option<usize>,
    /// Concurrent HTTP range requests per file
    #[arg(short = 'p', long, value_parser = parse_positive_usize)]
    pub parts: Option<usize>,
    /// Read settings from this TOML file instead of the default config path
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// Write a JSON snapshot to a new file (with --dry-run, record remote metadata only);
    /// local chat templates are written to a sibling .jinja file
    #[arg(long, value_name = "PATH")]
    pub manifest: Option<PathBuf>,
    #[arg(long)]
    pub dry_run: bool,
    #[arg(long)]
    pub json: bool,
    /// Stream newline-delimited JSON events without prompting
    #[arg(long, value_parser = ["jsonl"], conflicts_with_all = ["json", "interactive"])]
    pub events: Option<String>,
    /// Progress snapshot interval, e.g. 5s or 500ms (default 1s)
    #[arg(long, requires="events", value_parser=parse_interval)]
    pub progress_interval: Option<std::time::Duration>,
    #[arg(long)]
    pub quiet: bool,
    /// Force interactive selection prompt
    #[arg(long)]
    pub interactive: bool,
    /// Non-interactive mode: download all matching files without prompting
    #[arg(short = 'y', long)]
    pub yes: bool,
}

#[derive(Debug, Clone)]
pub struct RepoArg(pub String);
impl std::str::FromStr for RepoArg {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Ok(Self(s.into()))
    }
}
#[derive(Debug, Clone)]
pub struct Repo {
    pub owner: String,
    pub name: String,
}
impl RepoArg {
    pub fn validate(&self) -> Result<Repo> {
        let Some((owner, name)) = self.0.split_once('/') else {
            return Err(Error::InvalidRepo(self.0.clone()));
        };
        if [owner, name].iter().any(|s| {
            s.is_empty()
                || *s == "."
                || s.contains("..")
                || s.contains(['/', '\\', ':'])
                || s.chars().any(char::is_control)
        }) {
            return Err(Error::InvalidRepo(self.0.clone()));
        }
        Ok(Repo {
            owner: owner.into(),
            name: name.into(),
        })
    }
}
impl Repo {
    pub fn full(&self) -> String {
        format!("{}/{}", self.owner, self.name)
    }
}

fn parse_interval(value: &str) -> std::result::Result<std::time::Duration, String> {
    let millis = if let Some(ms) = value.strip_suffix("ms") {
        ms.parse().ok()
    } else {
        value
            .strip_suffix('s')
            .and_then(|v| v.parse::<u64>().ok())
            .and_then(|v| v.checked_mul(1000))
    };
    millis
        .filter(|n| *n > 0)
        .map(std::time::Duration::from_millis)
        .ok_or_else(|| "expected a positive duration like 5s or 500ms".into())
}

fn parse_positive_usize(value: &str) -> std::result::Result<usize, String> {
    match value.parse() {
        Ok(0) | Err(_) => Err("must be a positive integer".into()),
        Ok(value) => Ok(value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn defaults() {
        let c = Cli::try_parse_from(["wdl", "a/b"]).unwrap();
        assert_eq!(c.repo_type, RepoType::Model);
        assert_eq!(c.revision, "main");
        assert_eq!(c.jobs, None);
        assert_eq!(c.parts, None);
        assert_eq!(c.output, PathBuf::from("."));
    }
    #[test]
    fn event_options() {
        let parse = |args: &[&str]| {
            Cli::try_parse_from(["wdl", "a/b"].into_iter().chain(args.iter().copied()))
        };
        assert_eq!(
            parse(&["--events", "jsonl", "--progress-interval", "5s"])
                .unwrap()
                .progress_interval,
            Some(std::time::Duration::from_secs(5))
        );
        assert!(parse(&["--events", "jsonl", "--json"]).is_err());
        assert!(parse(&["--events", "jsonl", "--progress-interval", "0ms"]).is_err());
        assert!(parse(&["--progress-interval", "5s"]).is_err());
    }
    #[test]
    fn rejects_bad_repo() {
        assert!(RepoArg("a/b/c".into()).validate().is_err());
    }
}
