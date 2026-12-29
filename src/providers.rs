//! Route references and normalize provider metadata into a shared download plan.
mod civitai;
mod huggingface;

use crate::{
    cli::{Cli, Repo, RepoType},
    config::Config,
    error::{Error, Result},
    http::Http,
    plan::RemoteFile,
};
use reqwest::{Response, StatusCode};
use serde::Serialize;

pub struct Discovery {
    pub http: Http,
    pub repo: Repo,
    pub files: Vec<RemoteFile>,
    pub source: Option<Source>,
}

#[derive(Serialize)]
#[serde(tag = "provider", rename_all = "snake_case")]
pub enum Source {
    HuggingFace {
        origin: String,
        repository: String,
        repo_type: RepoType,
        requested_revision: String,
        commit: String,
    },
    Civitai {
        origin: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        model_id: Option<u64>,
        version_id: u64,
    },
}

pub async fn discover(cli: &Cli, config: &Config, can_prompt: bool) -> Result<Discovery> {
    // Try provider-specific references before the default OWNER/REPO syntax.
    if let Some(reference) = civitai::parse(&cli.repo.0)? {
        if cli.repo_type != RepoType::Model {
            return Err(Error::Civitai(
                "--repo-type dataset and space require a Hugging Face repository",
            ));
        }
        return civitai::discover(reference, cli, config, can_prompt).await;
    }
    if cli.repo.0.contains("://") {
        return Err(Error::UnsupportedUrl);
    }
    huggingface::discover(cli, config).await
}

#[derive(Clone)]
pub enum Provider {
    HuggingFace(RepoType, Repo),
    Civitai,
}

impl Provider {
    #[cfg(test)]
    pub fn test_hub() -> Self {
        Self::HuggingFace(
            RepoType::Model,
            Repo {
                owner: "owner".into(),
                name: "repo".into(),
            },
        )
    }

    pub fn status_error(
        &self,
        endpoint: &reqwest::Url,
        status: StatusCode,
        subject: &str,
    ) -> Error {
        match self {
            Self::HuggingFace(kind, repo) => {
                huggingface::status_error(endpoint, *kind, repo, status, subject)
            }
            Self::Civitai => civitai::status_error(status),
        }
    }

    pub fn check_download(&self, response: &Response) -> Result<()> {
        match self {
            Self::HuggingFace(..) => Ok(()),
            Self::Civitai => civitai::check_download(response),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[tokio::test]
    async fn rejects_invalid_references_before_connecting() {
        let config = Config::default();
        let cli = Cli::parse_from(["wdl", "https://example.org/models/123"]);
        assert!(matches!(
            discover(&cli, &config, false).await,
            Err(Error::UnsupportedUrl)
        ));
        let cli = Cli::parse_from(["wdl", "civitai:123", "-r", "dev"]);
        assert!(matches!(
            discover(&cli, &config, false).await,
            Err(Error::Civitai(_))
        ));
        let cli = Cli::parse_from(["wdl", "owner/repo/extra"]);
        assert!(matches!(
            discover(&cli, &config, false).await,
            Err(Error::InvalidRepo(_))
        ));
    }

    #[test]
    fn authentication_errors_use_the_selected_provider() {
        let endpoint = reqwest::Url::parse("https://example.org").unwrap();
        let status = StatusCode::FORBIDDEN;
        assert!(matches!(
            Provider::test_hub().status_error(&endpoint, status, "file"),
            Error::Unauthorized(_)
        ));
        assert!(matches!(
            Provider::Civitai.status_error(&endpoint, status, "file"),
            Error::Civitai(_)
        ));
    }
}
