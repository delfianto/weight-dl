//! Hugging Face tree discovery and resolve URLs.
use super::{Discovery, Provider, Source};
use crate::{
    cli::{Cli, Repo, RepoType},
    config::{self, Config},
    error::{Error, Result},
    http::Http,
    plan::{Download, RemoteFile, is_artifact},
};
use reqwest::{StatusCode, Url, header::LINK};
use serde::Deserialize;
use std::collections::HashSet;

#[derive(Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    size: Option<u64>,
    oid: Option<String>,
    lfs: Option<TreeLfs>,
}

#[derive(Deserialize)]
struct TreeLfs {
    oid: Option<String>,
}

#[derive(Deserialize)]
struct RevisionInfo {
    sha: String,
}

fn object_id(value: &str, length: usize) -> bool {
    value.len() == length && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

async fn resolve_revision(
    http: &Http,
    kind: RepoType,
    repo: &Repo,
    revision: &str,
) -> Result<String> {
    let mut url = repo_url(&http.endpoint, kind, repo, true);
    url.path_segments_mut()
        .unwrap()
        .extend(["revision", revision]);
    url.query_pairs_mut().append_pair("expand", "sha");
    let response = http.get(url).send().await?;
    if !response.status().is_success() {
        return Err(http.status_error(response.status(), &repo.full()));
    }
    let RevisionInfo { sha } = response.json().await?;
    if !object_id(&sha, 40) && !object_id(&sha, 64) {
        return Err(Error::InvalidHubCommit);
    }
    Ok(sha.to_ascii_lowercase())
}

fn repo_url(endpoint: &Url, kind: RepoType, repo: &Repo, api: bool) -> Url {
    let mut url = endpoint.clone();
    url.set_path("");
    let namespace = match kind {
        RepoType::Model => "models",
        RepoType::Dataset => "datasets",
        RepoType::Space => "spaces",
    };
    {
        // Http::connect accepts only HTTP(S) origins.
        let mut path = url.path_segments_mut().expect("HTTP endpoint");
        if api {
            path.push("api");
        }
        if api || kind != RepoType::Model {
            path.push(namespace);
        }
        path.push(&repo.owner).push(&repo.name);
    }
    url
}

fn api_url(endpoint: &Url, kind: RepoType, repo: &Repo, revision: &str) -> Url {
    let mut u = repo_url(endpoint, kind, repo, true);
    u.path_segments_mut().unwrap().push("tree").push(revision);
    u.query_pairs_mut()
        .append_pair("recursive", "true")
        .append_pair("expand", "false")
        .append_pair("limit", "1000");
    u
}

pub(super) fn status_error(
    endpoint: &Url,
    kind: RepoType,
    repo: &Repo,
    status: StatusCode,
    subject: &str,
) -> Error {
    match status {
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            let page = repo_url(endpoint, kind, repo, false);
            let hint = if status == StatusCode::UNAUTHORIZED {
                "Check for a missing or expired token. --token, HF_TOKEN and huggingface_token in wdl.toml override the hf auth login cache."
            } else {
                "Check that your token has read access and belongs to the approved account."
            };
            Error::Unauthorized(format!(
                "Hub returned {status} for `{subject}`. {hint} If gated, sign in at {page} to accept the terms or request access. Retry after approval."
            ))
        }
        StatusCode::NOT_FOUND => Error::NotFound(subject.into()),
        StatusCode::TOO_MANY_REQUESTS => Error::RateLimited,
        _ => Error::Http {
            status,
            message: subject.to_owned(),
        },
    }
}

pub(super) async fn discover(cli: &Cli, config: &Config) -> Result<Discovery> {
    let repo = cli.repo.validate()?;
    let token = config::resolve_token(cli.token.as_deref(), config);
    let endpoint = cli.endpoint.as_deref();
    let http = Http::connect(
        endpoint.unwrap_or("https://huggingface.co"),
        token,
        Provider::HuggingFace(cli.repo_type, repo.clone()),
    )?;
    let source = if cli.manifest.is_some() {
        Some(Source::HuggingFace {
            origin: http.endpoint.origin().ascii_serialization(),
            repository: repo.full(),
            repo_type: cli.repo_type,
            requested_revision: cli.revision.clone(),
            commit: resolve_revision(&http, cli.repo_type, &repo, &cli.revision).await?,
        })
    } else {
        None
    };
    let revision = match &source {
        Some(Source::HuggingFace { commit, .. }) => commit,
        _ => &cli.revision,
    };
    let mut next = api_url(&http.endpoint, cli.repo_type, &repo, revision);
    let mut visited = HashSet::new();
    let mut files = Vec::new();
    loop {
        if next.origin() != http.endpoint.origin() || !visited.insert(next.clone()) {
            return Err(Error::InvalidPagination);
        }
        let response = http.get(next.clone()).send().await?;
        let status = response.status();
        if !status.is_success() {
            return Err(http.status_error(status, &repo.full()));
        }
        let link = response
            .headers()
            .get(LINK)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let entries: Vec<TreeEntry> = response.json().await?;
        for entry in entries.into_iter().filter(|e| e.kind == "file") {
            if !crate::plan::safe_path(&entry.path) {
                return Err(Error::UnsafePath(entry.path));
            }
            let is_lfs = entry.lfs.is_some();
            files.push(RemoteFile {
                download: Download {
                    url: file_url(&http.endpoint, cli.repo_type, &repo, revision, &entry.path),
                    sha256: entry
                        .lfs
                        .and_then(|lfs| lfs.oid)
                        .filter(|oid| source.is_some() && object_id(oid, 64))
                        .map(|oid| oid.to_ascii_lowercase()),
                    git_blob_oid: entry
                        .oid
                        .filter(|oid| {
                            source.is_some()
                                && !is_lfs
                                && (object_id(oid, 40) || object_id(oid, 64))
                        })
                        .map(|oid| oid.to_ascii_lowercase()),
                    probe_size: entry.size.is_none(),
                },
                selected_by_default: cli.repo_type != RepoType::Model || is_artifact(&entry.path),
                path: entry.path,
                size: entry.size.unwrap_or_default(),
            });
        }
        let Some(link) = link.and_then(|l| next_link(&l)) else {
            break;
        };
        next = next.join(&link).map_err(|_| Error::InvalidPagination)?;
    }
    Ok(Discovery {
        http,
        repo,
        files,
        source,
    })
}

fn file_url(endpoint: &Url, kind: RepoType, repo: &Repo, revision: &str, path: &str) -> Url {
    let mut u = repo_url(endpoint, kind, repo, false);
    let mut s = u.path_segments_mut().unwrap();
    s.push("resolve");
    s.push(revision);
    for part in path.split('/') {
        s.push(part);
    }
    drop(s);
    u
}

fn next_link(link: &str) -> Option<String> {
    link.split(',').find_map(|part| {
        if part.contains("rel=\"next\"") || part.contains("rel=next") {
            part.split('<').nth(1)?.split('>').next().map(str::to_owned)
        } else {
            None
        }
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_revision_and_remote_path_segments() {
        let endpoint = Url::parse("https://example.org").unwrap();
        let repo = Repo {
            owner: "a".into(),
            name: "b".into(),
        };
        assert_eq!(
            file_url(
                &endpoint,
                RepoType::Model,
                &repo,
                "refs/pr/1",
                "dir/a #1.gguf"
            )
            .as_str(),
            "https://example.org/a/b/resolve/refs%2Fpr%2F1/dir/a%20%231.gguf"
        );
    }

    #[test]
    fn namespaces_tree_downloads_and_access_pages() {
        let endpoint = Url::parse("https://example.org").unwrap();
        let repo = crate::cli::RepoArg("org/project".into())
            .validate()
            .unwrap();
        for (kind, namespace, prefix) in [
            (RepoType::Model, "models", ""),
            (RepoType::Dataset, "datasets", "datasets/"),
            (RepoType::Space, "spaces", "spaces/"),
        ] {
            assert_eq!(
                api_url(&endpoint, kind, &repo, "refs/pr/2").path(),
                format!("/api/{namespace}/org/project/tree/refs%2Fpr%2F2")
            );
            let page = format!("https://example.org/{prefix}org/project");
            assert_eq!(
                file_url(&endpoint, kind, &repo, "main", "dir/a b").as_str(),
                format!("{page}/resolve/main/dir/a%20b")
            );
            let error = status_error(
                &endpoint,
                kind,
                &repo,
                StatusCode::UNAUTHORIZED,
                "org/project",
            )
            .to_string();
            assert!(error.contains("401") && error.contains("wdl.toml"));
            assert!(error.contains(&page));
        }
    }

    #[test]
    fn parses_next_link() {
        assert_eq!(
            next_link("<x?cursor=a>; rel=\"next\""),
            Some("x?cursor=a".into())
        );
    }
}
