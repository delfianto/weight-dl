mod cli;
mod config;
mod error;
mod events;
mod http;
mod manifest;
mod plan;
mod providers;
mod transfer;
mod tui;

use clap::Parser;
use cli::Cli;
use error::Result;
use events::Events;
use plan::{build_plan, select_files};
use providers::Discovery;
use serde_json::json;
use std::time::{Duration, Instant};
use tui::prompt_selection;

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let events = Events {
        interval: cli
            .events
            .as_ref()
            .map(|_| cli.progress_interval.unwrap_or(Duration::from_secs(1))),
        id: 0,
    };
    let mut summary = transfer::Summary::default();
    let start = Instant::now();
    let result = run(&cli, events, &mut summary).await;
    if events.interval.is_some() {
        if let Err(error) = &result
            && summary.failed == 0
        {
            events.emit(json!({"event":"error","code":events::code(error)}));
        } else {
            events.emit(json!({
                "event": "completed",
                "downloaded": summary.downloaded,
                "skipped": summary.skipped,
                "failed": summary.failed,
                "dry_run": cli.dry_run,
                "elapsed_seconds": start.elapsed().as_secs_f64()
            }));
        }
    }
    if let Err(error) = result {
        if events.interval.is_none() {
            eprintln!("wdl: {error}");
        }
        std::process::exit(1);
    }
}

async fn run(cli: &Cli, events: Events, summary: &mut transfer::Summary) -> Result<()> {
    let config = config::load(cli.config.as_ref())?;
    config.validate()?;
    let jobs = cli.jobs.or(config.max_download_jobs).unwrap_or(4);
    let parts = cli.parts.or(config.max_parallel_parts_per_job).unwrap_or(8);
    let interactive = tui::can_prompt(cli);
    if events.interval.is_some() {
        events.emit(json!({"event":"discovery_started"}));
    }
    let Discovery {
        http,
        repo,
        files,
        source,
    } = providers::discover(cli, &config, interactive).await?;
    let mut selected = select_files(files, cli)?;
    if interactive && (cli.interactive || (cli.include.is_empty() && selected.len() > 1)) {
        match prompt_selection(&repo, selected)? {
            Some(chosen) if chosen.is_empty() => {
                println!("No files selected.");
                return Ok(());
            }
            Some(chosen) => {
                selected = chosen;
            }
            None => {
                return Ok(());
            }
        }
    }

    let plan = build_plan(&repo, selected, cli)?;
    let snapshot = cli
        .manifest
        .as_ref()
        .zip(source)
        .map(|(path, source)| {
            Ok::<_, error::Error>((manifest::prepare(path, &plan)?, source, plan.clone()))
        })
        .transpose()?;
    if events.interval.is_some() {
        events.plan(&plan)?;
    } else if cli.json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else if !cli.quiet {
        for item in &plan {
            println!("{} -> {}", item.remote, item.destination.display());
        }
    }
    if !cli.dry_run {
        transfer::download_all(
            http,
            plan,
            jobs,
            parts,
            cli.quiet || cli.events.is_some(),
            events,
            summary,
        )
        .await?;
    }
    if let Some((path, source, files)) = snapshot {
        manifest::write(path, source, files, cli.output.clone(), cli.dry_run).await?;
    }
    Ok(())
}
