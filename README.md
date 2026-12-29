# weight-dl

`wdl` downloads Hugging Face models, datasets and Spaces, plus Civitai models,
directly into the directory where you want to use them.

## Design goals

- **High throughput.** In the maintainer's setup, `wdl` saturated a 250 Mbps
  uplink with the default settings. If you have bandwidth to spare, try
  increasing `-p` for more parallel requests per large file or `-j` to
  download more files at once.
- **Ease of use for people and LLM agents.** In a terminal, give `wdl` a
  repository name or model URL, choose files interactively, and follow the
  progress bars. Agents can preview the plan with `--dry-run --json` and
  [stream progress](#streaming-progress-for-agents) with `--events jsonl`
  without prompting or polling.
- **Single-binary simplicity.** One Rust executable handles both providers.
  Configuration is optional. By default, `wdl` writes ordinary files into a
  single directory without creating a separate cache, symlinks, or manifests.

## Install

### Build from source

Source builds require Rust 1.100.1 or later.

```sh
git clone https://github.com/delfianto/weight-dl.git
cd weight-dl
cargo install --path .
# or: just install
```

### Arch Linux (x86_64)

Download the x86_64 package from [GitHub Releases](https://github.com/delfianto/weight-dl/releases/latest).
From the download directory, run the following command with the downloaded filename.

```sh
sudo pacman -U "./weight-dl-<version>-1-x86_64.pkg.tar.zst"
```

The package installs `/usr/bin/wdl`. To build it yourself, check out the matching
tag and run `makepkg -si` in the `arch/` directory.

## Usage

### Hugging Face

```sh
wdl black-forest-labs/FLUX.1-dev-FP8
# writes ./flux1-dev-fp8.safetensors
```

For model repositories (the default), wdl selects `.safetensors`, `.gguf`, `.bin`, `.pt`, `.pth`, `.ckpt`,
and `.onnx` files, plus shard index companions such as
`.safetensors.index.json`, and writes their basenames into the output directory.

```sh
wdl org/model -o models -r main -j 8 -p 8
wdl org/model --all --repo-dir -o models
wdl org/model -i Q4           # downloads all matching Q4 GGUFs
wdl org/model -i Q4_K_M       # downloads only that specific quant
wdl org/model -i 'weights/**' -e '*.json'
wdl org/model -y              # bypass interactive selection prompt
wdl org/private-model -t "$HF_TOKEN"
```

When running `wdl org/model` interactively without `--include`, an interactive
TUI selection prompt lets you choose which files to download.

`--all` selects every file. `--include` and `--exclude` match remote relative
paths using glob, substring, or regex patterns (excludes win). Flat output
refuses basename collisions; use `--repo-dir` to write to
`<output>/<owner>/<repo>/` while preserving remote directories. Use `-y` /
`--yes` to skip interactive selection and download all matching artifacts.

#### Datasets and Spaces

Pass `--repo-type dataset` or `--repo-type space` with the same `OWNER/REPO`
syntax. Both select all files by default, including documentation and code.
Use `--repo-dir` to preserve directories and `--dry-run` to preview large datasets.

```sh
wdl org/dataset --repo-type dataset --repo-dir --dry-run
wdl org/dataset --repo-type dataset --repo-dir -i '*.parquet' -e 'test/**'
wdl org/demo --repo-type space --repo-dir -o spaces
```

These commands download files as stored in the repository. They do not run
Space code or convert dataset formats. Use separate output roots if different
repository types share an owner and name.

#### Authentication and gated repositories

Authentication resolves in order: `--token`, `HF_TOKEN` (or legacy
`HUGGING_FACE_HUB_TOKEN`), `huggingface_token` in `wdl.toml`, and the official
Hugging Face CLI token file (`$HF_TOKEN_PATH`, `$HF_HOME/token`,
`$XDG_CACHE_HOME/huggingface/token`, or `~/.cache/huggingface/token`). Use
`--endpoint` for a compatible Hub endpoint. Downloads resume from local `.part`
files when the server validates byte ranges, and completed same-size files are
skipped.

- **401** — Check for a missing or expired token. To use your existing
  `hf auth login` session, remove a stale `huggingface_token` from
  `~/.config/wdl.toml` and clear any token overrides.
- **403** — Check token read permissions. For a gated repository, open the
  repository link in the error while signed in as the token's owner. Accept
  the terms or request access and retry after approval. A successful
  `--dry-run` only confirms that the file listing was accessible.

### Model manifests

Use `--manifest PATH` to save a pretty-printed JSON snapshot of the selected
files. JSON works with ordinary diffs, `jq`, and local LLM tools. The snapshot
has a schema version and uses remote paths as sorted keys. Give each snapshot
a new path so you can keep a history of revisions.

Local inspection extracts chat templates instead of embedding them as escaped
JSON strings. A GGUF `tokenizer.chat_template` (or a `chat_template` string in
inspected JSON metadata) is removed from the JSON and written to a sibling
`.jinja` file named after the manifest: `before.json` produces
`before.jinja`. The companion is written atomically with the JSON. If no
template is present, no `.jinja` file is created. Selected files in one
snapshot must agree on the template; multiple distinct templates fail the
snapshot.

```sh
wdl org/model -y --repo-dir -o models --manifest before.json
wdl org/model -y --repo-dir -o models --dry-run --quiet --manifest current.json

# Compare origin, revision, and remote files using the same selection.
diff -u <(jq -S '{source, files: (.files | map_values(del(.local)))}' before.json) \
        <(jq -S '{source, files: (.files | map_values(del(.local)))}' current.json)

# Inspect one local file by its repository path.
jq '.files["model.safetensors"].local.inspection.details' before.json
sed -n '1,80p' before.jinja
```

Hugging Face snapshots record the requested revision and resolve it to a
commit before listing or downloading files. Compare `remote_sha256` for LFS
weights and `git_blob_oid` for Git files to detect changes even when sizes
match. Civitai snapshots record the version ID and any published SHA-256.
With `--dry-run`, wdl writes the requested snapshot using provider metadata
only. To compare tensor layouts across revisions, take two local snapshots
and compare the entries under `local.inspection`.

A local snapshot is published atomically after every selected transfer
succeeds or is skipped. Paths under `local.path` are relative to `--output`.
When a provider publishes a usable digest, wdl reads the file to verify it,
including same-size files that are already present. Entries with
`verification: "size_only"` have only a size check.

- **SafeTensors** includes header metadata and tensor names, dtypes, shapes,
  and byte offsets relative to the tensor data.
- **GGUF v2/v3** includes scalar metadata, array types and counts, and the tensor
  directory with dimensions in GGUF order, quantization types, and offsets.
- **Selected model configuration and shard index JSON** is embedded. Use
  `--all` or include config files explicitly if you want architecture settings
  from a repository's config alongside the weights.

Tensor inspection reads headers without loading tensor values or executing
model code. Inspection errors on supported formats appear in the entry.
Other formats get a file inventory. Treat embedded metadata as untrusted
repository content when feeding a manifest to an agent.

### Civitai

Use a numeric model ID or a model page to download the primary file from the
first listed version. If no file is marked primary, wdl uses the first file.
Pin a version with a `modelVersionId` link, a version API URL, or a direct
download link. Both `civitai.red` and `civitai.com` links work.

```sh
wdl civitai:12345 -o models/loras
wdl 12345 --all --dry-run --json
wdl 'https://civitai.com/models/12345?modelVersionId=67890' -o models
wdl https://civitai.red/api/v1/model-versions/67890 -i '*.gguf'
wdl https://civitai.com/api/download/models/67890 --repo-dir
```

Use `--all`, `--include`, or `--interactive` to select other files from the
version. Exclusions still win. A direct download link targets one file and
its query must match a unique published variant. By default files go directly
into the output directory. `--repo-dir` adds `civitai/<version-id>/`.

Civitai authentication uses `--civitai-api-key`, then `CIVITAI_API_KEY`,
`CIVITAI_TOKEN`, then `civitai_api_key` in `wdl.toml`. Keep keys out of URLs.
Hugging Face credentials are separate. Metadata requests start at
`https://civitai.red` and can fall back to `https://civitai.com` on connection
or server errors. Set `--endpoint` or `CIVITAI_BASE_URL` to use a single
trusted API origin that will receive the Civitai key.

Dry runs use metadata only, so sizes are estimates. For transfers, wdl
checks the exact byte count with a range request and uses the same parallel
downloads and `.part` resume logic as Hugging Face. When Civitai publishes
a SHA-256 digest, wdl verifies it before skipping an existing file or
renaming a completed download.

### Transfer behavior

Both providers share the same output checks. Before downloading, wdl checks
that no planned file overlaps another file, its temporary `.part` path, or
a directory it needs. Use a trusted output directory. Existing destinations
and partial files must be regular files.

A resumed response must match the requested start, end and total byte count.
If a connection breaks midway through a range, wdl requests just the missing
suffix and validates its range again. A server that ignores a range can serve
a fresh download in one stream. When resuming, wdl leaves the existing prefix
intact and reports an error instead.

Use `-p` to tune requests per file and `-j` to tune concurrent files. Parallel
downloads share 32 buffer slots across all jobs. Each slot holds one range
(usually up to 16 MiB). If an earlier request stalls, wdl can read ahead by
two ranges per file within that budget. For lower memory use, try `-p 1`.

Writes stay in file order so a `.part` always contains a contiguous prefix.
When a digest is available, wdl reads back completed writes while later
ranges download. It checks the resumed prefix too. Leave the output files
untouched during the transfer. The final name appears only after the writes
and any digest check succeed.

### Streaming progress for agents

```sh
wdl owner/model --events jsonl
wdl owner/model --events jsonl --progress-interval 5s
```

Read stdout one line at a time. Each line is a flushed JSON object. Event mode
disables prompts and terminal bars, works with `--quiet`, and conflicts with
`--interactive` and `--json`. Use `--json` alone for the existing single plan.
Supply a positive integer in seconds or milliseconds for the snapshot interval.
The default is 1s per active file. Lifecycle events are immediate.

```jsonl
{"event":"discovery_started"}
{"event":"plan","files":[{"id":0,"remote":"model.bin","destination":"./model.bin","size":8000000}],"total_bytes":8000000}
{"event":"file_started","id":0,"name":"model.bin","total_bytes":8000000,"resumed_bytes":2000000}
{"event":"progress","id":0,"downloaded_bytes":5000000,"total_bytes":8000000,"bytes_per_sec":3000000,"eta_seconds":1}
{"event":"progress","id":0,"downloaded_bytes":8000000,"total_bytes":8000000,"bytes_per_sec":3000000,"eta_seconds":0}
{"event":"file_completed","id":0,"bytes":8000000}
{"event":"completed","downloaded":1,"skipped":0,"failed":0,"dry_run":false,"elapsed_seconds":2.1}
```

- Match interleaved events by plan `id`. Unknown sizes and totals are `null`
  until probed. A dry run ends after the plan with a zero-count summary.
- Replace each file's previous byte count with `downloaded_bytes`. It includes
  the resumed prefix and data buffered for ordered writes.
  The average rate excludes the prefix. ETA is `null` without a rate.
- `retry` gives the request's `attempt` and `delay_ms`. A final progress
  snapshot can precede `verifying` (the file digest check) and the atomic rename.
  Wait for `file_completed` or `file_skipped` before using a file.
- `file_failed` carries an error `code`. Other files continue. The final
  `completed` counts include failures. A fatal setup error ends with `error`
  and a code. Check the exit status and require a successful summary.
  Argument parsing errors go to stderr before streaming begins.

## Configuration

By default wdl reads `$XDG_CONFIG_HOME/wdl.toml` or, when `XDG_CONFIG_HOME`
is unset, `~/.config/wdl.toml`. A missing default file is fine. Pass
`--config /path/to/file.toml` to use a specific file.

```toml
# Defaults for downloads that do not pass -j.
max_download_jobs = 4

# Concurrent HTTP range requests per model file (when -p is omitted). Default: 8.
max_parallel_parts_per_job = 8

# Used when neither --token nor HF_TOKEN is provided.
huggingface_token = "hf_..."
```

Run `wdl --help` for the complete command reference.

## Development

`src/providers.rs` routes references to `huggingface.rs` or `civitai.rs`.
Each provider returns a `Discovery` with its HTTP client, repository layout
and candidate files.
`http.rs` scopes credentials to the configured origin. `plan.rs` applies
selection and checks output paths. `transfer.rs` schedules files and handles
completion. Its `request` module handles retries and response validation.
`parallel` orders concurrent ranges, `writer` reuses buffers for sequential
writes, and `verify` checks the data on disk.

### Adding a provider

1. Add a module under `src/providers/` that parses its references, resolves
   metadata and returns a `Discovery`. Set each file's download URL, default
   selection, optional SHA-256 and whether the size needs an HTTP probe.
2. Register the module and its `Provider` variant in `src/providers.rs`.
   Route its references before the Hugging Face fallback and handle its
   HTTP statuses and download response checks in the two match expressions.
3. Add offline tests for routing, invalid references and file selection.
   Keep provider credentials separate and download URLs out of JSON plans.

### Verification

Run the offline checks with

```sh
just full-gate
```

Optional live discovery tests use public Hub metadata only—never model downloads:

```sh
just test --integration
```
