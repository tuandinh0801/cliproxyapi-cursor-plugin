# CLIProxyAPI Cursor Plugin

Connect Cursor to CLIProxyAPI with streaming, images, tool calls and quota reporting.
Uses CPA's global proxy and request logging. Native Go plugin; no Node.js runtime required.

Maintained fork of [spancerxing/cliproxyapi-cursor-plugin](https://github.com/spancerxing/cliproxyapi-cursor-plugin) keeping plugin ID `spx-cursor` as a drop-in replacement for existing CPA deployments.

[中文说明](README_CN.md)

## What's new in v0.2.0

- **Parked HTTP/2 tool-call continuations**: parks open `/agent.v1.AgentService/Run` streams across tool turns and feeds `ExecClientMessage` tool results directly into the active stream, cutting multi-step tool-loop latency and avoiding fresh run cold starts.
- **Native Anthropic `/v1/messages` & `/v1/messages/count_tokens`**: first-class Claude format support (`executor_input_formats`/`executor_output_formats` include `claude`), preserving thinking signatures and fixing CPA `adaptive` -> `xhigh` reasoning effort mismatches, plus fast local `executor.count_tokens`.
- **Cross-turn `ConversationCheckpointUpdate` resume**: caches server checkpoints and resumes multi-turn conversations via `ResumeAction` for high prompt-cache hit rates.
- **`emit_model_call_usage` (`f31`) early finish & real usage reporting**: surfaces Cursor's model-call usage metrics (including cache read/creation tokens) and finishes promptly without stalling on trailing cleanup (`0ms` tool-turn wait).
- **Connect gzip framing & SWR caches**: compresses large Connect frames (`>= 1 KiB`) with gzip and serves model catalog / endpoint caches via stale-while-revalidate so requests never stall on TTL refreshes.
- **Standard-mode parity (`fast=false` default)**: keeps Cursor's standard mode as the default while delivering faster tool-loop continuation TTFT, higher prompt-cache reuse, and lower tail latency.

### Previous highlights (v0.1.4)

- **Persistent HTTP/2 bidirectional streaming** over `/agent.v1.AgentService/Run` with connection reuse and automatic fallback to pooled HTTP/1.1 `RunSSE`/`BidiAppend`.
- **Regional edge discovery** via `GetServerConfig` (defaulting immediately to `agentn.global.api5.cursor.sh` with async discovery and regional-error retry).
- **Inline `pre_fetched_blobs`** (protobuf field 17, 4 MiB cap) to eliminate extra blob fetch round-trips.
- **Deterministic `conversation_id`** across multi-turn chats for better prompt/context reuse.
- **Asynchronous `TurnEnded` stream teardown** and keep-alive CPA host HTTP callbacks.

## Store installation

After a Release is published, add this third-party source:

```yaml
plugins:
  enabled: true
  dir: /opt/cpa/plugins
  store-sources:
    - "https://raw.githubusercontent.com/tuandinh0801/cliproxyapi-cursor-plugin/main/registry.json"
```

Install **Cursor** in CPA's store. Release builds target Linux AMD64/ARM64,
macOS AMD64/ARM64 and Windows AMD64; CPA selects its runtime platform, including the Linux container architecture
for Docker. No build tools are needed at runtime. Mount a writable plugin directory for Docker.
Once listed in the official registry, the third-party source is optional.

## Build from source

Requires Go 1.24+, a C compiler and Make. Build on the same OS and CPU architecture as CPA:

```sh
git clone https://github.com/tuandinh0801/cliproxyapi-cursor-plugin.git
cd cliproxyapi-cursor-plugin
make build
```

Output in `dist/`: `spx-cursor.so` on Linux, `spx-cursor.dll` on Windows, or `spx-cursor.dylib` on macOS.
Windows builds require a matching MinGW toolchain.

To cross-build the Linux `amd64` shared library from macOS or another host using Docker (`golang:1.26-bookworm`):

```sh
make build-linux-amd64
```

This outputs `dist/spx-cursor-linux-amd64.so`.

## Install in CPA

CPA must support C ABI v1 plugins. Copy the library into the plugin directory and enable it in CPA's configuration:

```yaml
plugins:
  enabled: true
  dir: /opt/cpa/plugins
  configs:
    spx-cursor:
      enabled: true
      priority: 1
```

Set `dir` to the actual path, restart CPA and check its loading logs.
For Docker, mount the plugin directory and use its container path.
Manual installation requires the compiled library; CPA cannot load a source directory or a GitHub repository URL directly.

## Sign in

Choose Cursor login in CPA. If the UI has no entry, use CPA's v8 management API:

```sh
curl 'http://127.0.0.1:8317/v8/management/oauth/auth-url?provider=cursor' \
  -H "Authorization: Bearer $CPA_MANAGEMENT_KEY"
```

Open the returned `url` to authorize, then poll with the returned `state` until `status` is `ok`:

```sh
curl "http://127.0.0.1:8317/v8/management/oauth/status?state=$STATE" \
  -H "Authorization: Bearer $CPA_MANAGEMENT_KEY"
```

### API key login

After installing the plugin, open **Cursor** in CPA's plugin resources menu.
Enter the CPA management key, a Cursor API key and an optional account label,
then choose **验证并保存** (validate and save). The plugin validates the key with
Cursor before asking CPA to persist the account. Refresh the account and model
lists afterward. The page does not store keys in browser storage. Browser login
remains available through CPA's Cursor login entry.

The default resource URL is `/v0/resource/plugins/spx-cursor/login`.
Use the resource link in your management panel if CPA uses a different prefix.

Alternatively, import a Cursor API key credential into CPA:

```json
{
  "type": "cursor",
  "cursor_auth": {"type": "api", "key": "YOUR_CURSOR_API_KEY"}
}
```

## Use

Get model IDs from CPA's `/v1/models` and select a `cursor/…` model in your client.
Browser logins renew their access token through CPA's credential refresh about a day before it expires;
refresh preserves the account's enabled/disabled setting. If Cursor returns an unusable token or
rejects renewal, the plugin keeps the current token and stops renewal, including after a restart.
The current token can be used until it expires (unless Cursor revokes it earlier); sign in again
to resume renewal. Temporary network/server failures remain eligible for later refresh attempts.
Per-account proxy overrides are currently unsupported.

## Development

```sh
make test
```

See [VALIDATION.md](VALIDATION.md) for verification scope and limitations.
Real Cursor accounts and full CPA integration have not yet been tested.
Based on the MIT-licensed [magpie Cursor plugin](https://github.com/magpie-community/plugins/tree/main/packages/cursor); see [NOTICE.md](NOTICE.md) for attribution.

See [docs/publishing.md](docs/publishing.md) for releases and official store submission.
