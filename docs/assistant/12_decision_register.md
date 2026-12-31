# Assistant Decision Register

Append-only record of user-accepted decisions that are not fully captured by an
ADR. New entries are added at the bottom.

## D-001: Accept `us.aws.cdn.hf.co` as an approved Hugging Face CDN redirect host

- Date: 2026-12-31
- Status: Accepted (user decision)
- Scope: `src/rei/assistant/voice/models.py` `ALLOWED_ASSET_HOSTS`

### Decision

`us.aws.cdn.hf.co` is accepted as an official Hugging Face model/LFS redirect
host for approved asset downloads only. It is added to `ALLOWED_ASSET_HOSTS`
alongside `huggingface.co` and the other HF CDN hosts. This does not authorize
arbitrary downloads: the fetch path still requires an approved asset id, pinned
repository revision and lockfile verification.

### Redirect evidence

Observed while downloading/checking `Systran/faster-whisper-base` `model.bin`
from the pinned revision `ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66`:

- Request: `https://huggingface.co/Systran/faster-whisper-base/resolve/ebe41f70d5b6dfa9166e2c581c45c9c0cfc57b66/model.bin`
- Response: HTTP 302 redirect to
  `https://us.aws.cdn.hf.co/xet-bridge-us/688e6aec4f9be0f9b5f8e8d2e9f44fa1b3b6bd1e09b52f7f0b6c4d9b0d8ecbaf/0c4d8d814973160f53608ff0aa1618a90abbce9ed632bbc54930475ba82ce973?...`
- Host observed in the lockfile `redirect_hosts_seen` for all three fetched
  assets: `["huggingface.co", "us.aws.cdn.hf.co"]`.
- Upstream content identity for `model.bin` (HF tree API LFS sha256):
  `d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9`,
  matching the local file SHA-256.

### Follow-up rule

If a future fetch observes any redirect/CDN host that is not already approved,
stop and ask the user before adding it to `ALLOWED_ASSET_HOSTS`. Do not silently
broaden the allow-list.
