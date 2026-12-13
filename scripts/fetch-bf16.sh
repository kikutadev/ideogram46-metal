#!/bin/bash
# Download original inference weights without converting or re-quantizing.
set -euo pipefail
# Never emit credentials, even when invoked as bash -x.
set +x
cd "$(dirname "$0")/.."
repo=ideogram-ai/Ideogram-4.6-dev
revision=3293483fef40536b15b2edbb9696ecb870432493
dest="${1:-models/bf16}"
base="https://huggingface.co/$repo/resolve/$revision"
token="${HF_TOKEN:-}"
if [[ -z "$token" ]]; then
  tokenfile="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
  [[ ! -f "$tokenfile" ]] || token=$(cat "$tokenfile")
fi
if [[ -z "$token" ]]; then
  echo "Hugging Face authentication required: https://huggingface.co/$repo" >&2
  exit 1
fi
if [[ ! "$token" =~ ^hf_[A-Za-z0-9]+$ ]]; then
  echo "Invalid Hugging Face token format." >&2
  exit 1
fi
# Pass the token on stdin rather than including it in a command line or log.
download() {
  printf 'header = "Authorization: Bearer %s"\n' "$token" |
    curl -K - --fail --location --silent --show-error "$@"
}
if ! download --max-time 30 --output /dev/null "$base/transformer/config.json"; then
  echo "Official weight access failed. Check repository access and token permissions: https://huggingface.co/$repo" >&2
  exit 1
fi
manifest=$(curl -fsSL "https://huggingface.co/api/models/$repo/revision/$revision?blobs=true")
[[ "$(jq -r .sha <<< "$manifest")" == "$revision" ]]
files=$(jq -r '.siblings[] | select(.rfilename == "model_index.json" or (.rfilename | test("^(transformer|text_encoder|vae|tokenizer|scheduler|model_licenses)/"))) | [.rfilename, (.size|tostring), (.lfs.sha256 // "-"), .blobId] | @tsv' <<< "$manifest")
[[ -n "$files" ]]
mkdir -p "$dest"
while IFS=$'\t' read -r path bytes sha blob; do
  [[ "$path" != /* && "$path" != *..* && "$bytes" =~ ^[0-9]+$ ]]
  file="$dest/$path"
  mkdir -p "$(dirname "$file")"
  valid() {
    [[ -f "$1" ]] || return 1
    [[ "$(stat -f %z "$1")" == "$bytes" ]] || return 1
    if [[ "$sha" != "-" ]]; then
      [[ "$(shasum -a 256 "$1" | awk '{print $1}')" == "$sha" ]]
    else
      [[ "$(git hash-object "$1")" == "$blob" ]]
    fi
  }
  if valid "$file"; then echo "Verified $path"; continue; fi
  # A partial file is never accepted as a checkpoint shard.
  echo "Downloading $path ($bytes bytes)"
  if ! valid "$file.part"; then
    # If the partial already has full size but fails hash verification,
    # restart only that incomplete/corrupt file.
    if [[ -f "$file.part" && "$(stat -f %z "$file.part")" -ge "$bytes" ]]; then rm -f "$file.part"; fi
    download --retry 3 --continue-at - --output "$file.part" "$base/$path"
  fi
  valid "$file.part" || { echo "Checksum mismatch: $path" >&2; exit 1; }
  mv "$file.part" "$file"
done <<< "$files"
printf '%s\n' "$revision" > "$dest/.revision"
echo "Verified original BF16 inference checkpoint: $revision"
