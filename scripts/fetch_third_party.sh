#!/usr/bin/env bash
# Clone the pinned TAA-k and Adaptive-k commits. Does not download model weights.
set -euo pipefail
cd "$(dirname "$0")/.."
fetch() {
  local name="$1" url="$2" commit="$3"
  local dest="third_party/checkouts/${name}"
  if [ -d "${dest}/.git" ]; then
    echo "${name}: already cloned"
    return
  fi
  rm -rf "${dest}.tmp"
  git clone --filter=blob:none "${url}" "${dest}.tmp"
  git -C "${dest}.tmp" checkout "${commit}"
  rm -rf "${dest}"
  mv "${dest}.tmp" "${dest}"
  echo "${name}: ${commit}"
}
fetch taa-k https://github.com/37-ailab/TAA-k 69dff2557ca0eb4f098cc0f051401b87cfb2a807
fetch adaptive-k https://github.com/megagonlabs/adaptive-k-retrieval fc86f12d7786cc68e7bd21885457c06e07c7a38c
