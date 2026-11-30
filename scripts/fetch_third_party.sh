#!/usr/bin/env bash
# Clone the pinned baseline checkouts. Does not download model weights.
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
fetch ab-rag https://github.com/AnshKamthan/adaptive-budgeted-rag ca197d0a518ae7da44f1d7c9aeb30475ff7a0068
fetch DynamicRAG https://github.com/GasolSun36/DynamicRAG be08b2a93bea37c7b1ae6b589348cde5ee8b5c1e
