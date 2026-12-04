/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/kv_cache/block/block.h"

namespace xllm {

class Sequence;
struct TransferKVInfo;

// Append the missing pages produced by this Prefill row. Only a PUSH
// reservation installs a destination table on the sequence.
struct PDPushCursor {
  Sequence* sequence;
  BlockType group;
  size_t next;
};
void append_pd_push(Sequence& sequence,
                    uint32_t seq_len,
                    uint32_t kv_split_size,
                    std::vector<TransferKVInfo>& transfers,
                    std::vector<PDPushCursor>& cursors,
                    std::vector<Block>& sources);

}  // namespace xllm
