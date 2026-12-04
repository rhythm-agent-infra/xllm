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

#include "core/kv_cache/connector/pd_push_plan.h"

#include <algorithm>
#include <limits>
#include <utility>

#include "core/framework/request/sequence.h"
#include "core/util/utils.h"

namespace xllm {
namespace {

void append_virtual_kv_cache_global_offsets(
    TransferKVInfo* info,
    const TransferKVInfo& full_info,
    size_t remote_id_count,
    const std::vector<size_t>& remote_idxs) {
  if (full_info.dst_virtual_kv_cache_layer_global_offsets.empty()) {
    return;
  }

  info->dst_virtual_kv_cache_layer_global_offsets.reserve(
      full_info.dst_virtual_kv_cache_layer_global_offsets.size());
  for (const VirtualKVCacheLayerGlobalOffsets& full_layer :
       full_info.dst_virtual_kv_cache_layer_global_offsets) {
    CHECK_EQ(full_layer.k_offsets.size(), remote_id_count);
    CHECK_EQ(full_layer.v_offsets.size(), remote_id_count);
    CHECK(full_layer.index_offsets.empty() ||
          full_layer.index_offsets.size() == remote_id_count);
    VirtualKVCacheLayerGlobalOffsets layer;
    layer.k_offsets.reserve(remote_idxs.size());
    layer.v_offsets.reserve(remote_idxs.size());
    if (!full_layer.index_offsets.empty()) {
      layer.index_offsets.reserve(remote_idxs.size());
    }
    for (size_t remote_idx : remote_idxs) {
      CHECK_LT(remote_idx, full_layer.k_offsets.size());
      CHECK_LT(remote_idx, full_layer.v_offsets.size());
      layer.k_offsets.emplace_back(full_layer.k_offsets[remote_idx]);
      layer.v_offsets.emplace_back(full_layer.v_offsets[remote_idx]);
      if (!full_layer.index_offsets.empty()) {
        layer.index_offsets.emplace_back(full_layer.index_offsets[remote_idx]);
      }
    }
    info->dst_virtual_kv_cache_layer_global_offsets.emplace_back(
        std::move(layer));
  }
}

}  // namespace

void append_pd_push(Sequence& sequence,
                    uint32_t seq_len,
                    uint32_t kv_split_size,
                    std::vector<TransferKVInfo>& transfers,
                    std::vector<PDPushCursor>& cursors,
                    std::vector<Block>& sources) {
  const auto& destination = sequence.kv_state().transfer_kv_info();
  if (!destination) {
    return;
  }
  const auto& full_info = *destination;
  TransferKVInfo info;
  info.request_id = full_info.request_id;
  info.rank_local_mapping = full_info.rank_local_mapping;
  info.dp_rank = full_info.dp_rank;
  info.remote_instance_info = full_info.remote_instance_info;
  info.dst_virtual_kv_cache_layer_global_offsets.clear();

  for (const KVTransferMapping& full_mapping : full_info.mappings) {
    const std::optional<BlockType> block_type =
        block_type_from_cache_group_id(full_mapping.group_id);
    if (!block_type.has_value()) {
      LOG(ERROR) << "Unknown KV cache transfer group: "
                 << full_mapping.group_id;
      continue;
    }

    KVTransferMapping step_mapping;
    step_mapping.group_id = full_mapping.group_id;
    step_mapping.remote_shared_num = full_mapping.remote_shared_num;
    if (block_type.value() == BlockType::LINEAR ||
        block_type.value() == BlockType::EMBEDDING) {
      const int32_t local_id = block_type.value() == BlockType::LINEAR
                                   ? sequence.get_linear_state_slot_id()
                                   : sequence.get_embedding_block_id();
      if (local_id < 0 || full_mapping.remote_ids.empty()) {
        info.mappings.emplace_back(std::move(step_mapping));
        continue;
      }
      CHECK_EQ(full_mapping.remote_ids.size(), static_cast<size_t>(1))
          << "Sequence-scoped KV mapping must contain exactly one remote id, "
          << "group_id=" << full_mapping.group_id;
      for (const auto& slot : sequence.kv_state().blocks(*block_type)) {
        if (slot.id() == local_id) {
          sources.emplace_back(slot);
          break;
        }
      }
      step_mapping.local_ids.emplace_back(static_cast<uint64_t>(local_id));
      step_mapping.remote_ids = full_mapping.remote_ids;
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }

    const Slice<Block> blocks = sequence.kv_state().blocks(block_type.value());
    if (blocks.empty() || full_mapping.remote_ids.empty()) {
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }
    uint32_t block_size = 0;
    std::vector<int32_t> local_ids;
    local_ids.reserve(blocks.size());
    for (const Block& block : blocks) {
      local_ids.emplace_back(block.id());
      if (block.is_valid()) {
        block_size = block.size();
      }
    }
    if (block_size == 0) {
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }

    const bool is_flat_kv = block_type.value() == BlockType::KV;
    const bool uses_kv_split = is_kv_split_cache_block_type(block_type.value());
    const size_t next_transfer_idx =
        is_flat_kv ? sequence.kv_state().next_transfer_block_idx()
                   : sequence.kv_state().next_group_transfer_block_idx(
                         block_type.value());
    const size_t win_end =
        static_cast<size_t>(util::ceil_div(seq_len, block_size));
    const size_t map_end = std::min(win_end, local_ids.size());
    const size_t remote_stride = uses_kv_split && !full_info.rank_local_mapping
                                     ? static_cast<size_t>(kv_split_size)
                                     : 1;
    CHECK_GT(remote_stride, static_cast<size_t>(0));
    const size_t remote_shared_num =
        static_cast<size_t>(full_mapping.remote_shared_num);
    CHECK_GE(next_transfer_idx, remote_shared_num)
        << "P transfer cursor slid below D-side shared prefix, request_id="
        << full_info.request_id << ", group_id=" << full_mapping.group_id
        << ", next_transfer_idx=" << next_transfer_idx
        << ", remote_shared_num=" << remote_shared_num;

    // Flat KV responses omit D-side shared blocks, while grouped responses
    // preserve their full logical tables (including SWA placeholders).
    const size_t remote_origin = is_flat_kv ? remote_shared_num : 0;
    const size_t remote_end =
        map_end > remote_origin ? (map_end - remote_origin) * remote_stride : 0;
    CHECK_GE(util::align_up(full_mapping.remote_ids.size(), remote_stride),
             remote_end)
        << "KV remote id coverage shortage, request_id=" << full_info.request_id
        << ", group_id=" << full_mapping.group_id
        << ", remote_size=" << full_mapping.remote_ids.size()
        << ", remote_end=" << remote_end << ", remote_stride=" << remote_stride
        << ", remote_shared_num=" << remote_shared_num;

    const size_t stable_end = static_cast<size_t>(seq_len / block_size);
    const size_t advanced_transfer_idx =
        std::max(next_transfer_idx, std::min(stable_end, map_end));
    cursors.push_back({&sequence, *block_type, advanced_transfer_idx});
    if (next_transfer_idx >= map_end || map_end <= remote_origin) {
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }

    const size_t block_count = map_end - next_transfer_idx;
    step_mapping.local_ids.reserve(block_count);
    step_mapping.remote_ids.reserve(block_count * remote_stride);
    std::vector<size_t> remote_idxs;
    remote_idxs.reserve(block_count * remote_stride);
    for (size_t local_idx = next_transfer_idx; local_idx < map_end;
         ++local_idx) {
      if (local_ids[local_idx] < 0) {
        continue;
      }
      const size_t remote_ids_begin = step_mapping.remote_ids.size();
      const size_t remote_idxs_begin = remote_idxs.size();
      bool has_remote_sentinel = false;
      for (size_t offset = 0; offset < remote_stride; ++offset) {
        const size_t remote_idx =
            (local_idx - remote_origin) * remote_stride + offset;
        if (remote_idx >= full_mapping.remote_ids.size()) {
          CHECK_GT(remote_stride, static_cast<size_t>(1));
          break;
        }
        if (full_mapping.remote_ids[remote_idx] ==
            std::numeric_limits<uint64_t>::max()) {
          has_remote_sentinel = true;
          break;
        }
        step_mapping.remote_ids.emplace_back(
            full_mapping.remote_ids[remote_idx]);
        remote_idxs.emplace_back(remote_idx);
      }
      if (has_remote_sentinel) {
        step_mapping.remote_ids.resize(remote_ids_begin);
        remote_idxs.resize(remote_idxs_begin);
        continue;
      }
      sources.emplace_back(blocks[local_idx]);
      step_mapping.local_ids.emplace_back(
          static_cast<uint64_t>(local_ids[local_idx]));
    }
    if (step_mapping.local_ids.empty()) {
      info.mappings.emplace_back(std::move(step_mapping));
      continue;
    }
    if (is_flat_kv) {
      append_virtual_kv_cache_global_offsets(
          &info, full_info, full_mapping.remote_ids.size(), remote_idxs);
    }
    info.mappings.emplace_back(std::move(step_mapping));
  }
  if (std::any_of(
          info.mappings.begin(),
          info.mappings.end(),
          [](const KVTransferMapping& m) { return !m.local_ids.empty(); })) {
    transfers.emplace_back(std::move(info));
  }
}

}  // namespace xllm
