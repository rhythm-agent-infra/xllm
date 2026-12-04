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

#include "core/disaggregation/disagg_pd_connector.h"

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <butil/endpoint.h>
#include <glog/logging.h>

#include <algorithm>
#include <utility>

#include "common/macros.h"
#include "core/disaggregation/pd_request_converter.h"
#include "core/distributed_runtime/kv_transfer_coordinator.h"
#include "core/framework/batch/batch.h"
#include "core/framework/config/service_config.h"
#include "core/framework/request/request.h"
#include "core/kv_cache/connector/pd_push_plan.h"
#include "core/kv_cache/manager/kv_cache_manager.h"
#include "core/util/timer.h"
#include "core/util/uuid.h"

namespace xllm {

bool has_rank_preserving_kv_groups(const proto::DisaggResponse& response) {
  return std::all_of(
      response.groups().begin(),
      response.groups().end(),
      [](const proto::KVTransferGroup& group) {
        const std::optional<BlockType> block_type =
            block_type_from_cache_group_id(group.group_id());
        return block_type.has_value() &&
               (block_type.value() == BlockType::KV ||
                !is_kv_split_cache_block_type(block_type.value()));
      });
}

namespace {

void send_reservation_release(const std::string& req_id,
                              const std::string& reservation_id,
                              const std::string& address) {
  constexpr int32_t kMaxAttempts = 3;
  constexpr int32_t kTimeoutMs = 1000;
  constexpr int32_t kBackoffMs = 50;
  brpc::Channel channel;
  brpc::ChannelOptions options;
  options.timeout_ms = kTimeoutMs;
  options.connect_timeout_ms = kTimeoutMs;
  options.max_retry = 0;
  if (channel.Init(address.c_str(), nullptr, &options) != 0) {
    LOG(ERROR) << "Decode reservation release failed, request_id=" << req_id
               << ", peer=" << address << ", channel initialization failed; "
               << "reservation may remain allocated";
    return;
  }
  proto::DisaggPDService_Stub stub(&channel);
  proto::ReleaseReservationRequest req;
  req.set_req_id(req_id);
  req.set_reservation_id(reservation_id);
  for (int32_t attempt = 1; attempt <= kMaxAttempts; ++attempt) {
    brpc::Controller cntl;
    proto::ReleaseReservationResponse resp;
    stub.ReleaseReservation(&cntl, &req, &resp, nullptr);
    if (!cntl.Failed() &&
        (resp.result() == proto::ReleaseReservationResponse::RELEASED ||
         resp.result() == proto::ReleaseReservationResponse::NOT_WAITING)) {
      LOG(INFO) << "Decode reservation release, request_id=" << req_id
                << ", peer=" << address << ", result=" << resp.result()
                << ", attempt=" << attempt;
      return;
    }
    LOG(WARNING) << "Decode reservation release retry, request_id=" << req_id
                 << ", peer=" << address << ", attempt=" << attempt
                 << ", result=" << resp.result()
                 << ", rpc_error=" << cntl.ErrorText();
    if (attempt < kMaxAttempts) {
      absl::SleepFor(absl::Milliseconds(kBackoffMs));
    }
  }
  LOG(ERROR) << "Decode reservation release exhausted retries, request_id="
             << req_id << ", peer=" << address
             << "; reservation may remain allocated";
}

void install_push_destination(Request& request,
                              const InstanceInfo& remote_info,
                              const proto::DisaggResponse& resp,
                              int32_t kv_split_size) {
  for (auto& sequence : request.sequences()) {
    TransferKVInfo info;
    info.request_id = request.request_id();
    info.rank_local_mapping =
        kv_split_size > 1 && has_rank_preserving_kv_groups(resp);
    info.mappings.reserve(resp.groups_size());
    for (const proto::KVTransferGroup& proto_group : resp.groups()) {
      KVTransferMapping mapping;
      mapping.group_id = proto_group.group_id();
      mapping.remote_ids.assign(proto_group.ids().begin(),
                                proto_group.ids().end());
      mapping.remote_shared_num = proto_group.remote_shared_num();
      info.mappings.emplace_back(std::move(mapping));
    }
    info.dp_rank = resp.dp_rank();
    info.remote_instance_info = remote_info;

    // VirtualMemory mode: save destination offsets from D-node
    if (resp.virtual_kv_cache_layer_global_offsets_size() > 0) {
      info.dst_virtual_kv_cache_layer_global_offsets.reserve(
          resp.virtual_kv_cache_layer_global_offsets_size());
      for (const auto& layer_offsets :
           resp.virtual_kv_cache_layer_global_offsets()) {
        VirtualKVCacheLayerGlobalOffsets layer;
        layer.k_offsets.assign(layer_offsets.k_offsets().begin(),
                               layer_offsets.k_offsets().end());
        layer.v_offsets.assign(layer_offsets.v_offsets().begin(),
                               layer_offsets.v_offsets().end());
        layer.index_offsets.assign(layer_offsets.index_offsets().begin(),
                                   layer_offsets.index_offsets().end());
        info.dst_virtual_kv_cache_layer_global_offsets.emplace_back(
            std::move(layer));
      }
      VLOG(5) << "Received VirtualMemory offsets from D-node for request "
              << request.request_id() << ", num_layers="
              << info.dst_virtual_kv_cache_layer_global_offsets.size();
    }

    sequence->kv_state().set_transfer_kv_info(std::move(info));

    // D owns this prefix. P may have a different local prefix length.
    const auto& mappings = sequence->kv_state().transfer_kv_info()->mappings;
    for (const KVTransferMapping& mapping : mappings) {
      if (mapping.remote_shared_num == 0) {
        continue;
      }
      const std::optional<BlockType> block_type =
          block_type_from_cache_group_id(mapping.group_id);
      if (!block_type.has_value()) {
        LOG(ERROR) << "Unknown KV cache transfer group_id: "
                   << mapping.group_id;
        continue;
      }
      if (block_type.value() == BlockType::KV) {
        sequence->kv_state().advance_transfer_block_idx(
            static_cast<size_t>(mapping.remote_shared_num));
      } else {
        sequence->kv_state().advance_group_transfer_block_idx(
            block_type.value(), static_cast<size_t>(mapping.remote_shared_num));
      }
    }
  }
}

}  // namespace

DisaggPDConnector::DisaggPDConnector(
    KVCacheManager* cache,
    std::shared_ptr<KVTransferCoordinator> transport)
    : cache_(cache), transport_(std::move(transport)) {}

proto::DisaggPDService_Stub* DisaggPDConnector::channel_for(
    const std::string& address) {
  std::lock_guard lock(channels_mutex_);
  auto it = channels_.find(address);
  if (it != channels_.end()) {
    return it->second.get();
  }
  auto channel = std::make_unique<brpc::Channel>();
  brpc::ChannelOptions options;
  options.timeout_ms = ServiceConfig::get_instance().rpc_channel_timeout_ms();
  options.max_retry = 3;
  if (channel->Init(address.c_str(), "", &options) != 0) {
    LOG(ERROR) << "Failed to initialize P/D channel to " << address;
    return nullptr;
  }
  auto stub = std::make_unique<proto::DisaggPDService_Stub>(
      channel.get(), google::protobuf::Service::STUB_OWNS_CHANNEL);
  channel.release();
  return channels_.emplace(address, std::move(stub)).first->second.get();
}

Status DisaggPDConnector::reserve_decode(Request& request,
                                         const InstanceInfo& prefill,
                                         const InstanceInfo& decode,
                                         bool push,
                                         int32_t& remote_status) {
  auto* stub = channel_for(decode.rpc_address);
  if (stub == nullptr) {
    return {StatusCode::UNKNOWN, "Fail to create rpc channel"};
  }
  if (request.state().pd_reservation_id.empty()) {
    request.state().pd_reservation_id = ShortUUID().random();
  }
  Timer decode_allocation_timer;
  proto::DisaggRequests reqs;
  proto::DisaggResponses resps;
  reqs.set_prefill_name(prefill.name);
  // The RPC supports batches; dispatch admits one request at a time.
  fill_pd_request(request, reqs.add_reqs());
  reqs.mutable_cluster_infos()->mutable_cluster_ids()->Add(
      prefill.cluster_ids.begin(), prefill.cluster_ids.end());
  reqs.mutable_cluster_infos()->mutable_addrs()->Add(prefill.addrs.begin(),
                                                     prefill.addrs.end());
  reqs.mutable_cluster_infos()->mutable_ports()->Add(prefill.ports.begin(),
                                                     prefill.ports.end());
  reqs.mutable_cluster_infos()->set_dp_size(prefill.dp_size);
  const double allocation_prepare_seconds =
      decode_allocation_timer.elapsed_seconds();

  brpc::Controller cntl;
  Timer allocation_rpc_timer;
  stub->AddNewRequests(&cntl, &reqs, &resps, nullptr);
  const double allocation_rpc_seconds = allocation_rpc_timer.elapsed_seconds();

  // An ambiguous RPC failure also needs a release at the endpoint that
  // received the allocation. A later discovery update cannot redirect it.
  const std::string endpoint =
      cntl.remote_side().port > 0
          ? butil::endpoint2str(cntl.remote_side()).c_str()
          : decode.rpc_address;
  if (cntl.Failed()) {
    request.state().decode_rpc_address = endpoint;
    LOG(ERROR) << "Decode reservation RPC failed for " << request.request_id()
               << ": " << cntl.ErrorText();
    return {StatusCode::UNKNOWN,
            "Failed to add new requests to decode instance"};
  }
  CHECK_EQ(resps.resps_size(), 1);
  const auto& response = resps.resps(0);
  remote_status = response.status_code();
  if (remote_status != 200) {
    return {};
  }
  request.state().decode_rpc_address = endpoint;
  if (!reqs.reqs(0).media_spans().empty() &&
      !response.supports_media_handoff()) {
    return {StatusCode::UNAVAILABLE,
            "The Decode instance does not support image handoff."};
  }
  if (push) {
    install_push_destination(request, decode, response, prefill.kv_split_size);
  }
  VLOG(1) << "Prefill Decode allocation request_id=" << request.request_id()
          << ", request_count=1"
          << ", prepare_ms=" << allocation_prepare_seconds * 1000.0
          << ", rpc_ms=" << allocation_rpc_seconds * 1000.0 << ", total_ms="
          << decode_allocation_timer.elapsed_seconds() * 1000.0;

  return {};
}

Status DisaggPDConnector::send_first_generation(
    Request& request,
    brpc::Controller& controller,
    proto::DisaggGenerationsRequests& generations) {
  auto* stub = channel_for(request.state().decode_rpc_address);
  if (stub == nullptr) {
    return {StatusCode::UNAVAILABLE,
            "Failed to create first generation channel"};
  }
  proto::Status response;
  stub->FirstGeneration(&controller, &generations, &response, nullptr);
  if (controller.Failed() || !response.ok()) {
    LOG(ERROR) << "FirstGeneration failed for " << request.request_id() << ": "
               << controller.ErrorText() << ", accepted=" << response.ok();
    return {StatusCode::UNAVAILABLE,
            "Failed to send first generation to decode instance"};
  }
  request.state().decode_rpc_address.clear();
  return {};
}

void DisaggPDConnector::release_remote(Request& request) {
  std::string address = std::move(request.state().decode_rpc_address);
  request.state().decode_rpc_address.clear();
  if (address.empty()) {
    return;
  }
  const std::string req_id = request.request_id();
  const std::string reservation_id = request.state().pd_reservation_id;
  if (reservation_id.empty()) {
    LOG(ERROR)
        << "Cannot release Decode reservation without identity, request_id="
        << req_id << ", peer=" << address;
    return;
  }

  // This request has been removed from the scheduling queue. LLMEngine::step
  // waits for every worker, whose step_internal waits for all PUSH futures
  // (also in overlap mode). Thus prior chunks cannot still write remote KV,
  // and this failed request cannot enter a later batch or FirstGeneration.
  // The release task only needs the reservation identity and endpoint.
  release_thread_.schedule([req_id, reservation_id, address] {
    send_reservation_release(req_id, reservation_id, address);
  });
}

void DisaggPDConnector::advertise_pull_source(
    Sequence& sequence,
    const InstanceInfo& prefill,
    bool include_linear,
    proto::DisaggGenerationsRequest& generation) {
  ADD_VECTOR_TO_PROTO(generation.mutable_cluster_ids(), prefill.cluster_ids);
  ADD_VECTOR_TO_PROTO(generation.mutable_addrs(), prefill.addrs);
  if (sequence.kv_state().has_multi_block_export()) {
    const auto export_view = sequence.kv_state().multi_block_export_view();
    for (const auto& [block_type, blocks_ptr] : export_view) {
      proto::KVTransferGroup* group = generation.add_source_groups();
      group->set_group_id(cache_group_id(block_type));
      group->mutable_ids()->Reserve(blocks_ptr->size());
      for (const Block& block : *blocks_ptr) {
        if (block.is_valid()) {
          group->add_ids(static_cast<uint64_t>(block.id()));
        }
      }
    }
  } else {
    const Slice<Block> blocks = sequence.kv_state().blocks(BlockType::KV);
    proto::KVTransferGroup* group = generation.add_source_groups();
    group->set_group_id(cache_group_id(BlockType::KV));
    group->mutable_ids()->Reserve(blocks.size());
    for (const Block& block : blocks) {
      CHECK(block.is_valid());
      group->add_ids(static_cast<uint64_t>(block.id()));
    }
  }
  if (include_linear) {
    const int32_t linear_state_id = sequence.get_linear_state_slot_id();
    CHECK_GE(linear_state_id, 0)
        << "Prefill did not allocate a linear-state slot.";
    proto::KVTransferGroup* group = generation.add_source_groups();
    group->set_group_id(cache_group_id(BlockType::LINEAR));
    group->add_ids(static_cast<uint64_t>(linear_state_id));
  }
  generation.set_dp_size(prefill.dp_size);
  generation.set_dp_rank(sequence.dp_rank());
}

bool DisaggPDConnector::reserve(const std::shared_ptr<Request>& request,
                                const std::string& peer) {
  std::lock_guard lock(reservations_mutex_);
  const auto& id = request->request_id();
  return !cancelled_.contains(id, request->state().pd_reservation_id) &&
         waiting_.try_emplace(id, request, peer).second;
}

std::shared_ptr<Request> DisaggPDConnector::take_locked(
    const std::string& id,
    const std::string& reservation) {
  auto it = waiting_.find(id);
  if (it == waiting_.end() ||
      it->second.request->state().pd_reservation_id != reservation) {
    return nullptr;
  }
  auto request = std::move(it->second.request);
  waiting_.erase(it);
  return request;
}

std::shared_ptr<Request> DisaggPDConnector::claim(
    const std::string& id,
    const std::string& reservation) {
  std::lock_guard lock(reservations_mutex_);
  return take_locked(id, reservation);
}

std::shared_ptr<Request> DisaggPDConnector::cancel(
    const std::string& id,
    const std::string& reservation) {
  if (reservation.empty()) {
    return nullptr;
  }
  std::lock_guard lock(reservations_mutex_);
  cancelled_.record(id, reservation);
  return take_locked(id, reservation);
}

std::vector<std::shared_ptr<Request>> DisaggPDConnector::detach(
    const std::string& peer) {
  std::lock_guard lock(reservations_mutex_);
  std::vector<std::shared_ptr<Request>> requests;
  for (auto it = waiting_.begin(); it != waiting_.end();) {
    if (it->second.peer == peer) {
      requests.push_back(std::move(it->second.request));
      it = waiting_.erase(it);
    } else {
      ++it;
    }
  }
  return requests;
}

class DisaggPDConnector::DecodeReservation final
    : public KVConnector::Reservation {
 public:
  DecodeReservation(DisaggPDConnector& owner, std::shared_ptr<Request> request)
      : owner(owner), request(std::move(request)) {}
  ~DecodeReservation() override {
    if (request) {
      owner.retire(std::move(request), false).get();
    }
  }
  DisaggPDConnector& owner;
  std::shared_ptr<Request> request;
};

KVConnector::Allocation DisaggPDConnector::allocate_cache(
    AllocationOption& option) {
  auto* dest = dynamic_cast<DecodeOption*>(&option);
  if (!dest) {
    return folly::makeUnexpected(NoAllocation::UNSUPPORTED);
  }
  if (!cache_->try_allocate(dest->request->sequences().front().get())) {
    return folly::makeUnexpected(NoAllocation::NO_CAPACITY);
  }
  return std::unique_ptr<KVConnector::Reservation>(
      std::make_unique<DecodeReservation>(*this, dest->request));
}

bool DisaggPDConnector::register_destination(
    std::unique_ptr<KVConnector::Reservation> dest,
    const std::string& peer) {
  auto& reserved = static_cast<DecodeReservation&>(*dest);
  if (!reserve(reserved.request, peer)) {
    return false;
  }
  reserved.request.reset();
  return true;
}

class DisaggPDConnector::PushPlan final : public TransferPlan {
 public:
  PushPlan(DisaggPDConnector& owner,
           PushOption& opt,
           std::vector<TransferKVInfo> mappings,
           std::vector<Sequence*> rows,
           std::vector<PDPushCursor> cursors,
           std::vector<Block> sources)
      : TransferPlan(owner, opt.dp_rank, opt.batch.batch_id()),
        binding_(opt.batch.bind_kv_transfers()),
        mappings_(std::move(mappings)),
        rows_(std::move(rows)),
        cursors_(std::move(cursors)),
        sources_(std::move(sources)) {}

 private:
  void dispatch(Done done) const override {
    auto binding = binding_.lock();
    if (!binding) {
      done({Outcome::CANCELLED, 0});
      return;
    }
    auto finish = [done = std::move(done), count = mappings_.size()](bool ran) {
      done({ran ? Outcome::SUCCEEDED : Outcome::CANCELLED, ran ? count : 0});
    };
    // A prepared input may be discarded. Only a dispatched forward owns
    // the remote range and contributes a receipt to first-token handoff.
    auto commit = [rows = rows_,
                   cursors = cursors_,
                   receipt = completed_.get_future().share()] {
      for (auto* sequence : rows) {
        sequence->kv_state().track_pd_push(receipt);
      }
      for (const auto& row : cursors) {
        if (row.group == BlockType::KV) {
          row.sequence->kv_state().advance_transfer_block_idx(row.next);
        } else {
          row.sequence->kv_state().advance_group_transfer_block_idx(row.group,
                                                                    row.next);
        }
      }
    };
    binding->bind_push(mappings_, std::move(commit), std::move(finish));
  }
  void finish(const Result&) const override { completed_.set_value(); }
  std::weak_ptr<BatchKVTransfers> binding_;
  const std::vector<TransferKVInfo> mappings_;
  const std::vector<Sequence*> rows_;
  const std::vector<PDPushCursor> cursors_;
  mutable std::promise<void> completed_;
  KVCacheBlockLease sources_;
};

class DisaggPDConnector::PullPlan final : public TransferPlan {
 public:
  PullPlan(DisaggPDConnector& owner, PullOption&& read)
      : TransferPlan(owner,
                     read.request->sequences().front()->dp_rank(),
                     std::nullopt),
        workers_(owner.transport_),
        read_(std::move(read)) {}

 private:
  void dispatch(Done done) const override {
    CHECK(workers_->pull_kv_blocks(read_.src_dp_size,
                                   read_.src_dp_rank,
                                   read_.ids,
                                   read_.addresses,
                                   dp_rank,
                                   read_.mappings))
        << "P/D PULL did not confirm all destination writes";
    done({Outcome::SUCCEEDED, read_.mappings.size()});
  }
  void finish(const Result&) const override {}
  std::shared_ptr<KVTransferCoordinator> workers_;
  PullOption read_;
};

KVConnector::BuildResult DisaggPDConnector::build_transfer_plan(
    TransferOption&& option) {
  if (auto* push = dynamic_cast<PushOption*>(&option)) {
    std::vector<TransferKVInfo> transfers;
    std::vector<PDPushCursor> cursors;
    std::vector<Sequence*> rows;
    std::vector<Block> sources;
    for (size_t i = 0; i < push->batch.sequence_plan().size(); ++i) {
      auto [seq, budget] = push->batch.sequence_plan()[i];
      if (!seq->is_prefill_stage() || !seq->kv_state().transfer_kv_info()) {
        continue;
      }
      const size_t end = std::min(
          seq->num_tokens(), seq->kv_state().kv_cache_tokens_num() + budget);
      const auto before = transfers.size();
      append_pd_push(
          *seq, end, push->kv_split_size, transfers, cursors, sources);
      if (transfers.size() != before) {
        rows.push_back(seq);
      }
    }
    if (transfers.empty()) {
      return Plan{};
    }
    return Plan(std::make_shared<PushPlan>(*this,
                                           *push,
                                           std::move(transfers),
                                           std::move(rows),
                                           std::move(cursors),
                                           std::move(sources)));
  }
  auto* pull = dynamic_cast<PullOption*>(&option);
  if (!pull) {
    return folly::makeUnexpected(Status{StatusCode::INVALID_ARGUMENT,
                                        "Expected a P/D PUSH or PULL option"});
  }
  auto& sequence = *pull->request->sequences().front();
  auto& source_mappings = pull->mappings;
  const auto& req_id = pull->request->request_id();
  for (KVTransferMapping& mapping : source_mappings) {
    const std::optional<BlockType> block_type =
        block_type_from_cache_group_id(mapping.group_id);
    if (!block_type.has_value()) {
      LOG(ERROR) << "Unknown source KV transfer group, request_id=" << req_id
                 << ", group_id=" << mapping.group_id;
      return folly::makeUnexpected(
          Status{StatusCode::INVALID_ARGUMENT,
                 "Invalid PULL source mapping for " + req_id});
    }

    if (block_type.value() == BlockType::LINEAR ||
        block_type.value() == BlockType::EMBEDDING) {
      const int32_t local_id = block_type.value() == BlockType::LINEAR
                                   ? sequence.get_linear_state_slot_id()
                                   : sequence.get_embedding_block_id();
      if (local_id >= 0) {
        mapping.local_ids.emplace_back(static_cast<uint64_t>(local_id));
      }
    } else {
      const Slice<Block> blocks =
          sequence.kv_state().blocks(block_type.value());
      // P sends only the active SWA tail. Map its logical origin before
      // omitting pages D already shares.
      size_t local_begin = 0;
      if (block_type.value() == BlockType::SWA &&
          mapping.remote_ids.size() < blocks.size()) {
        local_begin = blocks.size() - mapping.remote_ids.size();
      }
      const size_t shared =
          sequence.kv_state().shared_blocks_num(block_type.value());
      size_t shared_valid = 0;
      mapping.local_ids.reserve(blocks.size() - local_begin);
      for (size_t index = local_begin; index < blocks.size(); ++index) {
        const Block& block = blocks[index];
        if (block.is_valid()) {
          if (index < shared) {
            ++shared_valid;
            continue;
          }
          mapping.local_ids.emplace_back(static_cast<uint64_t>(block.id()));
        }
      }
      if (shared_valid > mapping.remote_ids.size()) {
        LOG(ERROR) << "PULL source does not cover shared prefix, request_id="
                   << req_id;
        return folly::makeUnexpected(
            Status{StatusCode::INVALID_ARGUMENT,
                   "Invalid PULL source mapping for " + req_id});
      }
      mapping.remote_ids.erase(mapping.remote_ids.begin(),
                               mapping.remote_ids.begin() + shared_valid);
    }
    if (mapping.local_ids.size() != mapping.remote_ids.size()) {
      LOG(ERROR) << "PULL KV mapping size mismatch, request_id=" << req_id
                 << ", group_id=" << mapping.group_id
                 << ", local=" << mapping.local_ids.size()
                 << ", remote=" << mapping.remote_ids.size();
      return folly::makeUnexpected(
          Status{StatusCode::INVALID_ARGUMENT,
                 "Invalid PULL source mapping for " + req_id});
    }
  }

  return Plan(std::make_shared<PullPlan>(*this, std::move(*pull)));
}

std::future<void> DisaggPDConnector::retire(std::shared_ptr<Request> request,
                                            bool cache_prefix) {
  std::promise<void> released;
  auto receipt = released.get_future();
  enqueue_completion([this,
                      request = std::move(request),
                      cache_prefix,
                      released = std::move(released)]() mutable {
    if (cache_prefix) {
      cache_->deallocate(request.get());
    } else {
      for (const auto& sequence : request->sequences()) {
        if (sequence) {
          cache_->deallocate_without_cache(sequence.get());
        }
      }
    }
    released.set_value();
  });
  return receipt;
}

void DisaggPDConnector::finish_producing() {
  enqueue_completion([this] { producers_stopped_ = true; });
}

void DisaggPDConnector::drain_until_stopped() {
  // RPC handlers may still need the scheduler to deliver a transfer receipt
  // or retire a reservation before the server can stop.
  auto wake = std::make_shared<std::atomic<bool>>(false);
  set_completion_callback([wake] {
    wake->store(true);
    wake->notify_one();
  });
  while (!producers_stopped_) {
    wake->store(false);
    drain_completions();
    if (!producers_stopped_) {
      wake->wait(false);
    }
  }
  wait_for_transfers();
  set_completion_callback({});
}

}  // namespace xllm
