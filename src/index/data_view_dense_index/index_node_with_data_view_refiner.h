// Copyright (C) 2019-2023 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License.
#ifndef INDEX_NODE_WITH_DATA_VIEW_REFINER_H
#define INDEX_NODE_WITH_DATA_VIEW_REFINER_H
#include <atomic>
#include <random>
#include <type_traits>

#include "faiss/IndexFlat.h"
#include "faiss/utils/random.h"
#include "index/data_view_dense_index/data_view_dense_index.h"
#include "index/data_view_dense_index/data_view_index_config.h"
#include "knowhere/comp/rw_lock.h"
#include "knowhere/context.h"
#include "knowhere/index/index_node.h"

namespace knowhere {

class DataViewIndexFlat;

// Streaming coarse indexes consume native rows for L2/IP. ScaNN and the normalized cosine path consume FP32 rows.
// Refinement reads either quantized codes or the original rows from ViewDataOp.
template <typename DataType, typename BaseIndexNode>
class IndexNodeWithDataViewRefiner : public IndexNode {
    static_assert(KnowhereFloatTypeCheck<DataType>::value);
    static constexpr bool kStreaming = requires(BaseIndexNode& b, const DataSetPtr& ds) { b.PrepareAdd(ds); };

 public:
    IndexNodeWithDataViewRefiner(const int32_t& version, const Object& object) : IndexNode(version) {
        auto data_view_index_pack = dynamic_cast<const Pack<ViewDataOp>*>(&object);
        if (data_view_index_pack == nullptr || !data_view_index_pack->GetPack()) {
            throw StatusException(Status::invalid_args, "a data view index requires a ViewDataOp");
        }
        view_data_op_ = data_view_index_pack->GetPack();
        base_index_ = std::make_shared<BaseIndexNode>(version, nullptr);
        base_index_lock_ = std::make_unique<FairRWLock>();
    }

    Status
    Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override;

    Status
    Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg, bool use_knowhere_build_pool) override;

    expected<DataSetPtr>
    Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
           milvus::OpContext* op_context) const override;

    expected<std::vector<IndexNode::IteratorPtr>>
    AnnIterator(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                bool use_knowhere_search_pool, milvus::OpContext* op_context) const override;

    expected<DataSetPtr>
    GetVectorByIds(const DataSetPtr dataset, milvus::OpContext* op_context) const override {
        return expected<DataSetPtr>::Err(Status::not_implemented, "Data View Index not maintain raw data.");
    }

    Status
    AddEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg, const size_t* lims, size_t num_rows,
               bool use_knowhere_build_pool) override;

    std::optional<size_t>
    GetQueryCodeSize(const DataSetPtr dataset) const override {
        if constexpr (kStreaming) {
            FairReadLockGuard guard(*base_index_lock_);
            return refine_offset_index_ ? refine_offset_index_->GetQueryCodeSize() : std::nullopt;
        }
        return refine_offset_index_->GetQueryCodeSize();
    }

    expected<DataSetPtr>
    CalcDistByStorageIds(const DataSetPtr dataset, const BitsetView& bitset, const int64_t* labels,
                         const size_t labels_len, const bool is_cosine, milvus::OpContext* op_context) const override;

    expected<DataSetPtr>
    SearchEmbList(const DataSetPtr dataset, std::unique_ptr<Config> cfg, const BitsetView& bitset,
                  milvus::OpContext* op_context = nullptr) const override;

    static Status
    StaticConfigCheck(const Config& cfg, PARAM_TYPE /*paramType*/, std::string& msg) {
        auto base_cfg = static_cast<const BaseConfig&>(cfg);
        if constexpr (KnowhereFloatTypeCheck<DataType>::value) {
            // Decompose compound metrics (MAX_SIM_*, DTW_*) used by emb-list refiner variants
            // (e.g. SCANN_DVR) down to their underlying base metric. For plain L2/IP/COSINE
            // get_sub_metric_type returns nullopt and we fall back to the raw value.
            const auto& raw_metric = base_cfg.metric_type.value();
            const auto& base_metric = get_sub_metric_type(raw_metric).value_or(raw_metric);
            if (IsMetricType(base_metric, metric::L2) || IsMetricType(base_metric, metric::IP) ||
                IsMetricType(base_metric, metric::COSINE)) {
            } else {
                msg = "metric type " + raw_metric +
                      " not found or not supported, supported: [L2 IP COSINE] (or MAX_SIM_*/DTW_* "
                      "compound forms thereof)";
                return Status::invalid_metric_type;
            }
        }
        return Status::success;
    }

    static bool
    CommonHasRawData() {
        return false;
    }

    static bool
    StaticHasRawData(const knowhere::BaseConfig& config, const IndexVersion& version) {
        return false;
    }

    bool
    HasRawData(const std::string& metric_type) const override {
        return false;
    }

    bool
    NeedBitsetExactCount() const override {
        FairReadLockGuard guard(*base_index_lock_);
        return base_index_->NeedBitsetExactCount();
    }

    void
    SetIdMapType(IdMap::Type type) override {
        // DataView and its nested base index share one compact id domain.
        FairWriteLockGuard guard(*base_index_lock_);
        IndexNode::SetIdMapType(type);
        base_index_->SetIdMapType(type);
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config> cfg) const override {
        FairReadLockGuard guard(*this->base_index_lock_);
        return base_index_->GetIndexMeta(std::move(cfg));
    }

    Status
    Serialize(BinarySet& binset) const override {
        LOG_KNOWHERE_ERROR_ << "Data View Index is parasitic on the raw data structure, do not Serialize.";
        return Status::not_implemented;
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> cfg) override {
        LOG_KNOWHERE_ERROR_ << "Data View Index is parasitic on the raw data structure, do not Deserialize";
        return Status::not_implemented;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg) override {
        LOG_KNOWHERE_ERROR_ << "Data View Index is parasitic on the raw data structure, do not DeserializeFromFile";
        return Status::not_implemented;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        auto base_index_cfg = BaseIndexNode::StaticCreateConfig();
        if (dynamic_cast<ScannConfig*>(base_index_cfg.get())) {
            return std::make_unique<ScannWithDataViewRefinerConfig>();
        } else if (dynamic_cast<IndexWithDataViewRefinerBaseConfig*>(base_index_cfg.get())) {
            return base_index_cfg;
        } else {
            return std::make_unique<IndexWithDataViewRefinerBaseConfig>();
        }
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        return StaticCreateConfig();
    }

    int64_t
    Dim() const override {
        FairReadLockGuard guard(*base_index_lock_);
        if (!this->refine_offset_index_) {
            return -1;
        }
        return refine_offset_index_->Dim();
    }

    int64_t
    Size() const override {
        FairReadLockGuard guard(*base_index_lock_);
        if constexpr (kStreaming) {
            return base_index_->Size() + (refine_offset_index_ ? refine_offset_index_->SizeInBytes() : 0);
        }
        return base_index_->Size();
    }

    int64_t
    Count() const override {
        FairReadLockGuard guard(*base_index_lock_);
        return base_index_->Count();
    }

    std::string
    Type() const override;

 private:
    static expected<DataSetPtr>
    RefinementError(const std::exception& error) {
        if (detail::IsCancellationException(error)) {
            return expected<DataSetPtr>::Err(Status::cancelled, error.what());
        }
        LOG_KNOWHERE_WARNING_ << "data view index inner error: " << error.what();
        return expected<DataSetPtr>::Err(Status::faiss_inner_error, error.what());
    }

    class iterator : public IndexIterator {
     public:
        iterator(std::shared_ptr<DataViewIndexFlat> refine_offset_index, IndexNode::IteratorPtr base_workspace,
                 std::unique_ptr<DataType[]>&& copied_query, bool larger_is_closer, bool use_quant,
                 float refine_ratio = 0.5f, bool retain_iterator_order = false)
            : IndexIterator(larger_is_closer, false, refine_ratio, retain_iterator_order),
              refine_offset_index_(refine_offset_index),
              copied_query_(std::move(copied_query)),
              base_workspace_(base_workspace) {
            refine_computer_ = SelectDataViewComputer(refine_offset_index->GetViewData(),
                                                      refine_offset_index->DataFormat(), refine_offset_index->Metric(),
                                                      refine_offset_index_->Dim(), refine_offset_index_->IsCosine(),
                                                      use_quant ? refine_offset_index_->GetQuantData() : nullptr);
            refine_computer_->set_query((const float*)copied_query_.get());
        }

        expected<std::pair<int64_t, float>>
        next_impl() override {
            if (!initialized_) {
                initialize();
            }
            if (!refine_) {
                return base_workspace_->Next();
            } else {
                if (refined_res_.empty()) {
                    return expected<std::pair<int64_t, float>>::Err(Status::knowhere_inner_error, "No more elements");
                }
                auto ret = refined_res_.top();
                refined_res_.pop();
                UpdateNext();
                if (retain_iterator_order_) {
                    while (true) {
                        auto has_next = has_next_impl();
                        if (!has_next.has_value()) {
                            return expected<std::pair<int64_t, float>>::Err(has_next.error(), has_next.what());
                        }
                        if (!has_next.value()) {
                            break;
                        }
                        auto next_ret = refined_res_.top();
                        if (next_ret.val >= ret.val) {
                            break;
                        }
                        refined_res_.pop();
                        UpdateNext();
                    }
                }
                return std::make_pair(MapResultId(ret.id), ret.val * sign_);
            }
        }

        expected<bool>
        has_next_impl() override {
            if (!initialized_) {
                initialize();
            }
            if (!refine_) {
                return base_workspace_->HasNext();
            } else {
                if (!refined_res_.empty()) {
                    return true;
                }
                return base_workspace_->HasNext();
            }
        }

        void
        initialize() override {
            if (initialized_) {
                throw std::runtime_error("initialize should not be called twice");
            }
            UpdateNext();
            initialized_ = true;
        }

     protected:
        float
        raw_distance(int64_t id) override {
            if (refine_computer_ == nullptr) {
                throw std::runtime_error("refine computer is null in offset refine index.");
            }
            if (refine_offset_index_->Count() <= id) {
                throw std::runtime_error("the id of result larger than index rows count.");
            }
            float dis = refine_computer_->operator()(id);
            dis = refine_offset_index_->IsCosine() ? dis / refine_offset_index_->GetDataNorm(id) : dis;
            return dis;
        }

     private:
        // Called from throwing contexts (initialize/next_impl); errors from the base workspace
        //   are rethrown as StatusException so GuardedCall at the public Next()/HasNext()
        //   boundary restores the original status instead of recoding it.
        void
        UpdateNext() {
            auto base_has_next = [&]() {
                auto has_next = base_workspace_->HasNext();
                if (!has_next.has_value()) {
                    throw StatusException(has_next.error(), has_next.what());
                }
                return has_next.value();
            };
            if (!base_has_next() || refine_ == false) {
                return;
            }
            while (base_has_next() && (refined_res_.empty() || refined_res_.size() < min_refine_size())) {
                auto next = base_workspace_->Next();
                if (!next.has_value()) {
                    throw StatusException(next.error(), next.what());
                }
                refined_res_.emplace(next.value().first, raw_distance(next.value().first) * sign_);
            }
        }

     private:
        bool initialized_ = false;
        std::shared_ptr<DataViewIndexFlat> refine_offset_index_ = nullptr;
        std::unique_ptr<DataType[]> copied_query_ = nullptr;
        IndexNode::IteratorPtr base_workspace_ = nullptr;
        std::unique_ptr<faiss::DistanceComputer> refine_computer_ = nullptr;
    };
    Status
    AppendStreaming(const DataSetPtr& dataset, const BaseConfig& config, const size_t* lims = nullptr);

    bool is_cosine_ = false;
    ViewDataOp view_data_op_;
    std::shared_ptr<DataViewIndexFlat>
        refine_offset_index_;                    // a data view flat index to maintain raw data without extra memory
    std::shared_ptr<BaseIndexNode> base_index_;  // Holds the encoded vectors used for coarse search.
    std::unique_ptr<FairRWLock>
        base_index_lock_;  // base_index_lock_ protect all concurrent writes/reads access of base_index_
};

namespace {
constexpr int64_t kBatchSize = 4096;
constexpr int64_t kRandomSeed = 1234;

template <typename DataType>
inline std::tuple<DataSetPtr, std::vector<float>>
ConvertToBaseIndexFp32DataSet(const DataSetPtr& src, bool is_cosine = false,
                              const std::optional<int64_t> start = std::nullopt,
                              const std::optional<int64_t> count = std::nullopt,
                              const std::optional<int64_t> filling_dim = std::nullopt) {
    auto src_dim = src->GetDim();
    auto des_dim = filling_dim.value_or(src_dim);
    auto fp32_ds = ConvertFromDataTypeIfNeeded<DataType>(src, start, count, filling_dim);
    if (is_cosine) {
        if (std::is_same_v<DataType, fp32> && src_dim == des_dim) {
            return CopyAndNormalizeDataset<fp32>(fp32_ds);
        } else {
            auto rows = fp32_ds->GetRows();
            auto norms_vec = NormalizeVecs((float*)fp32_ds->GetTensor(), rows, des_dim);
            return std::make_tuple(fp32_ds, norms_vec);
        }
    }
    return std::make_tuple(fp32_ds, std::vector<float>());
}

template <typename DataType, bool native>
inline std::tuple<DataSetPtr, std::vector<float>>
PrepareCoarseRows(const DataSetPtr& src, bool is_cosine, int64_t coarse_dim) {
    if constexpr (native) {
        if (!is_cosine) {
            return {src, std::vector<float>{}};
        }
    }
    return ConvertToBaseIndexFp32DataSet<DataType>(src, is_cosine, std::nullopt, std::nullopt, coarse_dim);
}
}  // namespace

template <typename DataType, typename BaseIndexNode>
Status
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Train(const DataSetPtr dataset,
                                                                      std::shared_ptr<Config> cfg,
                                                                      bool use_knowhere_build_pool) {
    BaseConfig& base_cfg = static_cast<BaseConfig&>(*cfg);
    this->is_cosine_ = IsMetricType(base_cfg.metric_type.value(), knowhere::metric::COSINE);
    auto dim = dataset->GetDim();
    auto train_rows = dataset->GetRows();
    auto data = dataset->GetTensor();
    auto refine_type_opt = GetRefineType(&base_cfg);
    if (refine_type_opt == std::nullopt) {
        LOG_KNOWHERE_WARNING_ << "fail to get refine type in config ";
        return Status::invalid_args;
    }
    auto refine_type = static_cast<RefineType>(refine_type_opt.value());
    // construct refiner
    const bool is_l2 = IsMetricType(*base_cfg.metric_type, metric::L2);
    if (!is_l2 && !is_cosine_ && !IsMetricType(*base_cfg.metric_type, metric::IP)) {
        return Status::invalid_metric_type;
    }
    const auto& refine_metric = is_l2 ? metric::L2 : metric::IP;
    // construct quant index and train:
    if constexpr (!kStreaming) {
        AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::TRAIN, dim);
    }
    auto base_index_dim = base_cfg.dim.value_or(dim);
    auto build_thread_num = base_cfg.num_build_thread;

    LOG_KNOWHERE_DEBUG_ << "Generate Base Index with dim: " << base_index_dim << std::endl;
    try {
        auto [coarse_rows, norms] = PrepareCoarseRows<DataType, kStreaming>(dataset, is_cosine_, base_index_dim);
        if constexpr (kStreaming) {
            {
                FairReadLockGuard guard(*base_index_lock_);
                if (refine_offset_index_) {
                    return Status::not_implemented;
                }
            }
            if (train_rows == 0 || dataset->GetClusterData()) {
                return Status::invalid_args;
            }
            if (emb_list_strategy_ && emb_list_strategy_->NeedsRawVectorStorage()) {
                std::shared_ptr<const float> rows(dataset, static_cast<const float*>(dataset->GetTensor()));
                view_data_op_ = [rows, dim](size_t doc_id) { return rows.get() + doc_id * dim; };
            }
            auto new_refiner = std::make_shared<DataViewIndexFlat>(
                dim, datatype_v<DataType>, refine_metric, this->view_data_op_, is_cosine_, refine_type, build_thread_num);
            new_refiner->Train(train_rows, data, use_knowhere_build_pool);
            auto new_base = std::make_shared<BaseIndexNode>(version_.VersionNumber(), nullptr);
            new_base->SetIdMapType(id_map_.type());
            RETURN_IF_ERROR(new_base->Train(coarse_rows, std::move(cfg), use_knowhere_build_pool));
            FairWriteLockGuard guard(*base_index_lock_);
            if (refine_offset_index_) {
                return Status::not_implemented;
            }
            base_index_ = std::move(new_base);
            refine_offset_index_ = std::move(new_refiner);
            return Status::success;
        }
        refine_offset_index_ = std::make_unique<DataViewIndexFlat>(
            dim, datatype_v<DataType>, refine_metric, this->view_data_op_, is_cosine_, refine_type, build_thread_num);
        refine_offset_index_->Train(train_rows, data, use_knowhere_build_pool);
        return base_index_->Train(coarse_rows, std::move(cfg), use_knowhere_build_pool);
    } catch (const StatusException& e) {
        return e.status();
    } catch (const std::bad_alloc&) {
        return Status::malloc_error;
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "data view index inner error: " << e.what();
        return Status::internal_error;
    }
}

template <typename DataType, typename BaseIndexNode>
Status
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::AppendStreaming(const DataSetPtr& dataset,
                                                                                const BaseConfig& config,
                                                                                const size_t* lims) try {
    const auto metric_type = get_sub_metric_type(*config.metric_type).value_or(*config.metric_type);
    const auto rows = dataset->GetRows();
    std::shared_ptr<BaseIndexNode> base;
    std::shared_ptr<DataViewIndexFlat> refiner;
    {
        FairReadLockGuard guard(*base_index_lock_);
        if (emb_list_raw_index_) {
            return Status::not_implemented;
        }
        base = base_index_;
        refiner = refine_offset_index_;
    }
    if (!refiner) {
        return Status::index_not_trained;
    }
    if (dataset->GetDim() != refiner->Dim() ||
        !IsMetricType(metric_type, refiner->IsCosine() ? metric::COSINE : refiner->Metric())) {
        return Status::invalid_args;
    }
    auto [coarse_rows, norms] = PrepareCoarseRows<DataType, true>(dataset, refiner->IsCosine(), refiner->Dim());
    auto batch = base->PrepareAdd(coarse_rows);
    FairWriteLockGuard guard(*base_index_lock_);
    if ((lims != nullptr) != (emb_list_offset_ != nullptr)) {
        return Status::invalid_args;
    }
    const auto old_count = refiner->Count();
    std::move(batch).Commit([&] {
        try {
            if (rows) {
                refiner->Add(rows, dataset->GetTensor(), norms.data(), false);
            }
            if (lims) {
                const auto status = AppendEmbListOffsetAndIdMap(lims, rows, GetEmbListCount(dataset));
                if (status != Status::success) {
                    throw StatusException(status, "could not append embedding-list offsets");
                }
            }
        } catch (...) {
            refiner->RollbackAdd(old_count);
            throw;
        }
    });
    return Status::success;
} catch (const StatusException& e) {
    return e.status();
} catch (const std::invalid_argument&) {
    return Status::invalid_args;
} catch (const std::length_error&) {
    return Status::arithmetic_overflow;
} catch (const std::bad_alloc&) {
    return Status::malloc_error;
}

template <typename DataType, typename BaseIndexNode>
Status
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Add(const DataSetPtr dataset,
                                                                    std::shared_ptr<Config> cfg,
                                                                    bool use_knowhere_build_pool) {
    if constexpr (kStreaming) {
        return AppendStreaming(dataset, static_cast<const BaseConfig&>(*cfg));
    }
    auto rows = dataset->GetRows();
    auto dim = dataset->GetDim();
    auto data = (const DataType*)dataset->GetTensor();
    AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::TRAIN, dim);
    Status add_stat;
    for (auto blk_i = 0; blk_i < rows; blk_i += kBatchSize) {
        auto blk_size = std::min(kBatchSize, rows - blk_i);
        auto [fp32_base_ds, norms] =
            ConvertToBaseIndexFp32DataSet<DataType>(dataset, is_cosine_, blk_i, blk_size, base_index_->Dim());
        try {
            refine_offset_index_->Add(blk_size, data + blk_i * dim, norms.data(), use_knowhere_build_pool);
        } catch (const std::exception& e) {
            LOG_KNOWHERE_WARNING_ << "data view index inner error: " << e.what();
            return Status::internal_error;
        }
        {
            FairWriteLockGuard guard(*this->base_index_lock_);
            add_stat = base_index_->Add(fp32_base_ds, cfg, use_knowhere_build_pool);
        }

        if (add_stat != Status::success) {
            return add_stat;
        }
    }
    return Status::success;
}

template <typename DataType, typename BaseIndexNode>
Status
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::AddEmbList(const DataSetPtr dataset,
                                                                           std::shared_ptr<Config> cfg,
                                                                           const size_t* lims, size_t num_rows,
                                                                           bool use_knowhere_build_pool) {
    if constexpr (kStreaming) {
        return AppendStreaming(dataset, static_cast<const BaseConfig&>(*cfg), lims);
    }
    if (emb_list_offset_ == nullptr || emb_list_offset_->offset.empty()) {
        LOG_KNOWHERE_WARNING_ << "emb_list offset is empty, should call BuildEmbList first";
        return Status::emb_list_inner_error;
    }

    auto& config = static_cast<BaseConfig&>(*cfg);
    auto original_metric_type = config.metric_type.value();
    auto el_metric_type_or = get_el_metric_type(original_metric_type);
    if (!el_metric_type_or.has_value()) {
        LOG_KNOWHERE_WARNING_ << "Invalid metric type for emb_list: " << original_metric_type;
        return Status::emb_list_inner_error;
    }
    auto el_metric_type = el_metric_type_or.value();
    auto sub_metric_type_or = get_sub_metric_type(original_metric_type);
    if (!sub_metric_type_or.has_value()) {
        LOG_KNOWHERE_WARNING_ << "Invalid sub metric type for emb_list: " << original_metric_type;
        return Status::emb_list_inner_error;
    }
    auto sub_metric_type = sub_metric_type_or.value();
    config.metric_type = sub_metric_type;

    {
        FairWriteLockGuard guard(*this->base_index_lock_);
        RETURN_IF_ERROR(this->AppendEmbListOffsetAndIdMap(lims, num_rows, GetEmbListCount(dataset)));
    }

    if (num_rows == 0) {
        return Status::success;
    }
    return Add(dataset, std::move(cfg), use_knowhere_build_pool);
}

template <typename DataType, typename BaseIndexNode>
expected<DataSetPtr>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Search(const DataSetPtr dataset,
                                                                       std::unique_ptr<Config> cfg,
                                                                       const BitsetView& bitset,
                                                                       milvus::OpContext* op_context) const {
    checkCancellation(op_context);
    auto& base_cfg = static_cast<BaseConfig&>(*cfg);
    const auto topk = base_cfg.k.value();
    const auto refine_with_quant = GetRefineWithQuant(&base_cfg);
    if (!refine_with_quant) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "missing refinement configuration");
    }
    std::shared_ptr<DataViewIndexFlat> refiner;
    expected<DataSetPtr> quant_res;
    {
        FairReadLockGuard guard(*base_index_lock_);
        refiner = refine_offset_index_;
        if (!refiner) {
            return expected<DataSetPtr>::Err(kStreaming ? Status::index_not_trained : Status::empty_index,
                                             "data view index has not been trained");
        }
        if constexpr (kStreaming) {
            const auto ratio = static_cast<const IndexWithDataViewRefinerBaseConfig&>(base_cfg).refine_ratio.value();
            const double requested = std::ceil(static_cast<double>(topk) * ratio);
            const auto cap = std::min<int64_t>(base_index_->Count(), std::numeric_limits<int32_t>::max());
            base_cfg.k = std::max(topk, static_cast<int32_t>(std::min<double>(requested, cap)));
        }
        AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::SEARCH, dataset->GetDim());
        auto coarse_queries =
            std::get<0>(PrepareCoarseRows<DataType, kStreaming>(dataset, refiner->IsCosine(), base_index_->Dim()));
        quant_res = base_index_->Search(coarse_queries, std::move(cfg), bitset, op_context);
    }
    if (!quant_res.has_value()) {
        return quant_res;
    }
    const auto nq = dataset->GetRows();
    checkCancellation(op_context);
    auto queries_lims = std::vector<idx_t>(nq + 1);
    auto reorder_k = quant_res.value()->GetDim();
    for (auto i = 0; i < nq + 1; i++) {
        queries_lims[i] = reorder_k * i;
    }
    auto refine_ids = quant_res.value()->GetIds();
    auto labels = std::make_unique<int64_t[]>(nq * topk);
    auto distances = std::make_unique<float[]>(nq * topk);
    try {
        refiner->SearchWithIds(nq, dataset->GetTensor(), queries_lims.data(), refine_ids, topk, distances.get(),
                               labels.get(), *refine_with_quant, {}, op_context);
    } catch (const std::exception& e) {
        return RefinementError(e);
    }
    checkCancellation(op_context);
    auto res = GenResultDataSet(nq, topk, std::move(labels), std::move(distances));
    this->MapSearchResultIdsToOutIds(res);
    return res;
}

template <typename DataType, typename BaseIndexNode>
expected<DataSetPtr>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::SearchEmbList(const DataSetPtr dataset,
                                                                              std::unique_ptr<Config> cfg,
                                                                              const BitsetView& bitset,
                                                                              milvus::OpContext* op_context) const {
    if constexpr (kStreaming) {
        return IndexNode::SearchEmbList(dataset, std::move(cfg), bitset, op_context);
    }
    FairReadLockGuard guard(*this->base_index_lock_);
    return IndexNode::SearchEmbList(dataset, std::move(cfg), bitset, op_context);
}

template <typename DataType, typename BaseIndexNode>
expected<DataSetPtr>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::CalcDistByStorageIds(
    const DataSetPtr dataset, const BitsetView& /*bitset*/, const int64_t* labels, const size_t labels_len,
    const bool is_cosine, milvus::OpContext* op_context) const {
    // EmbList reranking already holds the embedding-list lock while calling this storage-domain entry point.
    std::optional<FairReadLockGuard> guard;
    if constexpr (kStreaming) {
        guard.emplace(*base_index_lock_);
    }
    if (!emb_list_raw_index_ && !refine_offset_index_) {
        return expected<DataSetPtr>::Err(Status::index_not_trained, "data view index has not been trained");
    }
    if (this->emb_list_raw_index_) {
        return CalcDistByRawIndex(dataset, labels, labels_len, is_cosine, ThreadPool::GetGlobalSearchThreadPool(),
                                  op_context);
    }

    // CalcDistByStorageIds is a refine/rerank primitive: labels are already in the
    // backend compact id domain. Do not apply nullable public-id mapping here.
    const int64_t* labels_to_calc = labels;

    auto num_queries = dataset->GetRows();
    auto query_data = dataset->GetTensor();
    auto distances = std::make_unique<float[]>(num_queries * labels_len);
    try {
        bool refine_with_quant = false;
        refine_offset_index_->CalcDistByIDs(num_queries, query_data, labels_len, labels_to_calc, distances.get(),
                                            refine_with_quant, op_context);
    } catch (const std::exception& e) {
        return RefinementError(e);
    }
    // ids is not used in this context, so we pass an empty unique_ptr
    return GenResultDataSet(num_queries, labels_len, std::unique_ptr<faiss::idx_t[]>{}, std::move(distances));
};

template <typename DataType, typename BaseIndexNode>
expected<std::vector<IndexNode::IteratorPtr>>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::AnnIterator(const DataSetPtr dataset,
                                                                            std::unique_ptr<Config> cfg,
                                                                            const BitsetView& bitset,
                                                                            bool use_knowhere_search_pool,
                                                                            milvus::OpContext* op_context) const {
    checkCancellation(op_context);
    FairReadLockGuard guard(*base_index_lock_);
    if (!refine_offset_index_) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(
            kStreaming ? Status::index_not_trained : Status::empty_index, "data view index has not been trained");
    }
    auto& base_cfg = static_cast<BaseConfig&>(*cfg);
    const bool retain_order = base_cfg.retain_iterator_order.value_or(false);
    auto dim = dataset->GetDim();
    auto nq = dataset->GetRows();
    auto data = dataset->GetTensor();
    AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::ITERATOR, dim);
    auto refine_ratio = base_cfg.iterator_refine_ratio.value();
    auto larger_is_closer = IsMetricType(base_cfg.metric_type.value(), knowhere::metric::IP) || is_cosine_;
    auto refine_with_quant_opt = GetRefineWithQuant(&base_cfg);
    if (refine_with_quant_opt == std::nullopt) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(
            Status::invalid_args, "Wrong Config, GetRefineWithQuant failed in AnnIterator.");
    }
    auto refine_with_quant = refine_with_quant_opt.value();

    auto base_index_ds = std::get<0>(PrepareCoarseRows<DataType, kStreaming>(dataset, is_cosine_, base_index_->Dim()));
    auto base_index_init = base_index_->AnnIterator(base_index_ds, std::move(cfg), bitset,
                                                    use_knowhere_search_pool, op_context);
    if (!base_index_init.has_value()) {
        return base_index_init;
    }
    auto base_workspace_iters = base_index_init.value();
    if (base_workspace_iters.size() != (size_t)nq) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(
            Status::internal_error, "quant workspace is not equal to the rows count of input dataset.");
    }
    const auto& id_map = this->GetIdMap();
    const auto* result_id_map = this->SearchResultIdMap(id_map);
    auto vec = std::vector<IndexNode::IteratorPtr>(nq, nullptr);
    for (auto i = 0; i < nq; i++) {
        auto cur_query = (const DataType*)data + i * dim;
        std::unique_ptr<DataType[]> copied_query = nullptr;
        copied_query = std::make_unique<DataType[]>(dim);
        std::copy_n(cur_query, dim, copied_query.get());
        auto it = std::shared_ptr<iterator>(new iterator(this->refine_offset_index_, base_workspace_iters[i],
                                                         std::move(copied_query), larger_is_closer, refine_with_quant,
                                                         refine_ratio, retain_order));
        it->SetResultIdMap(result_id_map);
        vec[i] = it;
    }
    return vec;
}

template <typename DataType, typename BaseIndexNode>
std::string
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Type() const {
    return base_index_->Type() + "_DVR";
}

}  // namespace knowhere
#endif
