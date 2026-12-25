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
#include <concepts>
#include <functional>
#include <random>
#include <stdexcept>

#include "faiss/utils/random.h"
#include "index/data_view_dense_index/data_view_dense_index.h"
#include "index/data_view_dense_index/data_view_index_config.h"
#include "knowhere/comp/rw_lock.h"
#include "knowhere/context.h"
#include "knowhere/index/index_node.h"

namespace knowhere {

class DataViewIndexFlat;

namespace detail {

template <typename BaseNode>
concept HasPreparedAdd =
    requires(BaseNode& base, const DataSetPtr& ds, std::function<void()> hook) { base.PrepareAdd(ds).Commit(hook); };

template <typename BaseNode>
concept NativeDataTypeBaseIndex = requires {
    { BaseNode::kAcceptsNativeDataType } -> std::convertible_to<bool>;
} && BaseNode::kAcceptsNativeDataType;

}  // namespace detail

/*
IndexNodeWithDataViewRefiner is a just in time index, support concurrent build and search.
This kind of index will not keep raw data anymore, so init it with a get raw data function(ViewDataOp).
And it maintain a basic index (code size < raw data size) and a refiner.
If metric == Cosine, base index will normalize all vectors, and replaced with Inner product;
refine_index will compute the IP distances, and divide by ||x|| and ||y||.
*/
template <typename DataType, typename BaseIndexNode>
class IndexNodeWithDataViewRefiner : public IndexNode {
    static_assert(KnowhereFloatTypeCheck<DataType>::value);

 public:
    IndexNodeWithDataViewRefiner(const int32_t& version, const Object& object) : IndexNode(version) {
        auto data_view_index_pack = dynamic_cast<const Pack<ViewDataOp>*>(&object);
        if (data_view_index_pack == nullptr || !data_view_index_pack->GetPack()) {
            throw StatusException(Status::invalid_args, "a data view index requires a ViewDataOp");
        }
        view_data_op_ = data_view_index_pack->GetPack();
        base_index_ = std::make_unique<BaseIndexNode>(version, nullptr);
        base_index_lock_ = std::make_unique<FairRWLock>();
        emb_list_lock_ = std::make_unique<FairRWLock>();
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

    expected<DataSetPtr>
    GetEmbListByIds(const DataSetPtr dataset, const std::string& metric_type,
                    milvus::OpContext* op_context) const override {
        FairReadLockGuard guard(*emb_list_lock_);
        return IndexNode::GetEmbListByIds(dataset, metric_type, op_context);
    }

    Status
    AddEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg, const size_t* lims, size_t num_rows,
               bool use_knowhere_build_pool) override;

    Status
    BuildEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg, const size_t* lims, size_t num_rows,
                 size_t num_el, bool use_knowhere_build_pool, milvus::OpContext* op_context) override {
        {
            FairReadLockGuard guard(*this->base_index_lock_);
            if (this->refine_offset_index_ != nullptr) {
                LOG_KNOWHERE_WARNING_ << "data view index is already trained; online rebuild is not supported";
                return Status::not_implemented;
            }
        }
        return IndexNode::BuildEmbList(dataset, std::move(cfg), lims, num_rows, num_el, use_knowhere_build_pool,
                                       op_context);
    }

    std::optional<size_t>
    GetQueryCodeSize(const DataSetPtr dataset) const override {
        FairReadLockGuard guard(*this->base_index_lock_);
        return refine_offset_index_ ? refine_offset_index_->GetQueryCodeSize() : std::nullopt;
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
        FairReadLockGuard guard(*this->base_index_lock_);
        return base_index_ != nullptr && base_index_->NeedBitsetExactCount();
    }

    expected<PreparedBitset>
    PrepareBitset(BitsetView bitset) const override {
        if (emb_list_offset_ == nullptr || bitset.num_bits() == 0) {
            return IndexNode::PrepareBitset(bitset);
        }
        // CalcBitsetCount walks the list offsets, which AddEmbList may reallocate.
        FairReadLockGuard guard(*emb_list_lock_);
        return IndexNode::PrepareBitset(bitset);
    }

    void
    SetIdMapType(IdMap::Type type) override {
        // DataView and its nested base index share one compact id domain.
        FairWriteLockGuard guard(*this->base_index_lock_);
        IndexNode::SetIdMapType(type);
        if (base_index_ != nullptr) {
            base_index_->SetIdMapType(type);
        }
    }

    expected<DataSetPtr>
    GetIndexMeta(std::unique_ptr<Config> cfg) const override {
        if (!this->base_index_) {
            return expected<DataSetPtr>::Err(Status::empty_index, "Data View Index not maintain raw data.");
        }
        FairReadLockGuard guard(*this->base_index_lock_);
        auto meta = this->base_index_->GetIndexMeta(std::move(cfg));
        return meta;
    }

    Status
    Serialize(BinarySet& binset) const override {
        LOG_KNOWHERE_ERROR_ << "Data View Index is parasitic on the raw data structure, do not Serialize.";
        return Status::not_implemented;
    }

    Status
    Deserialize(const BinarySet& binset, std::shared_ptr<Config> cfg, milvus::OpContext* op_context) override {
        LOG_KNOWHERE_ERROR_ << "Data View Index is parasitic on the raw data structure, do not Deserialize";
        return Status::not_implemented;
    }

    Status
    DeserializeFromFile(const std::string& filename, std::shared_ptr<Config> cfg,
                        milvus::OpContext* op_context) override {
        LOG_KNOWHERE_ERROR_ << "Data View Index is parasitic on the raw data structure, do not DeserializeFromFile";
        return Status::not_implemented;
    }

    static std::unique_ptr<BaseConfig>
    StaticCreateConfig() {
        auto base_index_cfg = BaseIndexNode::StaticCreateConfig();
        if (dynamic_cast<ScannConfig*>(base_index_cfg.get())) {
            return std::make_unique<ScannWithDataViewRefinerConfig>();
        }
        if (dynamic_cast<IndexWithDataViewRefinerBaseConfig*>(base_index_cfg.get())) {
            return base_index_cfg;
        }
        return std::make_unique<IndexWithDataViewRefinerBaseConfig>();
    }

    std::unique_ptr<BaseConfig>
    CreateConfig() const override {
        if (base_index_->Type() == IndexEnum::INDEX_FAISS_SCANN) {
            return std::make_unique<ScannWithDataViewRefinerConfig>();
        }
        auto base_index_cfg = base_index_->CreateConfig();
        if (dynamic_cast<IndexWithDataViewRefinerBaseConfig*>(base_index_cfg.get())) {
            return base_index_cfg;
        }
        return std::make_unique<IndexWithDataViewRefinerBaseConfig>();
    }

    int64_t
    Dim() const override {
        FairReadLockGuard guard(*this->base_index_lock_);
        if (!this->refine_offset_index_) {
            return -1;
        }
        return this->refine_offset_index_->Dim();
    }

    int64_t
    Size() const override {
        if (this->base_index_) {
            FairReadLockGuard guard(*this->base_index_lock_);
            auto size = this->base_index_->Size();
            if constexpr (detail::HasPreparedAdd<BaseIndexNode>) {
                size +=
                    this->refine_offset_index_ ? static_cast<int64_t>(this->refine_offset_index_->SizeInBytes()) : 0;
            }
            return size;
        }
        return 0;
    }

    int64_t
    Count() const override {
        if (this->base_index_) {
            FairReadLockGuard guard(*this->base_index_lock_);
            auto count = this->base_index_->Count();
            return count;
        }
        return 0;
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
                 float refine_ratio = 0.5f, bool retain_iterator_order = false, bool convert_l2_to_cosine = false)
            : IndexIterator(larger_is_closer, false, refine_ratio, retain_iterator_order),
              refine_offset_index_(refine_offset_index),
              copied_query_(std::move(copied_query)),
              base_workspace_(base_workspace),
              convert_l2_to_cosine_(convert_l2_to_cosine) {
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
                auto next = base_workspace_->Next();
                if (!next.has_value()) {
                    return next;
                }
                const int64_t out_id = MapResultId(next.value().first);
                // SCANN_DVR adapts COSINE to L2 over unit-normalized vectors, so ||x - y||^2 = 2 - 2 * cos(x, y).
                const float dist = convert_l2_to_cosine_ ? (1.0f - 0.5f * next.value().second) : next.value().second;
                return std::make_pair(out_id, dist);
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
        bool convert_l2_to_cosine_ = false;
    };

    static std::tuple<DataSetPtr, std::vector<float>>
    PrepareCoarseRows(const DataSetPtr& src, bool is_cosine, std::optional<int64_t> start = std::nullopt,
                      std::optional<int64_t> count = std::nullopt, std::optional<int64_t> filling_dim = std::nullopt);

 protected:
    std::shared_ptr<DataViewIndexFlat>
        refine_offset_index_;  // a data view flat index to maintain raw data without extra memory

 private:
    bool is_cosine_ = false;
    int64_t base_index_dim_ = 0;
    ViewDataOp view_data_op_;
    std::unique_ptr<BaseIndexNode> base_index_;  // base_index holds coarse quantized codes in memory
    std::unique_ptr<FairRWLock>
        base_index_lock_;  // base_index_lock_ protect all concurrent writes/reads access of base_index_
    // Protects EmbList metadata (emb_list_offset_, id_map_, emb_list_strategy_) across growing AddEmbList and reads.
    // Lock order when both are acquired: emb_list_lock_ -> base_index_lock_.
    std::unique_ptr<FairRWLock> emb_list_lock_;
};

namespace {
constexpr int64_t kBatchSize = 4096;
constexpr int64_t kRandomSeed = 1234;
constexpr const char* kIndexNodeSuffixWithDataViewRefiner = "_DVR";  // short express of Data View Refine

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
}  // namespace

template <typename DataType, typename BaseIndexNode>
std::tuple<DataSetPtr, std::vector<float>>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::PrepareCoarseRows(const DataSetPtr& src, bool is_cosine,
                                                                         std::optional<int64_t> start,
                                                                         std::optional<int64_t> count,
                                                                         std::optional<int64_t> filling_dim) {
    if constexpr (detail::NativeDataTypeBaseIndex<BaseIndexNode>) {
        const auto src_rows = src->GetRows();
        const auto src_dim = src->GetDim();
        const int64_t des_dim = filling_dim.value_or(src_dim);
        const int64_t off = start.value_or(0);
        const int64_t n = count.value_or(src_rows - off);
        if (des_dim == src_dim) {
            DataSetPtr slice = src;
            if (off != 0 || n != src_rows) {
                const auto* raw = static_cast<const DataType*>(src->GetTensor());
                slice = GenDataSet(n, src_dim, raw + off * src_dim);
            }
            if (is_cosine) {
                return CopyAndNormalizeDataset<DataType>(slice);
            }
            return {std::move(slice), {}};
        }
        auto* padded = n > 0 ? new DataType[static_cast<size_t>(n) * static_cast<size_t>(des_dim)]() : nullptr;
        if (n > 0) {
            const auto* raw = static_cast<const DataType*>(src->GetTensor());
            const int64_t copy_dim = std::min(src_dim, des_dim);
            for (int64_t i = 0; i < n; ++i) {
                std::copy_n(raw + (off + i) * src_dim, copy_dim, padded + i * des_dim);
            }
        }
        auto native_ds = GenDataSet(n, des_dim, padded);
        native_ds->SetIsOwner(padded != nullptr);
        if (is_cosine) {
            auto norms = NormalizeVecs<DataType>(padded, static_cast<size_t>(n), static_cast<int32_t>(des_dim));
            return {std::move(native_ds), std::move(norms)};
        }
        return {std::move(native_ds), {}};
    }
    return ConvertToBaseIndexFp32DataSet<DataType>(src, is_cosine, start, count, filling_dim);
}

template <typename DataType, typename BaseIndexNode>
Status
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Train(const DataSetPtr dataset, std::shared_ptr<Config> cfg,
                                                             bool use_knowhere_build_pool) {
    if (dataset == nullptr || cfg == nullptr || dataset->GetRows() <= 0 || dataset->GetDim() <= 0 ||
        dataset->GetTensor() == nullptr) {
        return Status::invalid_args;
    }
    BaseConfig& base_cfg = static_cast<BaseConfig&>(*cfg);
    if (!base_cfg.metric_type.has_value()) {
        return Status::invalid_args;
    }
    const auto& metric_str = base_cfg.metric_type.value();
    const bool is_cosine = IsMetricType(metric_str, knowhere::metric::COSINE);
    const bool is_l2 = IsMetricType(metric_str, knowhere::metric::L2);
    const bool is_ip = IsMetricType(metric_str, knowhere::metric::IP);
    if (!is_cosine && !is_l2 && !is_ip) {
        return Status::invalid_metric_type;
    }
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
    const MetricType refine_metric = is_cosine ? metric::IP : (is_l2 ? metric::L2 : metric::IP);
    FairWriteLockGuard guard(*this->base_index_lock_);
    if (this->refine_offset_index_ != nullptr) {
        LOG_KNOWHERE_WARNING_ << "data view index is already trained; online rebuild is not supported";
        return Status::not_implemented;
    }
    if (this->emb_list_strategy_ != nullptr && this->emb_list_strategy_->NeedsRawVectorStorage()) {
        std::shared_ptr<const DataType> rows(dataset, static_cast<const DataType*>(dataset->GetTensor()));
        this->view_data_op_ = [rows, dim](size_t doc_id) { return rows.get() + doc_id * dim; };
    }

    // construct quant index and train:
    AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::TRAIN, dim);
    auto base_index_dim = static_cast<int64_t>(base_cfg.dim.value_or(dim));
    auto build_thread_num = base_cfg.num_build_thread;

    LOG_KNOWHERE_DEBUG_ << "Generate Base Index with dim: " << base_index_dim << std::endl;
    auto coarse_train_ds = std::get<0>(PrepareCoarseRows(dataset, is_cosine, 0, train_rows, base_index_dim));
    std::shared_ptr<DataViewIndexFlat> new_refiner;
    try {
        new_refiner = std::make_shared<DataViewIndexFlat>(dim, datatype_v<DataType>, refine_metric, this->view_data_op_,
                                                          is_cosine, refine_type, build_thread_num);
        new_refiner->Train(train_rows, data, use_knowhere_build_pool);
    } catch (const std::bad_alloc&) {
        return Status::malloc_error;
    } catch (const std::exception& e) {
        LOG_KNOWHERE_WARNING_ << "data view index inner error: " << e.what();
        return Status::internal_error;
    }
    Status status = base_index_->Train(coarse_train_ds, cfg, use_knowhere_build_pool);
    if (status != Status::success) {
        return status;
    }
    this->is_cosine_ = is_cosine;
    this->base_index_dim_ = base_index_->Dim() > 0 ? base_index_->Dim() : base_index_dim;
    this->refine_offset_index_ = std::move(new_refiner);
    return Status::success;
}

template <typename DataType, typename BaseIndexNode>
Status
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Add(const DataSetPtr dataset, std::shared_ptr<Config> cfg,
                                                           bool use_knowhere_build_pool) {
    std::shared_ptr<DataViewIndexFlat> refiner;
    bool is_cosine = false;
    int64_t base_index_dim = 0;
    {
        FairReadLockGuard guard(*this->base_index_lock_);
        refiner = this->refine_offset_index_;
        is_cosine = this->is_cosine_;
        base_index_dim = this->base_index_dim_;
    }
    if (this->base_index_ == nullptr || refiner == nullptr) {
        return Status::index_not_trained;
    }
    if (dataset == nullptr || cfg == nullptr || dataset->GetRows() < 0) {
        return Status::invalid_args;
    }
    auto rows = dataset->GetRows();
    if (rows == 0) {
        return Status::success;
    }
    if (dataset->GetDim() != refiner->Dim()) {
        return Status::invalid_args;
    }
    auto dim = dataset->GetDim();
    auto data = static_cast<const DataType*>(dataset->GetTensor());
    if (data == nullptr) {
        return Status::invalid_args;
    }
    AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::TRAIN, dim);
    if constexpr (detail::HasPreparedAdd<BaseIndexNode>) {
        // Prepare and commit the entire Add batch as one atomic unit so failures on later rows
        // never leave earlier blocks partially published.
        auto [base_ds, norms] = PrepareCoarseRows(dataset, is_cosine, std::nullopt, std::nullopt, base_index_dim);
        const float* norms_ptr = norms.empty() ? nullptr : norms.data();
        try {
            auto prepared = [&] {
                FairReadLockGuard guard(*this->base_index_lock_);
                return base_index_->PrepareAdd(base_ds);
            }();
            FairWriteLockGuard guard(*this->base_index_lock_);
            const auto old_count = refiner->Count();
            std::move(prepared).Commit([&] {
                try {
                    refiner->Add(rows, data, norms_ptr, use_knowhere_build_pool);
                } catch (...) {
                    refiner->RollbackAdd(old_count);
                    throw;
                }
            });
        } catch (const std::invalid_argument& e) {
            LOG_KNOWHERE_WARNING_ << "data view index invalid add args: " << e.what();
            return Status::invalid_args;
        } catch (const std::length_error& e) {
            LOG_KNOWHERE_WARNING_ << "data view index add length error: " << e.what();
            return Status::arithmetic_overflow;
        } catch (const std::bad_alloc&) {
            return Status::malloc_error;
        } catch (const std::exception& e) {
            if (detail::IsCancellationException(e)) {
                return Status::cancelled;
            }
            LOG_KNOWHERE_WARNING_ << "data view index inner error: " << e.what();
            return Status::internal_error;
        }
        return Status::success;
    } else {
        for (int64_t blk_i = 0; blk_i < rows; blk_i += kBatchSize) {
            const int64_t blk_size = std::min<int64_t>(kBatchSize, rows - blk_i);
            auto [base_ds, norms] = PrepareCoarseRows(dataset, is_cosine, blk_i, blk_size, base_index_dim);
            const float* norms_ptr = norms.empty() ? nullptr : norms.data();
            try {
                refiner->Add(blk_size, data + blk_i * dim, norms_ptr, use_knowhere_build_pool);
            } catch (const std::exception& e) {
                LOG_KNOWHERE_WARNING_ << "data view index inner error: " << e.what();
                return Status::internal_error;
            }
            Status add_stat;
            {
                FairWriteLockGuard guard(*this->base_index_lock_);
                add_stat = base_index_->Add(base_ds, cfg, use_knowhere_build_pool);
            }

            if (add_stat != Status::success) {
                return add_stat;
            }
        }
        return Status::success;
    }
}

template <typename DataType, typename BaseIndexNode>
Status
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::AddEmbList(const DataSetPtr dataset, std::shared_ptr<Config> cfg,
                                                                  const size_t* lims, size_t num_rows,
                                                                  bool use_knowhere_build_pool) {
    {
        FairReadLockGuard guard(*this->base_index_lock_);
        if (this->emb_list_raw_index_ != nullptr) {
            return Status::not_implemented;
        }
        if (this->base_index_ == nullptr || this->refine_offset_index_ == nullptr) {
            return Status::index_not_trained;
        }
    }
    // Lock order: emb_list_lock_ (write) here -> base_index_lock_ (read/write inside Add).
    return this->AddEmbListWithLock(*this->emb_list_lock_, dataset, std::move(cfg), lims, num_rows,
                                    use_knowhere_build_pool);
}

template <typename DataType, typename BaseIndexNode>
expected<DataSetPtr>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Search(const DataSetPtr dataset, std::unique_ptr<Config> cfg,
                                                              const BitsetView& bitset,
                                                              milvus::OpContext* op_context) const {
    std::shared_ptr<DataViewIndexFlat> refiner;
    bool is_cosine = false;
    int64_t base_index_dim = 0;
    {
        FairReadLockGuard guard(*this->base_index_lock_);
        refiner = this->refine_offset_index_;
        is_cosine = this->is_cosine_;
        base_index_dim = this->base_index_dim_;
    }
    if (this->base_index_ == nullptr || refiner == nullptr) {
        LOG_KNOWHERE_WARNING_ << "search on empty index";
        return expected<DataSetPtr>::Err(Status::empty_index, "index not is trained.");
    }
    if (dataset == nullptr || cfg == nullptr || dataset->GetRows() < 0 || dataset->GetDim() != refiner->Dim() ||
        (dataset->GetRows() > 0 && dataset->GetTensor() == nullptr)) {
        return expected<DataSetPtr>::Err(Status::invalid_args, "invalid search dataset or config.");
    }
    BaseConfig& base_cfg = static_cast<BaseConfig&>(*cfg);
    auto nq = dataset->GetRows();
    auto dim = dataset->GetDim();
    auto topk = base_cfg.k.value();
    auto refine_with_quant_opt = GetRefineWithQuant(&base_cfg);
    if (refine_with_quant_opt == std::nullopt) {
        LOG_KNOWHERE_WARNING_ << "fail to get refine with quant in config ";
        return expected<DataSetPtr>::Err(Status::invalid_args, "Wrong Config, GetRefineWithQuant failed in Search.");
    }
    auto refine_with_quant = refine_with_quant_opt.value();
    // basic search
    AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::SEARCH, dim, std::max<int64_t>(topk, refiner->Count()));
    auto base_index_ds = std::get<0>(PrepareCoarseRows(dataset, is_cosine, std::nullopt, std::nullopt, base_index_dim));
    knowhere::expected<knowhere::DataSetPtr> quant_res;
    {
        FairReadLockGuard guard(*this->base_index_lock_);
        quant_res = base_index_->Search(base_index_ds, std::move(cfg), bitset, op_context);
    }
    if (!quant_res.has_value()) {
        return quant_res;
    }
    if (op_context != nullptr && op_context->cancellation_token.isCancellationRequested()) {
        return expected<DataSetPtr>::Err(Status::cancelled, "cancelled by the caller");
    }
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
                               labels.get(), refine_with_quant, {}, op_context);
        checkCancellation(op_context);
    } catch (const std::exception& e) {
        return RefinementError(e);
    }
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
    // Lock order: emb_list_lock_ (read) here -> base_index_lock_ (read) inside Search().
    FairReadLockGuard guard(*this->emb_list_lock_);
    return IndexNode::SearchEmbList(dataset, std::move(cfg), bitset, op_context);
}

template <typename DataType, typename BaseIndexNode>
expected<DataSetPtr>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::CalcDistByStorageIds(
    const DataSetPtr dataset, const BitsetView& /*bitset*/, const int64_t* labels, const size_t labels_len,
    const bool is_cosine, milvus::OpContext* op_context) const {
    if (this->emb_list_raw_index_) {
        return CalcDistByRawIndex(dataset, labels, labels_len, is_cosine, ThreadPool::GetGlobalSearchThreadPool(),
                                  op_context);
    }
    std::shared_ptr<DataViewIndexFlat> refiner;
    {
        FairReadLockGuard guard(*this->base_index_lock_);
        refiner = this->refine_offset_index_;
    }
    if (!refiner) {
        return expected<DataSetPtr>::Err(Status::empty_index, "Data View Index not trained.");
    }
    auto nq = dataset->GetRows();
    auto queries_lims = std::vector<idx_t>(nq + 1);
    for (auto i = 0; i < nq + 1; i++) {
        queries_lims[i] = labels_len;
    }
    auto res_ids = std::make_unique<int64_t[]>(nq * labels_len);
    auto res_dists = std::make_unique<float[]>(nq * labels_len);
    try {
        refiner->CalcDistByIDs(nq, dataset->GetTensor(), labels_len, labels, res_dists.get(), res_ids.get(),
                               op_context);
        checkCancellation(op_context);
    } catch (const std::exception& e) {
        return RefinementError(e);
    }
    return GenResultDataSet(nq, labels_len, std::move(res_ids), std::move(res_dists));
}

template <typename DataType, typename BaseIndexNode>
expected<std::vector<IndexNode::IteratorPtr>>
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::AnnIterator(const DataSetPtr dataset,
                                                                   std::unique_ptr<Config> cfg,
                                                                   const BitsetView& bitset,
                                                                   bool use_knowhere_search_pool,
                                                                   milvus::OpContext* op_context) const {
    std::shared_ptr<DataViewIndexFlat> refiner;
    bool is_cosine = false;
    int64_t base_index_dim = 0;
    {
        FairReadLockGuard guard(*this->base_index_lock_);
        refiner = this->refine_offset_index_;
        is_cosine = this->is_cosine_;
        base_index_dim = this->base_index_dim_;
    }
    if (this->base_index_ == nullptr || refiner == nullptr) {
        LOG_KNOWHERE_WARNING_ << "search on empty index";
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::empty_index, "index not is trained.");
    }
    if (dataset == nullptr || cfg == nullptr || dataset->GetRows() < 0 || dataset->GetDim() != refiner->Dim() ||
        (dataset->GetRows() > 0 && dataset->GetTensor() == nullptr)) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(Status::invalid_args,
                                                                  "invalid iterator dataset or config.");
    }

    auto dim = dataset->GetDim();
    auto nq = dataset->GetRows();
    auto data = dataset->GetTensor();
    const bool retain_iterator_order = static_cast<const BaseConfig&>(*cfg).retain_iterator_order.value_or(false);
    AdaptToBaseIndexConfig(cfg.get(), PARAM_TYPE::ITERATOR, dim);
    const auto& base_cfg = static_cast<const BaseConfig&>(*cfg);
    auto refine_ratio = base_cfg.iterator_refine_ratio.value();
    auto larger_is_closer = IsMetricType(base_cfg.metric_type.value(), knowhere::metric::IP) || is_cosine;
    const bool convert_l2_to_cosine = is_cosine && base_cfg.metric_type.has_value() &&
                                      IsMetricType(base_cfg.metric_type.value(), knowhere::metric::L2);
    auto refine_with_quant_opt = GetRefineWithQuant(&base_cfg);
    if (refine_with_quant_opt == std::nullopt) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(
            Status::invalid_args, "Wrong Config, GetRefineWithQuant failed in AnnIterator.");
    }
    auto refine_with_quant = refine_with_quant_opt.value();

    auto base_index_ds = std::get<0>(PrepareCoarseRows(dataset, is_cosine, std::nullopt, std::nullopt, base_index_dim));
    knowhere::expected<std::vector<knowhere::IndexNode::IteratorPtr>> base_index_init;
    {
        FairReadLockGuard guard(*this->base_index_lock_);
        base_index_init =
            base_index_->AnnIterator(base_index_ds, std::move(cfg), bitset, use_knowhere_search_pool, op_context);
    }
    if (!base_index_init.has_value()) {
        return base_index_init;
    }

    auto base_workspace_iters = std::move(base_index_init.value());
    if (base_workspace_iters.size() != static_cast<size_t>(nq)) {
        return expected<std::vector<IndexNode::IteratorPtr>>::Err(
            Status::internal_error, "quant workspace is not equal to the rows count of input dataset.");
    }
    const auto& id_map = this->GetIdMap();
    const auto* result_id_map = this->SearchResultIdMap(id_map);
    auto vec = std::vector<IndexNode::IteratorPtr>(nq, nullptr);
    for (int i = 0; i < nq; ++i) {
        auto cur_query = static_cast<const DataType*>(data) + i * dim;
        std::unique_ptr<DataType[]> copied_query = nullptr;
        copied_query = std::make_unique<DataType[]>(dim);
        std::copy_n(cur_query, dim, copied_query.get());
        auto it = std::shared_ptr<iterator>(new iterator(refiner, base_workspace_iters[i], std::move(copied_query),
                                                         larger_is_closer, refine_with_quant, refine_ratio,
                                                         retain_iterator_order, convert_l2_to_cosine));
        it->SetResultIdMap(result_id_map);
        vec[i] = it;
    }
    return vec;
}

template <typename DataType, typename BaseIndexNode>
std::string
IndexNodeWithDataViewRefiner<DataType, BaseIndexNode>::Type() const {
    return base_index_->Type() + kIndexNodeSuffixWithDataViewRefiner;
}

}  // namespace knowhere
#endif
