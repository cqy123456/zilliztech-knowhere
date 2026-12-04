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

#include <algorithm>
#include <atomic>
#include <numeric>

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "folly/CancellationToken.h"
#include "knowhere/bitsetview.h"
#include "knowhere/comp/brute_force.h"
#include "knowhere/comp/index_param.h"
#include "knowhere/comp/knowhere_check.h"
#include "knowhere/comp/knowhere_config.h"
#include "knowhere/context.h"
#include "knowhere/index/index_factory.h"
#include "knowhere/log.h"
#include "knowhere/object.h"
#include "simd/hook.h"
#include "utils.h"

namespace {
constexpr float kKnnRecallThreshold = 0.6f;
constexpr float kEmbListRecallThreshold = 0.6f;  // same as kKnnRecallThreshold
constexpr float kBruteForceRecallThreshold = 0.95f;
constexpr int kCosineMaxMissNum = 5;

std::string
DvrIndexType() {
    using namespace knowhere::IndexEnum;
    const std::string type = INDEX_FAISS_SCANN_DVR;
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("SCANN_DVR requires PQ fast scan");
    }
    return type;
}
}  // namespace

TEST_CASE("DVR persistence leaves binary sets and live mappings intact", "[dvr_persistence]") {
    using namespace knowhere;
    const auto type = DvrIndexType();
    const bool nullable = GENERATE(false, true);
    CAPTURE(type, nullable);
    constexpr size_t docs = 32, dim = 16;
    const auto data = GenEmbListDataSet(docs * 2, dim, 431, 2);
    ViewDataOp view = [data](size_t token) { return static_cast<const float*>(data->GetTensor()) + token * dim; };
    std::vector<int32_t> ids(docs);
    if (nullable) {
        for (size_t i = 0; i < docs; ++i) {
            ids[i] = static_cast<int32_t>(i * 2 + 1);
        }
        data->SetIdMapData(IdMapData::FromIds(ids.data(), docs, docs * 2));
    }
    const auto version = GenTestEmbListVersionList();
    auto index = IndexFactory::Instance().Create<fp32>(type, version, Pack(view)).value();
    Json config = {{"dim", dim}, {"metric_type", metric::MAX_SIM_IP}, {"nlist", 1}, {"nprobe", 1}, {"k", 1}};
    REQUIRE(index.Build(data, config, false, BuildOptions{.growing = nullable}) == Status::success);
    const auto logical_rows = index.LogicalCount().value();
    const auto valid_rows = index.ValidCount().value();
    auto before = index.Search(data, config, nullptr);
    REQUIRE(before.has_value());
    REQUIRE(before.value()->GetRows() == docs);

    BinarySet binary;
    binary.Append(meta::EMB_LIST_META, std::make_shared<Binary>());
    const auto original = binary.binary_map_;
    REQUIRE(index.Serialize(binary) == Status::not_implemented);
    REQUIRE(binary.binary_map_ == original);
    auto inspect = index.InspectLoadRequirements(binary, config);
    REQUIRE_FALSE(inspect.has_value());
    REQUIRE(inspect.error() == Status::not_implemented);

    const uint8_t validity = 1;
    LoadOptions options{.validity = ValidityView{&validity, 1, 2}};
    REQUIRE(index.Deserialize(binary, config, options) == Status::not_implemented);
    REQUIRE(index.DeserializeFromFile("unused-dvr-index", config, options) == Status::not_implemented);
    REQUIRE(index.Node()->GetIdMap().type() == (nullable ? IdMap::Type::GROWING : IdMap::Type::DISABLED));
    REQUIRE(index.LogicalCount().value() == logical_rows);
    REQUIRE(index.ValidCount().value() == valid_rows);
    auto after = index.Search(data, config, nullptr);
    REQUIRE(after.has_value());
    REQUIRE(after.value()->GetRows() == docs);
    REQUIRE(std::equal(before.value()->GetIds(), before.value()->GetIds() + docs, after.value()->GetIds()));
}

TEST_CASE("Test SCANN with data view refiner", "[float metrics]") {
    using Catch::Approx;
    auto version = GenTestVersionList();
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }

    const int64_t nb = 1000, nq = 10;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto topk = GENERATE(as<int64_t>{}, 5, 120);
    auto dim = GENERATE(as<int64_t>{}, 120);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 10.0 : 0.99;
        json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
        return json;
    };

    auto scann_gen = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        return json;
    };

    auto scann_gen1 = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::BFLOAT16_QUANT;
        json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        return json;
    };

    auto scann_gen2 = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::FLOAT16_QUANT;
        json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        return json;
    };

    auto scann_gen3 = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        return json;
    };

    auto scann_gen4 = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        return json;
    };

    auto rand = GENERATE(1);
    const auto train_ds = GenDataSet(nb, dim, rand);
    const auto query_ds = GenDataSet(nq, dim, rand + 777);

    auto gen = GENERATE_REF(as<std::function<knowhere::Json()>>{}, scann_gen1, scann_gen2, scann_gen3, scann_gen4);

    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, metric},
        {knowhere::meta::TOPK, topk},
    };
    auto gt = knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, conf, nullptr);
    knowhere::ViewDataOp data_view = [&train_ds, data_size = dim](size_t id) {
        auto data = (const float*)train_ds->GetTensor();
        return data + data_size * id;
    };
    auto data_view_pack = knowhere::Pack(data_view);
    SECTION("Accuraccy with refine") {
        auto cfg_json = gen().dump();
        knowhere::Json json = knowhere::Json::parse(cfg_json);

        auto scann_with_dv_refiner =
            knowhere::IndexFactory::Instance()
                .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, data_view_pack)
                .value();

        REQUIRE(scann_with_dv_refiner.Type() == knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR);
        REQUIRE(scann_with_dv_refiner.Build(train_ds, json, false) == knowhere::Status::success);
        REQUIRE(scann_with_dv_refiner.Count() == nb);
        REQUIRE(scann_with_dv_refiner.Size() > 0);
        REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
        REQUIRE(scann_with_dv_refiner.HasRawData(metric) ==
                knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR,
                                                                       version, cfg_json));

        SECTION("knn search") {
            auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query_ds, json, nullptr);
            REQUIRE(scann_with_dv_refiner_results.has_value());
            float recall = GetKNNRecall(*gt.value(), *scann_with_dv_refiner_results.value());
            REQUIRE(recall > kKnnRecallThreshold);

            if (metric == knowhere::metric::COSINE) {
                REQUIRE(CheckDistanceInScope(*scann_with_dv_refiner_results.value(), topk, -1.00001, 1.00001));
            }
        }

        SECTION("knn search with bitset") {
            std::vector<std::function<std::vector<uint8_t>(size_t, size_t)>> gen_bitset_funcs = {
                GenerateBitsetWithFirstTbitsSet, GenerateBitsetWithRandomTbitsSet};
            const auto bitset_percentages = {0.22f, 0.98f};
            for (const float percentage : bitset_percentages) {
                for (const auto& gen_func : gen_bitset_funcs) {
                    auto bitset_data = gen_func(nb, percentage * nb);
                    knowhere::BitsetView bitset(bitset_data.data(), nb);
                    auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query_ds, json, bitset);
                    auto gt_with_filter =
                        knowhere::BruteForce::Search<knowhere::fp32>(train_ds, query_ds, json, bitset);
                    REQUIRE(scann_with_dv_refiner_results.has_value());
                    float recall = GetKNNRecall(*gt_with_filter.value(), *scann_with_dv_refiner_results.value());
                    REQUIRE(recall > kKnnRecallThreshold);
                    if (metric == knowhere::metric::COSINE) {
                        REQUIRE(CheckDistanceInScope(*scann_with_dv_refiner_results.value(), topk, -1.00001, 1.00001));
                    }
                }
            }
        }
    }
}

TEST_CASE("Ensure topk test", "[float metrics]") {
    using Catch::Approx;
    auto version = GenTestVersionList();
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }

    const int64_t nb = 10000, nq = 10;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto topk = nb;
    auto dim = GENERATE(as<int64_t>{}, 120);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 10.0 : 0.99;
        json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
        return json;
    };

    auto scann_gen = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 512;
        json[knowhere::indexparam::NPROBE] = 1;
        json[knowhere::indexparam::REFINE_RATIO] = 1.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        return json;
    };

    auto rand = GENERATE(1);
    const auto train_ds = GenDataSet(nb, dim, rand);
    const auto query_ds = GenDataSet(nq, dim, rand + 777);

    const knowhere::Json conf = {
        {knowhere::meta::METRIC_TYPE, metric},
        {knowhere::meta::TOPK, topk},
    };
    knowhere::ViewDataOp data_view = [&train_ds, data_size = sizeof(float) * dim](size_t id) {
        auto data = (const char*)train_ds->GetTensor();
        return data + data_size * id;
    };
    auto data_view_pack = knowhere::Pack(data_view);
    auto cfg_json = scann_gen().dump();
    knowhere::Json json = knowhere::Json::parse(cfg_json);

    auto scann_with_dv_refiner =
        knowhere::IndexFactory::Instance()
            .Create<knowhere::fp32>(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, data_view_pack)
            .value();

    REQUIRE(scann_with_dv_refiner.Type() == knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR);
    REQUIRE(scann_with_dv_refiner.Build(train_ds, json, false) == knowhere::Status::success);
    REQUIRE(scann_with_dv_refiner.Count() == nb);
    REQUIRE(scann_with_dv_refiner.Size() > 0);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) ==
            knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version,
                                                                   cfg_json));
    auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query_ds, json, nullptr);
    auto res_ids = scann_with_dv_refiner_results.value()->GetIds();
    // check we can get all vectors in (topk = nb, nprobe = 1 )
    for (auto i = 0; i < nq * topk; i++) {
        REQUIRE(res_ids[i] != -1);
    }
}

template <typename DataType>
void
BaseTest(const knowhere::DataSetPtr train_ds, const knowhere::DataSetPtr query_ds, const int64_t k,
         const knowhere::MetricType metric, const knowhere::Json& conf, const float loss_range = 1.00001) {
    auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    auto base = knowhere::ConvertToDataTypeIfNeeded<DataType>(train_ds);
    auto query = knowhere::ConvertToDataTypeIfNeeded<DataType>(query_ds);
    auto dim = base->GetDim();
    auto nq = query->GetRows();

    auto knn_gt = knowhere::BruteForce::Search<DataType>(base, query, conf, nullptr);
    knowhere::ViewDataOp data_view = [&base, data_size = dim](size_t id) {
        auto data = (const DataType*)base->GetTensor();
        return data + data_size * id;
    };
    auto data_view_pack = knowhere::Pack(data_view);
    auto scann_with_dv_refiner =
        knowhere::IndexFactory::Instance()
            .Create<DataType>(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, data_view_pack)
            .value();

    REQUIRE(scann_with_dv_refiner.Type() == knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR);
    REQUIRE(scann_with_dv_refiner.Build(base, conf, false) == knowhere::Status::success);

    REQUIRE(scann_with_dv_refiner.Size() > 0);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(
                                                            knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, conf));

    // knn search
    auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query, conf, nullptr);
    REQUIRE(scann_with_dv_refiner_results.has_value());
    float recall = GetKNNRecall(*knn_gt.value(), *scann_with_dv_refiner_results.value());

    if (metric == knowhere::metric::COSINE) {
        REQUIRE(CheckDistanceInScope(*scann_with_dv_refiner_results.value(), k, -loss_range, loss_range));
    }
    REQUIRE(recall > kKnnRecallThreshold);
    // range search
    auto scann_with_dv_refiner_range_results = scann_with_dv_refiner.RangeSearch(query, conf, nullptr);
    REQUIRE(scann_with_dv_refiner_range_results.has_value());
    auto scann_with_dv_ids = scann_with_dv_refiner_range_results.value()->GetIds();
    auto scann_with_dv_lims = scann_with_dv_refiner_range_results.value()->GetLims();
    if (metric == knowhere::metric::L2 || metric == knowhere::metric::COSINE) {
        for (int i = 0; i < nq; ++i) {
            CHECK(scann_with_dv_ids[scann_with_dv_lims[i]] == i);
        }
    }
}

template <typename DataType>
void
EmbListTest(const knowhere::DataSetPtr train_ds, const knowhere::DataSetPtr query_ds, const int64_t k,
            const knowhere::MetricType metric, const knowhere::Json& conf, const size_t num_el) {
    auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    auto base = knowhere::ConvertToDataTypeIfNeeded<DataType>(train_ds);
    auto query = knowhere::ConvertToDataTypeIfNeeded<DataType>(query_ds);
    auto dim = base->GetDim();
    auto nq = query->GetRows();

    knowhere::ViewDataOp data_view = [&base, data_size = dim](size_t id) {
        auto data = (const DataType*)base->GetTensor();
        return data + data_size * id;
    };
    auto data_view_pack = knowhere::Pack(data_view);
    auto scann_with_dv_refiner =
        knowhere::IndexFactory::Instance()
            .Create<DataType>(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, data_view_pack)
            .value();
    REQUIRE(scann_with_dv_refiner.Type() == knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR);
    REQUIRE(scann_with_dv_refiner.Build(base, conf, false) == knowhere::Status::success);
    REQUIRE(scann_with_dv_refiner.Size() > 0);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(
                                                            knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, conf));

    // emb list search
    auto knn_gt = knowhere::BruteForce::Search<DataType>(base, query, conf, nullptr);
    auto scann_with_dv_refiner_emb_list_results = scann_with_dv_refiner.Search(query, conf, nullptr);
    REQUIRE(scann_with_dv_refiner_emb_list_results.has_value());
    float recall = GetKNNRecall(*knn_gt.value(), *scann_with_dv_refiner_emb_list_results.value());
    printf("recall: %f\n", recall);
    REQUIRE(recall > kEmbListRecallThreshold);

    // emb list search with bitset
    const auto bitset_percentages = {0.5f, 0.9f, 0.98f};
    for (const float percentage : bitset_percentages) {
        auto bitset_data = GenerateBitsetByPartition(num_el, 1 - percentage, 1);
        knowhere::BitsetView bitset(bitset_data.data(), num_el);
        auto knn_gt = knowhere::BruteForce::Search<DataType>(base, query, conf, bitset);
        auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query, conf, bitset);
        REQUIRE(scann_with_dv_refiner_results.has_value());
        float recall = GetKNNRecall(*knn_gt.value(), *scann_with_dv_refiner_results.value());
        REQUIRE(recall > kEmbListRecallThreshold);
    }
}

template <typename DataType>
void
EmbListAddTest(const knowhere::DataSetPtr train_ds_in, const knowhere::DataSetPtr query_ds, const int64_t k,
               const knowhere::MetricType metric, const knowhere::Json& conf, const size_t each_el_len) {
    auto train_ds = knowhere::ConvertToDataTypeIfNeeded<DataType>(train_ds_in);
    auto partition_num = 3;
    auto train_ds_list = SplitEmbListDataSet<DataType>(train_ds, partition_num, each_el_len);
    auto query = knowhere::ConvertToDataTypeIfNeeded<DataType>(query_ds);
    auto version = knowhere::Version::GetCurrentVersion().VersionNumber();
    auto dim = train_ds->GetDim();
    auto rows = train_ds->GetRows();
    auto num_el = (rows + each_el_len - 1) / each_el_len;

    knowhere::ViewDataOp data_view = [&train_ds, data_size = dim](size_t id) {
        auto data = (const DataType*)train_ds->GetTensor();
        return data + data_size * id;
    };
    auto data_view_pack = knowhere::Pack(data_view);

    auto scann_with_dv_refiner =
        knowhere::IndexFactory::Instance()
            .Create<DataType>(knowhere::IndexEnum::INDEX_FAISS_SCANN_DVR, version, data_view_pack)
            .value();
    for (size_t i = 0; i < train_ds_list.size(); i++) {
        auto& base = train_ds_list[i];
        auto part_num_el = static_cast<size_t>(base->template Get<int64_t>(knowhere::meta::NQ));
        std::vector<int32_t> part_ids(part_num_el);
        std::iota(part_ids.begin(), part_ids.end(), 0);
        base->SetIdMapData(knowhere::IdMapData::FromIds(part_ids.data(), part_ids.size(), part_ids.size()));
        if (i == 0) {
            knowhere::BuildOptions build_options;
            build_options.growing = true;
            REQUIRE(scann_with_dv_refiner.Build(base, conf, false, build_options) == knowhere::Status::success);
        } else {
            REQUIRE(scann_with_dv_refiner.Add(base, conf, false) == knowhere::Status::success);
        }
    }

    auto knn_gt = knowhere::BruteForce::Search<DataType>(train_ds, query, conf, nullptr);

    auto scann_with_dv_refiner_emb_list_results = scann_with_dv_refiner.Search(query, conf, nullptr);
    REQUIRE(scann_with_dv_refiner_emb_list_results.has_value());

    float recall = GetKNNRecall(*knn_gt.value(), *scann_with_dv_refiner_emb_list_results.value());
    printf("recall: %f\n", recall);
    REQUIRE(recall > kEmbListRecallThreshold);

    const auto bitset_percentages = {0.5f, 0.9f, 0.98f};
    for (const float percentage : bitset_percentages) {
        auto bitset_data = GenerateBitsetByPartition(num_el, 1 - percentage, 1);
        knowhere::BitsetView bitset(bitset_data.data(), num_el);
        auto knn_gt = knowhere::BruteForce::Search<DataType>(train_ds, query, conf, bitset);
        auto scann_with_dv_refiner_results = scann_with_dv_refiner.Search(query, conf, bitset);
        REQUIRE(scann_with_dv_refiner_results.has_value());
        float recall = GetKNNRecall(*knn_gt.value(), *scann_with_dv_refiner_results.value());
        printf("bitset_rate: %f, recall: %f\n", percentage, recall);
        REQUIRE(recall > kEmbListRecallThreshold);
    }
}

TEST_CASE("Test SCANN_DVR with emb list", "[multi metrics]") {
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }
    const int64_t nb = 1000, nq = 1;
    size_t each_el_len = 10;
    size_t num_el = (nb + each_el_len - 1) / each_el_len;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::MAX_SIM_COSINE, knowhere::metric::MAX_SIM_IP,
                           knowhere::metric::MAX_SIM_L2);
    auto topk = GENERATE(as<int64_t>{}, 10);
    auto dim = GENERATE(as<int64_t>{}, 31);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        return json;
    };

    auto scann_gen = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
        json[knowhere::indexparam::NPROBE] = 12;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        return json;
    };

    uint64_t seed = 42;
    auto train_ds = GenEmbListDataSet(nb, dim, seed, each_el_len);
    auto query_ds = GenQueryEmbListDataSet(nq, dim, seed);

    SECTION("Test with different data type") {
        auto cfg_json = scann_gen().dump();
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        EmbListTest<knowhere::fp32>(train_ds, query_ds, topk, metric, json, num_el);
        EmbListTest<knowhere::bf16>(train_ds, query_ds, topk, metric, json, num_el);
        EmbListTest<knowhere::fp16>(train_ds, query_ds, topk, metric, json, num_el);
    }

    SECTION("Test with different scann config") {
        auto scann_gen1 = [base_gen, topk]() {
            knowhere::Json json = base_gen();
            json[knowhere::indexparam::NLIST] = 16;
            json[knowhere::indexparam::NPROBE] = 12;
            json[knowhere::indexparam::REFINE_RATIO] = 4.0;
            json[knowhere::indexparam::SUB_DIM] = 2;
            json[knowhere::indexparam::WITH_RAW_DATA] = true;
            json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
            json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::BFLOAT16_QUANT;
            json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
            return json;
        };

        auto scann_gen2 = [base_gen, topk]() {
            knowhere::Json json = base_gen();
            json[knowhere::indexparam::NLIST] = 16;
            json[knowhere::indexparam::NPROBE] = 12;
            json[knowhere::indexparam::REFINE_RATIO] = 4.0;
            json[knowhere::indexparam::SUB_DIM] = 2;
            json[knowhere::indexparam::WITH_RAW_DATA] = true;
            json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
            json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::FLOAT16_QUANT;
            json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
            return json;
        };

        auto scann_gen3 = [base_gen, topk]() {
            knowhere::Json json = base_gen();
            json[knowhere::indexparam::NLIST] = 16;
            json[knowhere::indexparam::NPROBE] = 12;
            json[knowhere::indexparam::REFINE_RATIO] = 4.0;
            json[knowhere::indexparam::SUB_DIM] = 2;
            json[knowhere::indexparam::WITH_RAW_DATA] = true;
            json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
            json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
            json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
            return json;
        };

        auto scann_gen4 = [base_gen, topk]() {
            knowhere::Json json = base_gen();
            json[knowhere::indexparam::NLIST] = 16;
            json[knowhere::indexparam::NPROBE] = 12;
            json[knowhere::indexparam::REFINE_RATIO] = 4.0;
            json[knowhere::indexparam::SUB_DIM] = 2;
            json[knowhere::indexparam::WITH_RAW_DATA] = true;
            json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
            json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
            json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
            return json;
        };

        auto gen = GENERATE_REF(as<std::function<knowhere::Json()>>{}, scann_gen1, scann_gen2, scann_gen3, scann_gen4);
        auto cfg_json = gen().dump();
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        EmbListTest<knowhere::fp32>(train_ds, query_ds, topk, metric, json, num_el);
    }

    SECTION("Add Test emb list with different data type") {
        auto cfg_json = scann_gen().dump();
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        auto total_nb = nb * 2;
        auto train_ds = GenEmbListDataSet(total_nb, dim, seed, each_el_len);
        EmbListAddTest<knowhere::fp32>(train_ds, query_ds, topk, metric, json, each_el_len);
        EmbListAddTest<knowhere::bf16>(train_ds, query_ds, topk, metric, json, each_el_len);
        EmbListAddTest<knowhere::fp16>(train_ds, query_ds, topk, metric, json, each_el_len);
    }
}

TEST_CASE("Test difference dim with difference data type", "[multi metrics]") {
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }
    const int64_t nb = 1000, nq = 10;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto topk = GENERATE(as<int64_t>{}, 10);
    auto dim = GENERATE(as<int64_t>{}, 31, 511, 1024);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 10.0 : 0.9;
        json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
        return json;
    };

    auto scann_gen = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 24;
        json[knowhere::indexparam::NPROBE] = 16;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        return json;
    };

    const auto train_ds = GenDataSet(nb, dim);
    const auto query_ds = GenDataSet(nq, dim);
    auto cfg_json = scann_gen().dump();
    knowhere::Json json = knowhere::Json::parse(cfg_json);
    BaseTest<knowhere::fp32>(train_ds, query_ds, topk, metric, json);
    BaseTest<knowhere::bf16>(train_ds, query_ds, topk, metric, json);
    BaseTest<knowhere::fp16>(train_ds, query_ds, topk, metric, json);
}

TEST_CASE("Test fp16/bf16 with quant refine", "[multi metrics]") {
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("pass scann test");
    }
    const int64_t nb = 1000, nq = 1;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto topk = GENERATE(as<int64_t>{}, 10);
    auto dim = GENERATE(as<int64_t>{}, 120);

    auto base_gen = [=]() {
        knowhere::Json json;
        json[knowhere::meta::DIM] = dim;
        json[knowhere::meta::METRIC_TYPE] = metric;
        json[knowhere::meta::TOPK] = topk;
        json[knowhere::meta::RADIUS] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 10.0 : 0.9;
        json[knowhere::meta::RANGE_FILTER] = knowhere::IsMetricType(metric, knowhere::metric::L2) ? 0.0 : 1.01;
        return json;
    };

    auto scann_gen = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 24;
        json[knowhere::indexparam::NPROBE] = 16;
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        return json;
    };

    const auto train_ds = GenDataSet(nb, dim);
    const auto query_ds = GenDataSet(nq, dim);
    // data type == bfloat16
    // with refine_type = bfloat16, refine_with_quant = false
    {
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::BFLOAT16_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::bf16>(train_ds, query_ds, topk, metric, bf16_json);
    }
    // with refine_type = bfloat16, refine_with_quant = true
    {
        // some precision loss by the difference between knowhere fp32->bf16 and faiss fp32->bf16
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::BFLOAT16_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;

        BaseTest<knowhere::bf16>(train_ds, query_ds, topk, metric, bf16_json, 1.0001);
    }
    // with refine_type = uint8, refine_with_quant = false
    {
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::bf16>(train_ds, query_ds, topk, metric, bf16_json);
    }
    // with refine_type = uint8, refine_with_quant = true
    {
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        BaseTest<knowhere::bf16>(train_ds, query_ds, topk, metric, bf16_json, 1.001);
    }
    // with refine_type = float16, refine_with_quant = false
    {
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::FLOAT16_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::fp16>(train_ds, query_ds, topk, metric, fp16_json);
    }
    // with refine_type = float16, refine_with_quant = true
    {
        // some precision loss by the difference between knowhere fp32->bf16 and faiss fp32->bf16
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::FLOAT16_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        BaseTest<knowhere::fp16>(train_ds, query_ds, topk, metric, fp16_json, 1.0001);
    }
    // with refine_type = uint8, refine_with_quant = false
    {
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::fp16>(train_ds, query_ds, topk, metric, fp16_json);
    }
    // with refine_type = uint8, refine_with_quant = true
    {
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        BaseTest<knowhere::fp16>(train_ds, query_ds, topk, metric, fp16_json, 1.001);
    }
}

TEST_CASE("DVR cancels while refining dense search candidates", "[dvr_refinement][cancel]") {
    using namespace knowhere;
    const auto type = DvrIndexType();
    constexpr int64_t dim = 16, rows = 1024;
    std::vector<float> vectors(rows * dim, 1.0f);
    for (int64_t i = 0; i < rows; ++i) {
        vectors[i * dim] = static_cast<float>(i);
    }
    const auto throw_in_view = GENERATE(false, true);
    folly::CancellationSource source;
    milvus::OpContext context(source.getToken());
    std::atomic<size_t> reads{0};
    bool searching = false;
    ViewDataOp view = [&](size_t id) {
        if (searching) {
            if (reads.fetch_add(1) == 0) {
                source.requestCancellation();
            }
            if (throw_in_view) {
                checkCancellation(&context);
            }
        }
        return vectors.data() + id * dim;
    };
    auto index =
        IndexFactory::Instance().Create<fp32>(type, Version::GetCurrentVersion().VersionNumber(), Pack(view)).value();
    Json config = {{"metric_type", metric::L2}, {"dim", dim}, {"nlist", 1}, {"nprobe", 1}, {"k", rows}};
    REQUIRE(index.Build(knowhere::GenDataSet(rows, dim, vectors.data()), config) == Status::success);
    searching = true;
    auto result = index.Search(knowhere::GenDataSet(1, dim, vectors.data()), config, nullptr, &context);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error() == Status::cancelled);
    REQUIRE(reads.load() > 0);
    REQUIRE(reads.load() < rows);
}

TEST_CASE("Public query entry points reject a missing dataset", "[dvr_queries]") {
    using namespace knowhere;
    const auto type = GENERATE(as<std::string>{}, IndexEnum::INDEX_FAISS_IDMAP, IndexEnum::INDEX_FAISS_SCANN_DVR);
    CAPTURE(type);
    ViewDataOp view = [](size_t) -> const void* { return nullptr; };
    const auto index =
        IndexFactory::Instance().Create<fp32>(type, Version::GetCurrentVersion().VersionNumber(), Pack(view)).value();
    const Json config = {{"metric_type", metric::L2}, {"k", 1}, {"radius", 1.0}};

    REQUIRE(index.Search(nullptr, config, nullptr).error() == Status::invalid_args);
    REQUIRE(index.RangeSearch(nullptr, config, nullptr).error() == Status::invalid_args);
    REQUIRE(index.AnnIterator(nullptr, config, nullptr).error() == Status::invalid_args);
}

TEST_CASE("DVR checks exact distance inputs before reading the data view", "[dvr_queries]") {
    using namespace knowhere;
    const auto type = DvrIndexType();
    constexpr int64_t count = 64, dim = 16;
    const auto data = GenDataSet(count, dim);
    const auto* rows = static_cast<const float*>(data->GetTensor());
    const int64_t id = 0;
    std::atomic<size_t> reads{0};
    ViewDataOp view = [&](size_t i) {
        ++reads;
        return rows + (i < count ? i : 0) * dim;
    };
    auto index =
        IndexFactory::Instance().Create<fp32>(type, Version::GetCurrentVersion().VersionNumber(), Pack(view)).value();
    const Json config = {{"dim", dim}, {"metric_type", metric::L2}, {"nlist", 1}};
    const auto query = knowhere::GenDataSet(1, dim, rows);
    REQUIRE(index.CalcDistByIDs(query, nullptr, &id, 1, false).error() == Status::index_not_trained);
    REQUIRE(index.Build(data, config) == Status::success);
    const auto reads_after_build = reads.load();
    REQUIRE(index.CalcDistByIDs(query, nullptr, &count, 1, false).error() == Status::invalid_args);
    REQUIRE(index.CalcDistByIDs(knowhere::GenDataSet(1, dim - 1, rows), nullptr, &id, 1, false).error() ==
            Status::invalid_args);
    REQUIRE(reads.load() == reads_after_build);
    const auto dists = index.CalcDistByIDs(query, nullptr, &id, 1, false);
    REQUIRE(dists.has_value());
    REQUIRE(dists.value()->GetDistance()[0] == 0.0f);
}
