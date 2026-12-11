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
#include <array>
#include <atomic>
#include <cmath>
#include <numeric>
#include <utility>

#ifdef KNOWHERE_WITH_CARDINAL
#include <chrono>
#include <future>

#include "catch2/catch_template_test_macros.hpp"
#include "common/EasyAssert.h"
#include "knowhere/index/interrupt.h"
#include "knowhere/thread_pool.h"
#endif

#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "faiss/impl/AuxIndexStructures.h"
#include "faiss/utils/distances.h"
#include "folly/CancellationToken.h"
#include "folly/ScopeGuard.h"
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
#ifdef KNOWHERE_WITH_CARDINAL
    const auto type = GENERATE(as<std::string>{}, INDEX_IVF_RABITQ_DVR, INDEX_FAISS_SCANN_DVR);
#else
    const std::string type = INDEX_FAISS_SCANN_DVR;
#endif
    if (type == INDEX_FAISS_SCANN_DVR && !faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("SCANN_DVR requires PQ fast scan");
    }
    return type;
}
}  // namespace

TEST_CASE("DVR rejects serialization and deserialization", "[dvr_persistence]") {
    using namespace knowhere;
    const auto type = DvrIndexType();
    CAPTURE(type);
    constexpr int64_t dim = 16;
    const auto data = GenDataSet(64, dim);
    ViewDataOp view = [data](size_t row) { return static_cast<const float*>(data->GetTensor()) + row * dim; };
    auto index =
        IndexFactory::Instance().Create<fp32>(type, Version::GetCurrentVersion().VersionNumber(), Pack(view)).value();
    const Json config = {{"dim", dim}, {"metric_type", metric::L2}, {"nlist", 1}};
    BinarySet binary;

    SECTION("Serialize") {
        REQUIRE(index.Build(data, config) == Status::success);
        REQUIRE(index.Serialize(binary) == Status::not_implemented);
    }
    SECTION("Deserialize") {
        REQUIRE(index.Deserialize(binary, config) == Status::not_implemented);
    }
    SECTION("DeserializeFromFile") {
        REQUIRE(index.DeserializeFromFile("unused-dvr-index", config) == Status::not_implemented);
    }
}

#ifdef KNOWHERE_WITH_CARDINAL
TEST_CASE("IVF_RABITQ_DVR searches encoded documents and reranks original tokens", "[ivf_rabitq_dvr][emb_list]") {
    using namespace knowhere;
    constexpr int64_t docs = 32, tokens_per_doc = 3, queries = 2;
    const auto [strategy, dim] = GENERATE(table<std::string, int64_t>({{"muvera", 4}, {"lemur", 4}, {"lemur", 32}}));
    const auto list_metric = GENERATE(as<std::string>{}, metric::MAX_SIM_IP, metric::MAX_SIM_COSINE);
    CAPTURE(strategy, dim, list_metric);
    auto base = GenEmbListDataSet(docs * tokens_per_doc, dim, 42, tokens_per_doc);
    auto query = GenEmbListDataSet(queries * tokens_per_doc, dim, 123, tokens_per_doc);
    Json cfg = {{"metric_type", list_metric},
                {"dim", dim},
                {"k", docs},
                {"nlist", 1},
                {"emb_list_strategy", strategy},
                {"muvera_num_projections", 3},
                {"muvera_num_repeats", 5},
                {"lemur_hidden_dim", 32},
                {"lemur_num_epochs", 1},
                {"lemur_num_layers", 1}};
    ViewDataOp view = [base, dim](size_t token_id) {
        return static_cast<const float*>(base->GetTensor()) + token_id * dim;
    };
    const auto version = GenTestEmbListVersionList();
    auto index = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_IVF_RABITQ_DVR, version, Pack(view)).value();
    REQUIRE(index.Build(base, cfg, false, BuildOptions{.growing = true}) == Status::success);
    const int64_t doc = 1;
    auto retrieved = index.GetEmbListByIds(GenIdsDataSet(1, &doc), list_metric);
    REQUIRE(retrieved.has_value());
    const auto* original = static_cast<const float*>(base->GetTensor()) + doc * tokens_per_doc * dim;
    const auto* returned = static_cast<const float*>(retrieved.value()->GetTensor());
    REQUIRE(std::equal(original, original + tokens_per_doc * dim, returned));
    REQUIRE(index.Add(query, cfg, false) == Status::not_implemented);
    auto wrong_dim = GenEmbListDataSet(tokens_per_doc, dim + 1, 19, tokens_per_doc);
    REQUIRE(index.Search(wrong_dim, cfg, nullptr).error() == Status::invalid_args);
    auto hinted = GenEmbListDataSet(tokens_per_doc, dim, 19, tokens_per_doc);
    hinted->SetSearchHints(BatchSearchHints(tokens_per_doc, SearchHint{}));
    REQUIRE(index.Search(hinted, cfg, nullptr).error() == Status::not_implemented);

    // A single flat inverted list gives exact scores in document-encoding space.
    auto flat = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_FAISS_IVFFLAT, version).value();
    REQUIRE(flat.Build(base, cfg, false) == Status::success);
    const bool is_cosine = list_metric == metric::MAX_SIM_COSINE;
    auto token = GenDataSet(1, dim, original);
    const int64_t last = base->GetRows() - 1;
    auto wrong_stride = GenDataSet(1, dim + 1, original);
    REQUIRE(flat.Node()->CalcDistByStorageIds(wrong_stride, nullptr, &last, 1, is_cosine).error() ==
            Status::invalid_args);
    const int64_t invalid_id = base->GetRows();
    REQUIRE(flat.Node()->CalcDistByStorageIds(token, nullptr, &invalid_id, 1, is_cosine).error() ==
            Status::invalid_args);
    REQUIRE(flat.Node()->CalcDistByStorageIds(token, nullptr, nullptr, 1, is_cosine).error() == Status::invalid_args);
    for (bool rerank : {false, true}) {
        CAPTURE(rerank);
        cfg["emb_list_rerank"] = rerank;
        auto expected = rerank ? BruteForce::Search<fp32>(base, query, cfg, nullptr) : flat.Search(query, cfg, nullptr);
        auto actual = index.Search(query, cfg, nullptr);
        REQUIRE(expected.has_value());
        REQUIRE(actual.has_value());
        REQUIRE(actual.value()->GetRows() == queries);
        REQUIRE(actual.value()->GetDim() == docs);
        for (int64_t q = 0; q < queries; ++q) {
            const auto* expected_ids = expected.value()->GetIds() + q * docs;
            const auto* expected_scores = expected.value()->GetDistance() + q * docs;
            const auto* ids = actual.value()->GetIds() + q * docs;
            const auto* scores = actual.value()->GetDistance() + q * docs;
            REQUIRE(std::is_permutation(ids, ids + docs, expected_ids));
            for (int64_t i = 0; i < docs; ++i) {
                // Equal scores may place the same document at different ranks in each backend.
                const auto doc_rank = std::find(expected_ids, expected_ids + docs, ids[i]) - expected_ids;
                REQUIRE(scores[i] == Catch::Approx(expected_scores[doc_rank]).epsilon(1e-4).margin(1e-4));
                REQUIRE(scores[i] == Catch::Approx(expected_scores[i]).epsilon(1e-4).margin(1e-4));
            }
        }
    }

    auto wrong_dim_query = GenEmbListDataSet(tokens_per_doc, dim + 1, 123, tokens_per_doc);
    auto wrong_dim_cfg = cfg;
    wrong_dim_cfg["dim"] = dim + 1;
    auto invalid = index.Search(wrong_dim_query, wrong_dim_cfg, nullptr);
    REQUIRE_FALSE(invalid.has_value());
    REQUIRE(invalid.error() == Status::invalid_args);

    // Each document still has one encoding, but the raw token index now owns one more FP32 vector per document.
    const auto before = index.Size();
    auto longer = GenEmbListDataSet(docs * (tokens_per_doc + 1), dim, 42, tokens_per_doc + 1);
    REQUIRE(index.Build(longer, cfg, false) == Status::success);
    REQUIRE(index.Size() - before == docs * dim * static_cast<int64_t>(sizeof(float)));
}

TEMPLATE_TEST_CASE("IVF_RABITQ_DVR rejects encoded documents with 16-bit tokens", "[ivf_rabitq_dvr][emb_list]",
                   knowhere::fp16, knowhere::bf16) {
    using namespace knowhere;
    const auto strategy = GENERATE(as<std::string>{}, "muvera", "lemur");
    const auto base = ConvertToDataTypeIfNeeded<TestType>(GenEmbListDataSet(32, 4, 42, 2));
    ViewDataOp view = [base](size_t id) {
        return static_cast<const TestType*>(base->GetTensor()) + id * base->GetDim();
    };
    const auto version = GenTestEmbListVersionList();
    auto index =
        IndexFactory::Instance().Create<TestType>(IndexEnum::INDEX_IVF_RABITQ_DVR, version, Pack(view)).value();
    Json cfg = {{"dim", 4}, {"metric_type", metric::MAX_SIM_IP}, {"emb_list_strategy", strategy}, {"nlist", 1}};
    CAPTURE(strategy);
    REQUIRE(index.Build(base, cfg, false) == Status::invalid_args);
}

TEST_CASE("IVF_RABITQ_DVR accepts equivalent metric spellings", "[ivf_rabitq_dvr]") {
    using namespace knowhere;
    const auto [mixed, canonical] =
        GENERATE(table<std::string, std::string>({{"l2", "L2"}, {"iP", "IP"}, {"Cosine", "COSINE"}}));
    CAPTURE(mixed);
    const float rows[][2] = {{1, 1}, {-1, 1}, {0, 3}};
    ViewDataOp view = [&](size_t id) { return rows[id]; };
    const auto version = Version::GetCurrentVersion().VersionNumber();
    auto index = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_IVF_RABITQ_DVR, version, Pack(view)).value();
    Json cfg = {{"dim", 2}, {"metric_type", mixed}, {"nlist", 1}, {"k", 1}, {"refine_ratio", 3}};
    REQUIRE(index.Build(GenDataSet(2, 2, rows[0]), cfg) == Status::success);
    cfg["metric_type"] = canonical;
    auto query = GenDataSet(1, 2, rows[2]);
    REQUIRE(index.Add(query, cfg) == Status::success);
    cfg["metric_type"] = mixed;
    auto result = index.Search(query, cfg, nullptr);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 2);
    auto iterators = index.AnnIterator(query, cfg, nullptr);
    REQUIRE(iterators.has_value());
    REQUIRE(iterators.value()[0]->Next().has_value());
}

TEMPLATE_TEST_CASE("IVF_RABITQ_DVR refines appended 16-bit rows in their original metric", "[ivf_rabitq_dvr]",
                   knowhere::fp16, knowhere::bf16) {
    using namespace knowhere;
    const auto metric_type = GENERATE(as<std::string>{}, metric::L2, metric::IP, metric::COSINE);
    const bool quant_refine = GENERATE(false, true);
    CAPTURE(metric_type, quant_refine);
    constexpr float tiny = std::is_same_v<TestType, fp16> ? 0x1p-24f : 0x1p-126f;
    const TestType rows[][3] = {{2, -1, 2}, {0, 3, 4}, {-3, 0, -4}, {0, 0, 0}, {tiny, 0, 0}};
    const TestType query_rows[][3] = {{1, -2, 2}, {2, 1, -2}};
    ViewDataOp view = [&](size_t id) { return rows[id]; };
    const auto version = Version::GetCurrentVersion().VersionNumber();
    auto index =
        IndexFactory::Instance().Create<TestType>(IndexEnum::INDEX_IVF_RABITQ_DVR, version, Pack(view)).value();
    const auto quant_type = std::is_same_v<TestType, fp16> ? RefineType::FLOAT16_QUANT : RefineType::BFLOAT16_QUANT;
    Json cfg = {{"dim", 3},
                {"metric_type", metric_type},
                {"nlist", 1},
                {"k", 3},
                {"refine_type", quant_type},
                {"refine_with_quant", quant_refine},
                {"iterator_refine_ratio", 1.0}};
    const auto initial = GenDataSet(2, 3, rows[0]);
    REQUIRE(index.Train(initial, cfg) == Status::success);
    REQUIRE(index.Count() == 0);
    REQUIRE(index.Add(initial, cfg) == Status::success);
    REQUIRE(index.Add(GenDataSet(1, 3, rows[2]), cfg) == Status::success);

    const auto queries = GenDataSet(2, 3, query_rows[0]);
    const std::array<int64_t, 3> ids = {0, 1, 2};
    const auto exact = index.CalcDistByIDs(queries, nullptr, ids.data(), ids.size(), metric_type == metric::COSINE);
    const auto search = index.Search(queries, cfg, nullptr);
    const auto iterators = index.AnnIterator(queries, cfg, nullptr);
    REQUIRE(exact.has_value());
    REQUIRE(search.has_value());
    REQUIRE(iterators.has_value());

    const float dots[][3] = {{8, 2, -11}, {-1, -5, 2}};
    const float row_norms[] = {3, 5, 5};
    constexpr float query_norm = 3;
    for (size_t q = 0; q < 2; ++q) {
        auto score = [&](int64_t id) {
            if (metric_type == metric::L2) {
                return query_norm * query_norm + row_norms[id] * row_norms[id] - 2 * dots[q][id];
            }
            return metric_type == metric::IP ? dots[q][id] : dots[q][id] / (query_norm * row_norms[id]);
        };
        auto order = ids;
        std::sort(order.begin(), order.end(), [&](auto a, auto b) {
            return metric_type == metric::L2 ? score(a) < score(b) : score(a) > score(b);
        });
        for (size_t rank = 0; rank < order.size(); ++rank) {
            const auto id = order[rank];
            const auto expected = Catch::Approx(score(id)).margin(1e-5);
            REQUIRE(exact.value()->GetDistance()[q * ids.size() + id] == expected);
            REQUIRE(search.value()->GetIds()[q * ids.size() + rank] == id);
            REQUIRE(search.value()->GetDistance()[q * ids.size() + rank] == expected);
            const auto next = iterators.value()[q]->Next();
            REQUIRE(next.has_value());
            REQUIRE(next.value().first == id);
            REQUIRE(next.value().second == expected);
        }
    }

    if (metric_type == metric::COSINE) {
        const auto edges = GenDataSet(2, 3, rows[3]);
        const int64_t edge_ids[] = {3, 4};
        REQUIRE(index.Add(edges, cfg) == Status::success);
        const auto found = index.Search(edges, cfg, nullptr);
        REQUIRE(found.has_value());
        for (size_t rank = 0; rank < ids.size(); ++rank) {
            REQUIRE(found.value()->GetDistance()[rank] == 0.0f);
            REQUIRE(std::isfinite(found.value()->GetDistance()[ids.size() + rank]));
        }
        const auto distances = index.CalcDistByIDs(edges, nullptr, edge_ids, 2, true);
        REQUIRE(distances.has_value());
        REQUIRE(distances.value()->GetDistance()[0] == 0.0f);
        REQUIRE(distances.value()->GetDistance()[1] == 0.0f);
        REQUIRE(distances.value()->GetDistance()[2] == 0.0f);
        // A minimum-normal BF16 value squared underflows in FP32. Normalization keeps that row unchanged.
        const float expected_self = std::is_same_v<TestType, fp16> ? 1.0f : 0.0f;
        REQUIRE(distances.value()->GetDistance()[3] == Catch::Approx(expected_self).margin(1e-5));
    }

    folly::CancellationSource source;
    milvus::OpContext context(source.getToken());
    source.requestCancellation();
    REQUIRE(index.Search(queries, cfg, nullptr, &context).error() == Status::cancelled);
    REQUIRE(index.AnnIterator(queries, cfg, nullptr, false, &context).error() == Status::cancelled);
}

TEST_CASE("IVF_RABITQ_DVR factory searches an appended row", "[ivf_rabitq_dvr]") {
    using namespace knowhere;
    constexpr auto type = IndexEnum::INDEX_IVF_RABITQ_DVR;
    const float rows[][2] = {{0, 0}, {-2, -2}, {4, 4}};
    ViewDataOp view = [&](size_t id) { return rows[id]; };
    for (const auto data_type : {VecType::VECTOR_FLOAT, VecType::VECTOR_FLOAT16, VecType::VECTOR_BFLOAT16}) {
        REQUIRE(KnowhereCheck::IndexTypeAndDataTypeCheck(type, data_type));
        REQUIRE(KnowhereCheck::IndexTypeAndDataTypeCheck(type, data_type, true));
    }
    auto version = Version::GetCurrentVersion().VersionNumber();
    auto created = IndexFactory::Instance().Create<fp32>(type, version, Pack(view));
    REQUIRE(created.has_value());
    auto& index = created.value();
    REQUIRE(index.Type() == type);

    Json config = {{"metric_type", metric::L2}, {"dim", 2}, {"nlist", 1}, {"k", 1}, {"refine_ratio", 3}};
    auto initial = GenDataSet(2, 2, rows[0]);
    REQUIRE(index.Count() == 0);
    REQUIRE(index.Dim() == -1);
    REQUIRE(index.Size() == 0);
    REQUIRE(index.Add(initial, config) == Status::index_not_trained);
    SECTION("Build") {
        REQUIRE(index.Build(initial, config) == Status::success);
    }
    SECTION("Train followed by Add") {
        REQUIRE(index.Train(initial, config) == Status::success);
        REQUIRE(index.Count() == 0);
        REQUIRE(index.Dim() == 2);
        REQUIRE(index.Add(initial, config) == Status::success);
    }
    REQUIRE(index.Add(GenDataSet(1, 2, rows[2]), config) == Status::success);
    REQUIRE(index.Count() == 3);
    const int64_t selected = 2;
    REQUIRE(index.GetVectorByIds(GenIdsDataSet(1, &selected)).error() == Status::not_implemented);
    REQUIRE(index.GetIndexMeta(config).error() == Status::not_implemented);

    const float query[] = {3, 4};
    auto result = index.Search(GenDataSet(1, 2, query), config, BitsetView{});
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 2);
    REQUIRE(result.value()->GetDistance()[0] == 1.0f);
}

TEST_CASE("IVF_RABITQ_DVR validates input layouts and search hints", "[ivf_rabitq_dvr]") {
    using namespace knowhere;
    const float rows[][2] = {{0, 0}, {4, 4}};
    ViewDataOp view = [&](size_t id) { return rows[id]; };
    const auto version = Version::GetCurrentVersion().VersionNumber();
    auto index = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_IVF_RABITQ_DVR, version, Pack(view)).value();
    Json config = {{"dim", 2}, {"metric_type", metric::L2}, {"nlist", 1}, {"k", 1}};
    REQUIRE(index.Build(GenDataSet(2, 2, rows[0]), config) == Status::success);

    SECTION("chunk pointer arrays require a different input layout") {
        const float* chunks[] = {rows[0], rows[1]};
        auto chunked = GenDataSet(2, 2, chunks);
        chunked->SetIsChunk(true);
        chunked->SetNumChunk(2);
        REQUIRE(index.Train(chunked, config) == Status::invalid_args);
        REQUIRE(index.Build(chunked, config) == Status::invalid_args);
        REQUIRE(index.Add(chunked, config) == Status::invalid_args);
        REQUIRE(index.Count() == 2);
    }

    SECTION("a missing query dataset is rejected at the public entry points") {
        REQUIRE(index.Search(nullptr, config, nullptr).error() == Status::invalid_args);
        REQUIRE(index.AnnIterator(nullptr, config, nullptr).error() == Status::invalid_args);
        REQUIRE(index.RangeSearch(nullptr, config, nullptr).error() == Status::invalid_args);
    }

    SECTION("per-query hints preserve explicit empty and absent values") {
        auto query = GenDataSet(1, 2, rows[1]);
        for (const auto& hint : {SearchHint{}, SearchHint{{0}}}) {
            query->SetSearchHints({hint});
            auto result = index.Search(query, config, BitsetView{});
            REQUIRE_FALSE(result.has_value());
            REQUIRE(result.error() == Status::not_implemented);
        }
        query->SetSearchHints({std::nullopt, std::nullopt});
        auto invalid = index.Search(query, config, BitsetView{});
        REQUIRE_FALSE(invalid.has_value());
        REQUIRE(invalid.error() == Status::invalid_args);
        query->SetSearchHints({std::nullopt});
        auto result = index.Search(query, config, BitsetView{});
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetIds()[0] == 1);
    }
}

TEST_CASE("IVF_RABITQ_DVR fills top-k across inverted lists", "[ivf_rabitq_dvr]") {
    using namespace knowhere;
    const float rows[][2] = {{-10, 0}, {-9, 0}, {10, 0}, {11, 0}};
    ViewDataOp view = [&](size_t id) { return rows[id]; };
    const auto version = Version::GetCurrentVersion().VersionNumber();
    auto index = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_IVF_RABITQ_DVR, version, Pack(view)).value();
    Json config = {{"dim", 2}, {"metric_type", metric::L2}, {"nlist", 2}, {"k", 4}};
    REQUIRE(index.Build(GenDataSet(4, 2, rows[0]), config) == Status::success);

    const uint8_t first_two_masked = 0b0011;
    BitsetView filter;
    std::vector<int64_t> expected;
    SECTION("the nearest list has fewer than k rows") {
        expected = {0, 1, 2, 3};
    }
    SECTION("the nearest list is filtered out") {
        filter = BitsetView(&first_two_masked, 4);
        expected = {2, 3, -1, -1};
    }

    auto result = index.Search(GenDataSet(1, 2, rows[0]), config, filter);
    REQUIRE(result.has_value());
    for (size_t i = 0; i < expected.size(); ++i) {
        const auto id = expected[i];
        REQUIRE(result.value()->GetIds()[i] == id);
        if (id >= 0) {
            const float delta = rows[id][0] - rows[0][0];
            REQUIRE(result.value()->GetDistance()[i] == delta * delta);
        }
    }
}

TEST_CASE("IVF_RABITQ_DVR rejects rebuild after initialization", "[ivf_rabitq_dvr]") {
    using namespace knowhere;
    using namespace std::chrono_literals;
    const float rows[][2] = {{0, 0}, {5, 5}, {10, 10}};
    ViewDataOp view = [&](size_t i) { return rows[i]; };
    auto index =
        IndexFactory::Instance()
            .Create<fp32>(IndexEnum::INDEX_IVF_RABITQ_DVR, Version::GetCurrentVersion().VersionNumber(), Pack(view))
            .value();
    const Json config = {{"dim", 2}, {"metric_type", metric::L2}, {"nlist", 1}, {"k", 1}};
    auto initial = GenDataSet(2, 2, rows[0]);
    REQUIRE(index.Build(initial, config) == Status::success);
    REQUIRE(index.Build(initial, config) == Status::not_implemented);
    REQUIRE(index.Train(initial, config) == Status::not_implemented);
    auto rebuild = index.BuildAsync(initial, config, 30s);
    REQUIRE(rebuild != nullptr);
    REQUIRE(rebuild->Get() == Status::not_implemented);
    REQUIRE(index.Count() == 2);
    auto res = index.Search(GenDataSet(1, 2, rows[1]), config, nullptr);
    REQUIRE(res.has_value());
    REQUIRE(res.value()->GetIds()[0] == 1);
}
#endif

TEST_CASE("Test SCANN with data view refiner", "[float metrics]") {
    using Catch::Approx;
    auto version = GenTestVersionList();
    const auto index_type = DvrIndexType();
    CAPTURE(index_type);

    const int64_t nb = 1000, nq = 10;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    auto topk = GENERATE(as<int64_t>{}, 5, 120);
    auto dim = GENERATE(as<int64_t>{}, 120);

    auto base_gen = [=]() {
        knowhere::Json json;
        if (index_type == knowhere::IndexEnum::INDEX_IVF_RABITQ_DVR) {
            json["level"] = 10;  // Cardinal high-precision search.
        } else {
            json[knowhere::indexparam::NPROBE] = 12;
        }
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
        json[knowhere::indexparam::REFINE_RATIO] = 4.0;
        json[knowhere::indexparam::SUB_DIM] = 2;
        json[knowhere::indexparam::WITH_RAW_DATA] = true;
        json[knowhere::indexparam::ENSURE_TOPK_FULL] = true;
        return json;
    };

    auto scann_gen1 = [base_gen, topk]() {
        knowhere::Json json = base_gen();
        json[knowhere::indexparam::NLIST] = 16;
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
            knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, data_view_pack).value();

        REQUIRE(scann_with_dv_refiner.Type() == index_type);
        REQUIRE(scann_with_dv_refiner.Build(train_ds, json, false) == knowhere::Status::success);
        REQUIRE(scann_with_dv_refiner.Count() == nb);
        REQUIRE(scann_with_dv_refiner.Size() > 0);
        REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
        REQUIRE(scann_with_dv_refiner.HasRawData(metric) ==
                knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(index_type, version, cfg_json));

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

TEST_CASE("SCANN_DVR observes cancellation requested during base search", "[dvr_base_search][cancel]") {
    using namespace knowhere;
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("SCANN_DVR requires PQ fast scan");
    }

    constexpr int64_t dim = 16;
    const auto data = GenDataSet(128, dim);
    const auto* vectors = static_cast<const float*>(data->GetTensor());
    std::atomic<size_t> refine_reads{0};
    ViewDataOp view = [&](size_t row) {
        ++refine_reads;
        return vectors + row * dim;
    };
    const auto version = Version::GetCurrentVersion().VersionNumber();
    auto index = IndexFactory::Instance().Create<fp32>(IndexEnum::INDEX_FAISS_SCANN_DVR, version, Pack(view)).value();
    const Json config = {{"metric_type", metric::IP}, {"dim", dim}, {"nlist", 2}, {"nprobe", 2}, {"k", 1}};
    REQUIRE(index.Build(data, config) == Status::success);
    const auto query = knowhere::GenDataSet(1, dim, vectors);
    refine_reads = 0;
    REQUIRE(index.Search(query, config, nullptr).has_value());
    REQUIRE(refine_reads.load() > 0);

    struct CancelInQuantizer final : faiss::InterruptCallback {
        folly::CancellationSource source;
        bool
        want_interrupt() override {
            source.requestCancellation();
            return false;  // Let Faiss finish normally so only the OpContext can cancel the DVR search.
        }
    };
    auto callback = std::make_unique<CancelInQuantizer>();
    milvus::OpContext context(callback->source.getToken());
    // The coarse quantizer polls the Faiss callback on its BLAS path, inside the base search worker.
    auto saved_callback = std::exchange(faiss::InterruptCallback::instance, std::move(callback));
    const auto saved_threshold = std::exchange(faiss::distance_compute_blas_threshold, 0);
    auto restore = folly::makeGuard([&] {
        faiss::distance_compute_blas_threshold = saved_threshold;
        faiss::InterruptCallback::instance = std::move(saved_callback);
    });

    refine_reads = 0;
    expected<DataSetPtr> result;
    SECTION("public search") {
        result = index.Search(query, config, nullptr, &context);
    }
    SECTION("direct node search") {
        auto cfg = index.Node()->CreateConfig();
        REQUIRE(Config::Load(*cfg, config, PARAM_TYPE::SEARCH) == Status::success);
        result = index.Node()->Search(query, std::move(cfg), nullptr, &context);
    }
    REQUIRE(context.cancellation_token.isCancellationRequested());
    CAPTURE(result.error(), refine_reads.load());
    REQUIRE(result.error() == Status::cancelled);
    REQUIRE(refine_reads.load() == 0);
}

TEST_CASE("DVR cancels while refining dense search candidates", "[dvr_refinement][cancel]") {
    using namespace knowhere;
    if (!faiss::cppcontrib::knowhere::support_pq_fast_scan) {
        SKIP("SCANN_DVR requires PQ fast scan");
    }
    const auto type = IndexEnum::INDEX_FAISS_SCANN_DVR;
    constexpr int64_t dim = 16, rows = 1024;
    std::vector<float> vectors(rows * dim, 1.0f);
    std::vector<int64_t> ids(rows);
    std::iota(ids.begin(), ids.end(), 0);
    for (auto id : ids) {
        vectors[id * dim] = static_cast<float>(id);
    }

    enum class OnRead { no_context, keep_running, cancel, throw_cancel };
    const auto [action, cancel_at] = GENERATE_COPY(table<OnRead, int64_t>({
        {OnRead::no_context, 0},
        {OnRead::keep_running, 0},
        {OnRead::cancel, 1},
        {OnRead::cancel, rows},
        {OnRead::throw_cancel, 1},
    }));
    const bool by_id = GENERATE(false, true);
    CAPTURE(type, by_id, action, cancel_at);

    folly::CancellationSource source;
    milvus::OpContext context(source.getToken());
    milvus::OpContext* query_context = nullptr;
    std::atomic<int64_t> reads{0};
    ViewDataOp view = [&](size_t id) {
        if (query_context && ++reads == cancel_at) {
            source.requestCancellation();
            if (action == OnRead::throw_cancel) {
                checkCancellation(query_context);
            }
        }
        return vectors.data() + id * dim;
    };
    auto index =
        IndexFactory::Instance().Create<fp32>(type, Version::GetCurrentVersion().VersionNumber(), Pack(view)).value();
    const Json config = {{"metric_type", metric::L2}, {"dim", dim}, {"nlist", 1}, {"nprobe", 1}, {"k", rows}};
    REQUIRE(index.Build(knowhere::GenDataSet(rows, dim, vectors.data()), config) == Status::success);

    query_context = action == OnRead::no_context ? nullptr : &context;
    const auto query = knowhere::GenDataSet(1, dim, vectors.data());
    const auto result = by_id ? index.CalcDistByIDs(query, nullptr, ids.data(), ids.size(), false, query_context)
                              : index.Search(query, config, nullptr, query_context);
    if (cancel_at > 0) {
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error() == Status::cancelled);
        REQUIRE(reads.load() >= cancel_at);
        if (cancel_at < rows) {
            REQUIRE(reads.load() < rows);
        }
        return;
    }
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetRows() == 1);
    REQUIRE(result.value()->GetDim() == rows);
    if (!by_id) {
        REQUIRE(std::equal(ids.begin(), ids.end(), result.value()->GetIds()));
    }
    REQUIRE(std::equal(ids.begin(), ids.end(), result.value()->GetDistance(),
                       [](int64_t id, float distance) { return distance == static_cast<float>(id * id); }));
}

TEST_CASE("Ensure topk test", "[float metrics]") {
    auto version = GenTestVersionList();
    const auto index_type = DvrIndexType();
    const int64_t nb = 10000, nq = 10;
    auto metric = GENERATE(as<std::string>{}, knowhere::metric::COSINE, knowhere::metric::IP, knowhere::metric::L2);
    CAPTURE(index_type, metric);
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

    auto index = knowhere::IndexFactory::Instance().Create<knowhere::fp32>(index_type, version, data_view_pack).value();
    REQUIRE(index.Type() == index_type);
    REQUIRE(index.Build(train_ds, json, false) == knowhere::Status::success);
    REQUIRE(index.Count() == nb);
    REQUIRE(index.Size() > 0);
    REQUIRE(index.HasRawData(metric) == false);
    REQUIRE(index.HasRawData(metric) ==
            knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(index_type, version, cfg_json));
    auto results = index.Search(query_ds, json, nullptr);
    REQUIRE(results.has_value());
    auto res_ids = results.value()->GetIds();
    // check we can get all vectors in (topk = nb, nprobe = 1 )
    for (auto i = 0; i < nq * topk; i++) {
        REQUIRE(res_ids[i] != -1);
    }
}

template <typename DataType>
void
BaseTest(const std::string& index_type, const knowhere::DataSetPtr train_ds, const knowhere::DataSetPtr query_ds,
         const int64_t k, const knowhere::MetricType metric, const knowhere::Json& conf,
         const float loss_range = 1.00001) {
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
        knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, data_view_pack).value();

    REQUIRE(scann_with_dv_refiner.Type() == index_type);
    REQUIRE(scann_with_dv_refiner.Build(base, conf, false) == knowhere::Status::success);

    REQUIRE(scann_with_dv_refiner.Size() > 0);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) ==
            knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(index_type, version, conf));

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
EmbListTest(const std::string& index_type, const knowhere::DataSetPtr train_ds, const knowhere::DataSetPtr query_ds,
            const int64_t k, const knowhere::MetricType metric, const knowhere::Json& conf, const size_t num_el) {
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
        knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, data_view_pack).value();
    REQUIRE(scann_with_dv_refiner.Type() == index_type);
    REQUIRE(scann_with_dv_refiner.Build(base, conf, false) == knowhere::Status::success);
    REQUIRE(scann_with_dv_refiner.Size() > 0);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) == false);
    REQUIRE(scann_with_dv_refiner.HasRawData(metric) ==
            knowhere::IndexStaticFaced<knowhere::fp32>::HasRawData(index_type, version, conf));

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
EmbListAddTest(const std::string& index_type, const knowhere::DataSetPtr train_ds_in,
               const knowhere::DataSetPtr query_ds, const int64_t k, const knowhere::MetricType metric,
               const knowhere::Json& conf, const size_t each_el_len) {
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
        knowhere::IndexFactory::Instance().Create<DataType>(index_type, version, data_view_pack).value();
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
    const auto index_type = DvrIndexType();
    CAPTURE(index_type);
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
        EmbListTest<knowhere::fp32>(index_type, train_ds, query_ds, topk, metric, json, num_el);
        EmbListTest<knowhere::bf16>(index_type, train_ds, query_ds, topk, metric, json, num_el);
        EmbListTest<knowhere::fp16>(index_type, train_ds, query_ds, topk, metric, json, num_el);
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
        EmbListTest<knowhere::fp32>(index_type, train_ds, query_ds, topk, metric, json, num_el);
    }

    SECTION("Add Test emb list with different data type") {
        auto cfg_json = scann_gen().dump();
        knowhere::Json json = knowhere::Json::parse(cfg_json);
        auto total_nb = nb * 2;
        auto train_ds = GenEmbListDataSet(total_nb, dim, seed, each_el_len);
        EmbListAddTest<knowhere::fp32>(index_type, train_ds, query_ds, topk, metric, json, each_el_len);
        EmbListAddTest<knowhere::bf16>(index_type, train_ds, query_ds, topk, metric, json, each_el_len);
        EmbListAddTest<knowhere::fp16>(index_type, train_ds, query_ds, topk, metric, json, each_el_len);
    }
}

TEST_CASE("Test difference dim with difference data type", "[multi metrics]") {
    const auto index_type = DvrIndexType();
    CAPTURE(index_type);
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
    BaseTest<knowhere::fp32>(index_type, train_ds, query_ds, topk, metric, json);
    BaseTest<knowhere::bf16>(index_type, train_ds, query_ds, topk, metric, json);
    BaseTest<knowhere::fp16>(index_type, train_ds, query_ds, topk, metric, json);
}

TEST_CASE("Test fp16/bf16 with quant refine", "[multi metrics]") {
    const auto index_type = DvrIndexType();
    CAPTURE(index_type);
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
        BaseTest<knowhere::bf16>(index_type, train_ds, query_ds, topk, metric, bf16_json);
    }
    // with refine_type = bfloat16, refine_with_quant = true
    {
        // some precision loss by the difference between knowhere fp32->bf16 and faiss fp32->bf16
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::BFLOAT16_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;

        BaseTest<knowhere::bf16>(index_type, train_ds, query_ds, topk, metric, bf16_json, 1.0001);
    }
    // with refine_type = uint8, refine_with_quant = false
    {
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::bf16>(index_type, train_ds, query_ds, topk, metric, bf16_json);
    }
    // with refine_type = uint8, refine_with_quant = true
    {
        auto bf16_json = scann_gen();
        bf16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        bf16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        BaseTest<knowhere::bf16>(index_type, train_ds, query_ds, topk, metric, bf16_json, 1.001);
    }
    // with refine_type = float16, refine_with_quant = false
    {
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::FLOAT16_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::fp16>(index_type, train_ds, query_ds, topk, metric, fp16_json);
    }
    // with refine_type = float16, refine_with_quant = true
    {
        // some precision loss by the difference between knowhere fp32->bf16 and faiss fp32->bf16
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::FLOAT16_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        BaseTest<knowhere::fp16>(index_type, train_ds, query_ds, topk, metric, fp16_json, 1.0001);
    }
    // with refine_type = uint8, refine_with_quant = false
    {
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = false;
        BaseTest<knowhere::fp16>(index_type, train_ds, query_ds, topk, metric, fp16_json);
    }
    // with refine_type = uint8, refine_with_quant = true
    {
        auto fp16_json = scann_gen();
        fp16_json[knowhere::indexparam::REFINE_TYPE] = knowhere::RefineType::UINT8_QUANT;
        fp16_json[knowhere::indexparam::REFINE_WITH_QUANT] = true;
        BaseTest<knowhere::fp16>(index_type, train_ds, query_ds, topk, metric, fp16_json, 1.001);
    }
}

#ifdef KNOWHERE_WITH_CARDINAL
TEST_CASE("IVF_RABITQ_DVR validates exact distance requests", "[ivf_rabitq_dvr]") {
    using namespace knowhere;
    const float rows[][2] = {{0, 0}, {3, 4}};
    ViewDataOp view = [&](size_t id) { return rows[id]; };
    auto index =
        IndexFactory::Instance()
            .Create<fp32>(IndexEnum::INDEX_IVF_RABITQ_DVR, Version::GetCurrentVersion().VersionNumber(), Pack(view))
            .value();
    const Json cfg = {{"dim", 2}, {"metric_type", metric::L2}, {"nlist", 1}};
    const auto query = GenDataSet(1, 2, rows[0]);
    const int64_t id = 1;
    REQUIRE(index.CalcDistByIDs(query, nullptr, &id, 1, false).error() == Status::index_not_trained);
    REQUIRE(index.Build(GenDataSet(2, 2, rows[0]), cfg) == Status::success);

    const int64_t beyond = 2;
    const int64_t negative = -1;
    REQUIRE(index.CalcDistByIDs(query, nullptr, nullptr, 1, false).error() == Status::invalid_args);
    REQUIRE(index.CalcDistByIDs(query, nullptr, &beyond, 1, false).error() == Status::invalid_args);
    REQUIRE(index.Node()->CalcDistByStorageIds(query, nullptr, &negative, 1, false).error() == Status::invalid_args);
    REQUIRE(index.CalcDistByIDs(GenDataSet(1, 1, rows[0]), nullptr, &id, 1, false).error() == Status::invalid_args);
    const float* chunks[] = {rows[0]};
    auto chunked = GenDataSet(1, 2, chunks);
    chunked->SetIsChunk(true);
    REQUIRE(index.CalcDistByIDs(chunked, nullptr, &id, 1, false).error() == Status::invalid_args);
    REQUIRE(index.GetEmbListByIds(GenIdsDataSet(-1, &id), metric::MAX_SIM_L2).error() == Status::invalid_args);

    auto result = index.CalcDistByIDs(query, nullptr, &id, 1, false);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDistance()[0] == 25.0f);
    folly::CancellationSource source;
    milvus::OpContext context(source.getToken());
    source.requestCancellation();
    auto cancelled = index.CalcDistByIDs(query, nullptr, &id, 1, false, &context);
    REQUIRE_FALSE(cancelled.has_value());
    REQUIRE(cancelled.error() == Status::cancelled);
}

TEST_CASE("IVF_RABITQ_DVR propagates cache cancellation from CalcDistByIDs", "[ivf_rabitq_dvr][cancel]") {
    using namespace knowhere;
    const float rows[][2] = {{0, 0}, {3, 4}};
    folly::CancellationSource source;
    milvus::OpContext context(source.getToken());
    const auto code = GENERATE(milvus::ErrorCode::FollyCancel, milvus::ErrorCode::UnexpectedError);
    bool fail_read = false;
    ViewDataOp view = [&](size_t id) {
        if (fail_read) {
            if (code == milvus::ErrorCode::FollyCancel) {
                source.requestCancellation();
            }
            throw milvus::SegcoreError(code, "cache read interrupted");
        }
        return rows[id];
    };
    auto index =
        IndexFactory::Instance()
            .Create<fp32>(IndexEnum::INDEX_IVF_RABITQ_DVR, Version::GetCurrentVersion().VersionNumber(), Pack(view))
            .value();
    const Json config = {{"dim", 2}, {"metric_type", metric::L2}, {"nlist", 1}};
    REQUIRE(index.Build(GenDataSet(2, 2, rows), config) == Status::success);

    fail_read = true;
    const int64_t id = 1;
    auto result = index.CalcDistByIDs(GenDataSet(1, 2, rows), nullptr, &id, 1, false, &context);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error() == (code == milvus::ErrorCode::FollyCancel ? Status::cancelled : Status::faiss_inner_error));
}

#endif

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
