// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#pragma once

#include "knowhere/index/index_node.h"

namespace knowhere {

// These nodes are rebuilt from their source data. Reject persistence before
// common embedding-list code reads or writes any part of an artifact.
class NonPersistentIndexNode : public IndexNode {
 public:
    using IndexNode::IndexNode;

    Status
    Serialize(BinarySet&) const final {
        return Status::not_implemented;
    }
    Status
    SerializeEmbListIfNeed(BinarySet&) const final {
        return Status::not_implemented;
    }
    expected<LoadRequirements>
    InspectLoadRequirements(const BinarySet&, std::shared_ptr<Config>) final {
        return expected<LoadRequirements>::Err(Status::not_implemented, "index has no persisted artifact");
    }
    Status
    Deserialize(const BinarySet&, std::shared_ptr<Config>) final {
        return Status::not_implemented;
    }
    Status
    DeserializeEmbListIfNeed(const BinarySet&, std::shared_ptr<Config>) final {
        return Status::not_implemented;
    }
    Status
    DeserializeFromFile(const std::string&, std::shared_ptr<Config>) final {
        return Status::not_implemented;
    }
    Status
    DeserializeFromFileIfNeed(const std::string&, std::shared_ptr<Config>) final {
        return Status::not_implemented;
    }
};

}  // namespace knowhere
