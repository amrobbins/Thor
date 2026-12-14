#include "DeepLearning/Api/Data/FileDataset.h"
#include "DeepLearning/Api/Data/NamedDataset.h"
#include "gtest/gtest.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

class DatasetLayout;

namespace {

template <typename T>
concept HasPublicDatasetLayout = requires(const T &value) { value.getLayout(); };

template <typename T>
concept HasPublicLayoutAssertion = requires(const T &value, const DatasetLayout &layout) {
    value.assertLayout(layout);
};

template <typename T>
concept HasPublicResidencyCache = requires(const T &value) {
    value.getDeviceDatasetResidencyCache();
};

static_assert(!HasPublicDatasetLayout<Thor::FileDataset>);
static_assert(!HasPublicLayoutAssertion<Thor::FileDataset>);
static_assert(!HasPublicResidencyCache<Thor::NamedDataset>);

std::vector<std::string> readNonEmptyLines(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open generated header list: " + path.string());
    }

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty()) {
            lines.push_back(std::move(line));
        }
    }
    return lines;
}

std::string readFile(const std::filesystem::path& path) {
    std::ifstream input(path);
    if (!input.is_open()) {
        throw std::runtime_error("Unable to open public header: " + path.string());
    }
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

}  // namespace

TEST(PublicHeaderSurface, GeneratedHeaderListUsesOnlyTheExplicitApiRoot) {
    const std::filesystem::path headerListPath = std::filesystem::path(THOR_BUILD_DIR) / "headerlist.txt";
    const std::vector<std::string> headers = readNonEmptyLines(headerListPath);

    ASSERT_FALSE(headers.empty());
    EXPECT_TRUE(std::is_sorted(headers.begin(), headers.end()));
    EXPECT_EQ(std::set<std::string>(headers.begin(), headers.end()).size(), headers.size());

    for (const std::string& header : headers) {
        EXPECT_TRUE(header.starts_with("./DeepLearning/Api/")) << header;
        EXPECT_FALSE(header.starts_with("./DeepLearning/Implementation/")) << header;
        EXPECT_FALSE(header.starts_with("./Utilities/")) << header;
        EXPECT_EQ(header.find("/Implementation/"), std::string::npos) << header;
        EXPECT_EQ(header.find("/Utilities/"), std::string::npos) << header;
    }
}

TEST(PublicHeaderSurface, PublicHeadersDoNotDependOnInternalDatasetStorage) {
    const std::filesystem::path sourceRoot = SOURCE_DIR;
    const std::filesystem::path headerListPath = std::filesystem::path(THOR_BUILD_DIR) / "headerlist.txt";
    const std::vector<std::string> headers = readNonEmptyLines(headerListPath);

    for (const std::string& header : headers) {
        ASSERT_TRUE(header.starts_with("./")) << header;
        const std::filesystem::path headerPath = sourceRoot / header.substr(2);
        const std::string contents = readFile(headerPath);
        EXPECT_EQ(contents.find("#include \"Utilities/Data/Storage/DatasetShard.h\""), std::string::npos) << header;
        EXPECT_EQ(contents.find("#include \"Utilities/Data/Readers/IndexedDatasetReader.h\""), std::string::npos) << header;
        EXPECT_EQ(contents.find("#include \"Utilities/Data/Assembly/IndexedBatchAssembler.h\""), std::string::npos) << header;
        EXPECT_EQ(contents.find("#include \"DeepLearning/Implementation/Data/"), std::string::npos) << header;
    }
}
