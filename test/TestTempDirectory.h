#pragma once

// The directory tests write their scratch files to, with a trailing '/': std::filesystem::temp_directory_path(), which
// is TMPDIR when it is set and /tmp otherwise. The parallel runner (check-cpp-parallel) gives every shard its own
// TMPDIR, so tests in different shards that use the same file name (testModel.thor.tar, say) never share a file.

#include <filesystem>
#include <string>

namespace ThorTest {

inline std::string tempDirectory() {
    std::string directory = std::filesystem::temp_directory_path().string();
    if (directory.empty() || directory.back() != '/') directory += '/';
    return directory;
}

}  // namespace ThorTest
