// Compile-time checks of the accelerator backend cache policy's traits: a selection recipe is a copyable value that may
// live in a process-global cache; local execution state is move-only and never a selection recipe.
#include "Utilities/Common/AcceleratorBackendCachePolicy.h"

#include <cstdint>
#include <type_traits>

using namespace ThorImplementation;
using namespace std;

namespace {

struct ExampleSelectionRecipe : AcceleratorBackendSelectionRecipeTag {
    int algorithm = 0;
    uint64_t workspace_bytes = 0;
};

struct ExampleLocalExecutionState : AcceleratorBackendLocalExecutionStateTag {
    ExampleLocalExecutionState() = default;
    ExampleLocalExecutionState(ExampleLocalExecutionState&&) noexcept = default;
    ExampleLocalExecutionState& operator=(ExampleLocalExecutionState&&) noexcept = default;
};

}  // namespace

static_assert(isAcceleratorBackendSelectionRecipeV<ExampleSelectionRecipe>);
static_assert(AcceleratorBackendSelectionRecipe<ExampleSelectionRecipe>);
static_assert(!isAcceleratorBackendLocalExecutionStateV<ExampleSelectionRecipe>);
static_assert(is_copy_constructible_v<ExampleSelectionRecipe>);
static_assert(is_move_constructible_v<ExampleSelectionRecipe>);

static_assert(isAcceleratorBackendLocalExecutionStateV<ExampleLocalExecutionState>);
static_assert(AcceleratorBackendLocalExecutionState<ExampleLocalExecutionState>);
static_assert(!isAcceleratorBackendSelectionRecipeV<ExampleLocalExecutionState>);
static_assert(!is_copy_constructible_v<ExampleLocalExecutionState>);
static_assert(!is_copy_assignable_v<ExampleLocalExecutionState>);
static_assert(is_move_constructible_v<ExampleLocalExecutionState>);
static_assert(is_move_assignable_v<ExampleLocalExecutionState>);
