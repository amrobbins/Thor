#pragma once

// The execution planner: from one PhysicalOutputs it decides which nodes become stages, in what order, and under which
// value ids (ExecutionPlanner.cpp). EquationCompiler::compile compiles the planned stages.

#include <vector>

#include "Utilities/Expression/EquationCompiler.h"

namespace ThorImplementation {

struct PlannedExecution {
    std::vector<PhysicalExecutionStage> stages;
    std::vector<CompiledStageOutput> final_outputs;
    std::vector<CompiledValueAlias> value_aliases;
};

PlannedExecution planExecution(const PhysicalOutputs& outputs);

}  // namespace ThorImplementation
