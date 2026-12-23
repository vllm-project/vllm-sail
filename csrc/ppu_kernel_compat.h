// SPDX-License-Identifier: Apache-2.0
#pragma once

// Use the SDK qualifier so Torch's optional CUB namespace wrapper is preserved.
#ifdef VLLM_SAIL_SDK_NAMESPACED_HEADERS
#include <sail/cub/util_namespace.cuh>
#include <sail/cooperative_groups.h>
#include <sail/thrust/complex.h>
#include <hggc_pipeline_primitives.h>

namespace cub = SAIL_CUB_NS_QUALIFIER;
namespace cooperative_groups = ::sail::cooperative_groups;
// Torch 2.14's headeronly/util/complex.h still uses thrust::complex.
namespace thrust = SAIL_THRUST_NS_QUALIFIER;

// cub_helpers.h checks the version after including cub/cub.cuh.
#define CUB_VERSION SAIL_CUB_VERSION
#define __pipeline_memcpy_async __hggc_pipeline_memcpy_async
#define __pipeline_commit __hggc_pipeline_commit
#define __pipeline_wait_prior __hggc_pipeline_wait_prior
#else
#include <cub/util_namespace.cuh>
#ifdef CUB_WRAPPED_NAMESPACE
namespace cub = CUB_NS_QUALIFIER;
#endif
#endif
