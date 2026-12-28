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

// SDK 2.3 prefixes the BF16 intrinsics used by Torch and our HG kernels.
#define __bfloat162float __hg_bfloat162float
#define __bfloat1622float2 __hg_bfloat1622float2
#define __bfloat162bfloat162 __hg_bfloat162bfloat162
#define __float2bfloat16 __hg_float2bfloat16
#define __float2bfloat16_rn __hg_float2bfloat16_rn
#define __float2bfloat162_rn __hg_float2bfloat162_rn
#define __floats2bfloat162_rn __hg_floats2bfloat162_rn
#define __float22bfloat162_rn __hg_float22bfloat162_rn
#define __ushort_as_bfloat16 __hg_ushort_as_bfloat16
#define __bfloat16_as_ushort __hg_bfloat16_as_ushort
#define __int2bfloat16_rz __hg_int2bfloat16_rz
#define make_bfloat162 __hg_make_bfloat162
#else
#include <cub/util_namespace.cuh>
#ifdef CUB_WRAPPED_NAMESPACE
namespace cub = CUB_NS_QUALIFIER;
#endif
#endif
