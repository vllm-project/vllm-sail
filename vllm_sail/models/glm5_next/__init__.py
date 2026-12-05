# SPDX-License-Identifier: Apache-2.0
"""SAIL's GLM-5.3 (glm5_next) model family.

The model, MLA and KDA layers, vision tower, and MTP draft are adapted from
vLLM's ``vllm/models/glm5next/common`` at
``baf1dbedbdfdd45ef1f77740c7a9752b520998c0``. The registry loads the text,
multimodal, and draft entry points lazily. Low-level kernels and shared cache
backends continue to come from vLLM and SAIL.
"""
