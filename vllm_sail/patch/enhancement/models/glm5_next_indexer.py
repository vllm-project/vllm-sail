# SPDX-License-Identifier: Apache-2.0
"""Route the GLM5Next cache's direct backend lookup to the PPU indexer."""

from vllm.logger import init_logger

from vllm_sail.patch.utils import patch
from vllm_sail.platform_utils import is_ppu

try:
    from vllm.models.glm5next.common import attention
except ImportError as exc:
    # Older transformers distributions do not provide this model family.
    init_logger(__name__).warning("Skipping GLM5Next indexer backend: %s", exc)
else:
    _upstream_backend = attention.Glm5NextIndexerCache.get_attn_backend

    @patch(
        "vllm.models.glm5next.common.attention",
        "Glm5NextIndexerCache.get_attn_backend",
        reason=(
            "GLM5Next returns an imported backend class directly, bypassing "
            "the registry. The PPU indexer enforces SAIL paged-MQA page sizes."
        ),
        remove_when=(
            "GLM5Next resolves the indexer via the attention backend registry "
            "or obtains its page sizes from the platform."
        ),
    )
    def get_attn_backend(self):
        if not is_ppu():
            return _upstream_backend(self)

        from vllm_sail.attention.backends.glm5_next_indexer import (
            PPUGlm5NextIndexerBackend,
        )

        return PPUGlm5NextIndexerBackend
