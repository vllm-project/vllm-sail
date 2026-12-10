# SPDX-License-Identifier: Apache-2.0
"""SAIL's DeepSeek V3.2 and GLM DSA main models and shared MTP draft.

The main models and draft reuse the DeepSeek V2 decoder so MLA, routed
experts and the PPU sparse indexer follow the existing execution path.
SAIL owns the model registration and top-k buffer handling.
"""
