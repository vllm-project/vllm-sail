# SPDX-License-Identifier: Apache-2.0
"""CPU pointer and AST helpers for exercising Triton kernels."""

import ast

import numpy as np


class Pointer:
    def __init__(self, data, index=0):
        self.data = data.reshape(-1)
        self.index = index

    def __add__(self, delta):
        return Pointer(self.data, self.index + delta)


def read(ptr, mask, other):
    take = np.broadcast_to(mask, ptr.index.shape)
    idx = ptr.index[take]
    assert (idx >= 0).all() and (idx < len(ptr.data)).all()
    y = np.full(ptr.index.shape, other, dtype=ptr.data.dtype)
    y[take] = ptr.data[idx]
    return y


def write(ptr, v, mask):
    take = np.broadcast_to(mask, ptr.index.shape)
    idx = ptr.index[take]
    assert (idx >= 0).all() and (idx < len(ptr.data)).all()
    ptr.data[idx] = v[take]


class Strip(ast.NodeTransformer):
    def visit_FunctionDef(self, n):
        n.decorator_list = []
        for a in n.args.args:
            a.annotation = None
        return self.generic_visit(n)

    def visit_Attribute(self, n):
        if n.attr == "to":
            n.attr = "astype"
        return self.generic_visit(n)
