from __future__ import annotations

__copyright__ = """
Copyright (C) 2026 Kaushik Kulkarni
"""

__license__ = """
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import dataclasses as dc
from functools import cached_property
from typing import TYPE_CHECKING, cast

import pytato as pt
from bidict import frozenbidict
from constantdict import constantdict
from pytools import UniqueNameGenerator
from typing_extensions import override

if TYPE_CHECKING:
    from collections.abc import Iterable


def _fset_union(s: Iterable[frozenset[pt.Array]]) -> frozenset[pt.Array]:
    from functools import reduce

    return reduce(lambda x, y: x | y, s, frozenset[pt.Array]())


@dc.dataclass(frozen=True)
class DataFlowGraph:
    succs: constantdict[pt.Array, frozenset[pt.Array]]
    preds: constantdict[pt.Array, frozenset[pt.Array]]
    node_to_id: frozenbidict[pt.Array, str]
    output_nodes: frozenset[pt.Array]

    def __post_init__(self) -> None:
        all_nodes = frozenset(self.node_to_id)
        assert all_nodes == frozenset(self.succs)
        assert all_nodes == frozenset(self.preds)
        assert _fset_union(self.succs.values()) <= all_nodes
        assert _fset_union(self.preds.values()) <= all_nodes

    @cached_property
    def id_preds(self) -> constantdict[str, frozenset[str]]:
        return constantdict({
            self.node_to_id[k]: frozenset(self.node_to_id[v] for v in vs)
            for k, vs in self.preds.items()
        })

    @cached_property
    def id_succs(self) -> constantdict[str, frozenset[str]]:
        return constantdict({
            self.node_to_id[k]: frozenset(self.node_to_id[v] for v in vs)
            for k, vs in self.succs.items()
        })


class DataflowBuilder(pt.transform.CachedWalkMapper[[]]):
    def __init__(self) -> None:
        super().__init__()
        self.succs: dict[pt.Array, set[pt.Array]] = {}
        self.preds: dict[pt.Array, set[pt.Array]] = {}
        self.node_to_id: dict[pt.Array, str] = {}
        self.direct_pred_getter: pt.analysis.DirectPredecessorsGetter = (
            pt.analysis.DirectPredecessorsGetter()
        )
        self.vng: UniqueNameGenerator = UniqueNameGenerator([""])

    @override
    def get_cache_key(
        self, expr: pt.transform.ArrayOrNames
    ) -> pt.transform.ArrayOrNames:
        return expr

    def add_edge(self, from_: pt.Array, to: pt.Array) -> None:
        self.succs.setdefault(from_, set()).add(to)
        self.preds.setdefault(to, set()).add(from_)

    @override
    def post_visit(
        self, expr: pt.transform.ArrayOrNames | pt.function.FunctionDefinition
    ) -> None:
        if isinstance(expr, pt.Array):
            assert not isinstance(expr, pt.NamedArray)
            for pred in self.direct_pred_getter(expr):
                if isinstance(pred, pt.Array):
                    self.add_edge(pred, expr)

            self.preds.setdefault(expr, set())
            self.succs.setdefault(expr, set())
            self.node_to_id[expr] = self.vng("")


def get_dataflow_graph(expr: pt.transform.ArrayOrNames) -> DataFlowGraph:
    output_nodes: frozenset[pt.Array]
    if isinstance(expr, pt.Array):
        output_nodes = frozenset({expr})
    else:
        assert isinstance(expr, pt.DictOfNamedArrays)
        output_nodes = frozenset(expr._data.values())

    builder = DataflowBuilder()
    builder(expr)
    return DataFlowGraph(
        succs=constantdict({k: frozenset(v) for k, v in builder.succs.items()}),
        preds=constantdict({k: frozenset(v) for k, v in builder.preds.items()}),
        node_to_id=frozenbidict(builder.node_to_id),
        output_nodes=output_nodes,
    )


def get_einsum_tiebreak_cost(ensm: pt.Einsum) -> int:
    assert isinstance(ensm, pt.Einsum)
    if pt.analysis.is_einsum_similar_to_subscript(ensm, "ik,kfj->ifj"):
        return 0
    elif pt.analysis.is_einsum_similar_to_subscript(ensm, "ik,rkj->rij"):
        return 1
    elif pt.analysis.is_einsum_similar_to_subscript(ensm, "ifj,fe,fej->ei"):
        return 2
    elif pt.analysis.is_einsum_similar_to_subscript(ensm, "xre,rij,xej->ei"):
        return 3
    else:
        assert pt.analysis.is_einsum_similar_to_subscript(ensm, "re,rij,ej->ei")
        return 4


def _is_fusible_edge(p: pt.Array, v: pt.Array) -> bool:
    if isinstance(v, pt.IndexLambda):
        from pytato.raising import (
            BinaryOp,
            C99CallOp,
            LogicalNotOp,
            TypeCastOp,
            WhereOp,
            index_lambda_to_high_level_op,
        )
        from pytato.utils import are_shapes_equal

        hlo = index_lambda_to_high_level_op(v)
        if isinstance(
            hlo, (BinaryOp, C99CallOp, WhereOp, LogicalNotOp, TypeCastOp)
        ) and are_shapes_equal(p.shape, v.shape):
            return True

    return False


def solve_dgfem_materialization_eq_using_z3(
    dfg: DataFlowGraph, *, use_tiebreaks: bool = True
) -> frozenset[pt.Array]:
    """
    :param use_tiebreaks: If *True*, ensures that a deterministic ordering is
        returned each time at the cost of additional computations.
    """
    import z3  # pyright: ignore[reportMissingTypeStubs]

    V = frozenset(dfg.node_to_id.values())
    V_ein = frozenset({
        id_ for node, id_ in dfg.node_to_id.items() if isinstance(node, pt.Einsum)
    })
    V_out = frozenset({dfg.node_to_id[node] for node in dfg.output_nodes})
    assert V_ein <= V and V_out <= V
    preds = dfg.id_preds

    # {{{ Compute E_fusible

    E_infusible: set[tuple[str, str]] = set()
    for v in V:
        for p in preds[v]:
            if not _is_fusible_edge(dfg.node_to_id.inv[p], dfg.node_to_id.inv[v]):
                E_infusible.add((p, v))

    # }}}

    opt = z3.Optimize()

    # f[v]: Materialization decision variables
    f = constantdict(
        {v: z3.Bool(f"f_{v}") for v in V}  # pyright: ignore[reportUnknownMemberType]
    )
    # U_M[v][u]: True iff node u is in U_M(v) (See Defn. 5.2 in paper)
    # TODO: optimize this by considering only recursive preds of v.
    U_M = constantdict({
        v: constantdict({
            u: z3.Bool(  # pyright: ignore[reportUnknownMemberType]
                f"U_{v}_{u}"
            )
            for u in V_ein
        })
        for v in V
    })

    # Construct U_M(v) (See Eqn. (5.5) in the paper)
    for v in V:
        for u in V_ein:
            opt.add(  # pyright: ignore[reportUnknownMemberType]
                U_M[v][u]
                == z3.And(  # pyright: ignore[reportUnknownMemberType]
                    z3.Not(f[v]),  # pyright: ignore[reportUnknownMemberType]
                    z3.Or(  # pyright: ignore[reportUnknownMemberType]
                        z3.BoolVal(u == v),  # pyright: ignore[reportUnknownMemberType]
                        *[U_M[p][u] for p in preds[v]],
                    ),
                )
            )

    # Eq. (5.7):
    if len(V_ein) > 1:
        for v in V:
            if preds[v]:
                opt.add(  # pyright: ignore[reportUnknownMemberType]
                    z3.AtMost(  # pyright: ignore[reportUnknownMemberType]
                        *[
                            z3.Or(  # pyright: ignore[reportUnknownMemberType]
                                *[U_M[p][u] for p in preds[v]]
                            )
                            for u in V_ein
                        ],
                        1,
                    )
                )

    # Eq. (5.8)
    for v in V:
        for p in preds[v]:
            if (p, v) in E_infusible:
                opt.add(  # pyright: ignore[reportUnknownMemberType]
                    *[z3.Not(x) for x in U_M[p].values()]  # pyright: ignore[reportUnknownMemberType]
                )
    # Eq. (5.9)
    for v in V:
        if len(preds[v]) == 0:
            opt.add(z3.Not(f[v]))  # pyright: ignore[reportUnknownMemberType]

    # Eq. (5.10)
    for v in V:
        if len(preds[v]) != 0 and v in V_out:
            opt.add(f[v])  # pyright: ignore[reportUnknownMemberType]

    # Minimize the sum of materialized nodes (See Defn. (TODO) of the paper.)
    obj = z3.Sum(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
        [z3.If(f[v], 1, 0) for v in V]  # pyright: ignore[reportUnknownMemberType]
    )
    opt.minimize(obj)  # pyright: ignore[reportUnknownMemberType]
    if use_tiebreaks:
        tie_break_0 = z3.Sum(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            [
                z3.If(  # pyright: ignore[reportUnknownMemberType]
                    f[v], v in V_ein, v not in V_ein
                )
                for v in V
            ]
        )
        tie_break_1 = z3.Sum(  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
            [
                z3.If(  # pyright: ignore[reportUnknownMemberType]
                    U_M[v][u],
                    get_einsum_tiebreak_cost(
                        cast("pt.Einsum", dfg.node_to_id.inv[u])
                    ),
                    0,
                )
                for u in V_ein
                for v in V
            ]
        )
        opt.minimize(tie_break_0)  # pyright: ignore[reportUnknownMemberType]
        opt.minimize(tie_break_1)  # pyright: ignore[reportUnknownMemberType]

    if opt.check() == z3.sat:  # pyright: ignore[reportUnknownMemberType]
        m = opt.model()
        if False:
            print("Optimal Materialization Strategy:")  # pyright: ignore[reportUnreachable]
            i = 0
            for v in sorted(V):
                val = 1 if z3.is_true(m[f[v]]) else 0
                if val:
                    print(f"{i}: {v}, {v in V_ein = }.")
                i += val
            print("Z3 solver stats:", opt.statistics())

        return frozenset({
            dfg.node_to_id.inv[v]
            for v in V
            if z3.is_true(m[f[v]]) and (v not in V_out)
        })
    else:
        raise RuntimeError("The materialization problem was unsatisfiable.")


def get_arrays_to_materialize(
    dfg: DataFlowGraph, *, use_tiebreaks: bool = True
) -> frozenset[pt.Array]:
    """
    :param use_tiebreaks: If *True*, ensures that a deterministic ordering is
        returned each time at the cost of additional computations.
    """
    return solve_dgfem_materialization_eq_using_z3(dfg, use_tiebreaks=use_tiebreaks)


def materialize_for_dgfem_opt(
    expr: pt.transform.ArrayOrNamesTc, *, use_tiebreaks: bool = True
) -> pt.transform.ArrayOrNamesTc:
    """
    :param use_tiebreaks: If *True*, ensures that a deterministic ordering is
        returned each time at the cost of additional computations.
    """
    materialized_arrays = get_arrays_to_materialize(
        get_dataflow_graph(expr), use_tiebreaks=use_tiebreaks
    )

    def materialize_if_needed(
        expr: pt.transform.ArrayOrNames,
    ) -> pt.transform.ArrayOrNames:
        new_expr = expr
        if expr in materialized_arrays:
            new_expr = new_expr.tagged(pt.tags.ImplStored())
        return new_expr

    return pt.transform.map_and_copy(expr, materialize_if_needed)


def make_einsum_operands_as_subst(
    expr: pt.transform.ArrayOrNamesTc,
) -> pt.transform.ArrayOrNamesTc:
    from pytato.target.loopy import ImplSubstitution

    arg_to_passthru_subst: dict[pt.Array, pt.Array] = {}

    def make_einsum_operands_as_subst(
        expr: pt.transform.ArrayOrNames,
    ) -> pt.transform.ArrayOrNames:
        if isinstance(expr, pt.Einsum):
            expr = expr.replace_if_different(
                args=tuple(
                    arg_to_passthru_subst.setdefault(
                        arg, arg[:].tagged(ImplSubstitution())
                    )
                    for arg in expr.args
                )
            )
        return expr

    return pt.transform.map_and_copy(expr, make_einsum_operands_as_subst)
