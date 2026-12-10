"""Formal Concept Analysis: Concept Lattice construction, order navigation, and Pareto frontier.

Represents local interval pattern structures as a partially ordered set (poset)
with covering relations (Hasse diagram), specialization/generalization traversal,
and multi-objective Pareto selection.
"""

from dataclasses import dataclass

import numpy as np

from .intervals import Box, cover_edges


@dataclass
class LatticeConcept:
    concept_id: int
    box: Box
    extent_indices: list[int]
    coverage: float
    purity: float
    support_n: int
    bounds_count: int
    features_count: int


class LocalConceptLattice:
    """Manages the local concept lattice fragment enclosing an anchor instance."""

    def __init__(
        self,
        concepts: list[LatticeConcept],
        cover_edges_up: list[tuple[int, int]],  # (specific, general)
        anchor: np.ndarray,
        target: int,
    ):
        self.concepts = {c.concept_id: c for c in concepts}
        self.edges_up = cover_edges_up  # i -> j: j is more general than i (j contains i)
        self.anchor = anchor
        self.target = target

        # Adjacency structures
        self.upper_covers: dict[int, list[int]] = {c.concept_id: [] for c in concepts}
        self.lower_covers: dict[int, list[int]] = {c.concept_id: [] for c in concepts}
        for u, v in cover_edges_up:
            self.upper_covers[u].append(v)
            self.lower_covers[v].append(u)

    @classmethod
    def from_boxes(
        cls,
        boxes: list[Box],
        context_x: np.ndarray,
        context_y: np.ndarray,
        anchor: np.ndarray,
        target: int,
    ):
        n_total = len(context_x)
        concepts = []
        for i, box in enumerate(boxes):
            in_box = box.extent(context_x)
            sup_n = int(in_box.sum())
            corr_n = int(np.sum(context_y[in_box] == target))
            purity = float(corr_n / sup_n) if sup_n > 0 else 0.0
            cov = float(sup_n / n_total) if n_total > 0 else 0.0
            concepts.append(
                LatticeConcept(
                    concept_id=i,
                    box=box,
                    extent_indices=np.flatnonzero(in_box).tolist(),
                    coverage=cov,
                    purity=purity,
                    support_n=sup_n,
                    bounds_count=box.bounds,
                    features_count=box.features,
                )
            )

        raw_edges = cover_edges(boxes)
        edges_up = [(int(u), int(v)) for u, v in raw_edges]
        return cls(concepts, edges_up, anchor, target)

    def generalize(self, concept_id: int) -> list[LatticeConcept]:
        """Returns direct upper covers (strictly more general, larger extent, fewer bounds)."""
        return [self.concepts[uid] for uid in self.upper_covers.get(concept_id, [])]

    def specialize(self, concept_id: int) -> list[LatticeConcept]:
        """Returns direct lower covers (strictly more specific, smaller extent, more bounds)."""
        return [self.concepts[lid] for lid in self.lower_covers.get(concept_id, [])]

    def pareto_frontier(self, min_support: int = 20) -> list[LatticeConcept]:
        """Finds non-dominated concepts in (purity, coverage, -bounds)."""
        eligible = [c for c in self.concepts.values() if c.support_n >= min_support]
        if not eligible:
            return []

        frontier = []
        for c1 in eligible:
            dominated = False
            for c2 in eligible:
                if c1.concept_id == c2.concept_id:
                    continue
                # c2 dominates c1 if c2 is >= in all objectives and strictly > in at least one
                better_or_equal = (
                    c2.purity >= c1.purity
                    and c2.coverage >= c1.coverage
                    and c2.bounds_count <= c1.bounds_count
                )
                strictly_better = (
                    c2.purity > c1.purity
                    or c2.coverage > c1.coverage
                    or c2.bounds_count < c1.bounds_count
                )
                if better_or_equal and strictly_better:
                    dominated = True
                    break
            if not dominated:
                frontier.append(c1)

        # Sort frontier by coverage descending
        frontier.sort(key=lambda c: (-c.coverage, -c.purity, c.bounds_count))
        return frontier

    def select_optimal_explanation(
        self, tau: float = 0.90, min_support: int = 20
    ) -> LatticeConcept | None:
        """Selects the highest-coverage concept meeting the purity threshold tau."""
        feasible = [
            c for c in self.concepts.values() if c.support_n >= min_support and c.purity >= tau
        ]
        if not feasible:
            return None
        # Maximize coverage, then minimize bounds, then minimize features
        return max(feasible, key=lambda c: (c.coverage, -c.bounds_count, -c.features_count))

    def export_mermaid_diagram(self, max_nodes: int = 25) -> str:
        """Exports a clean Mermaid diagram representing the concept lattice fragment."""
        # Select top nodes by coverage and purity
        sorted_concepts = sorted(
            self.concepts.values(), key=lambda c: (c.purity >= 0.9, c.coverage), reverse=True
        )[:max_nodes]
        node_ids = {c.concept_id for c in sorted_concepts}

        lines = ["graph BT"]  # Bottom to Top: specific at bottom, general at top
        for c in sorted_concepts:
            lbl = (
                f'"ID {c.concept_id}: Pur={c.purity:.2f}, Cov={c.coverage:.2f}, B={c.bounds_count}"'
            )
            lines.append(f"    C{c.concept_id}[{lbl}]")

        for u, v in self.edges_up:
            if u in node_ids and v in node_ids:
                lines.append(f"    C{u} --> C{v}")

        return "\n".join(lines)
