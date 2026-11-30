"""Path-constrained source selection using the authors' TOPIC implementation."""

import sys

import numpy as np
import pandas as pd


def estimate_topic_order(X, paths, *, root, seed):
    source = root / "src"
    if not (source / "causalchange").is_dir():
        raise FileNotFoundError(f"Expected the TOPIC checkout at {root}. Set --topic-root.")
    search_paths = [str(source), str(root / ".local")]
    sys.path[:0] = search_paths
    try:
        from causalchange import Topic
        from causalchange.engines.factory import EngineFactory
    finally:
        del sys.path[:len(search_paths)]

    topic = Topic(score_type="gam", seed=seed)
    columns = [str(node) for node in range(X.shape[1])]
    engine = EngineFactory.from_config(topic.cfg)
    engine.fit(topic.check_input(pd.DataFrame(X, columns=columns)))
    original_select = engine.search._next_node_in_topological_order
    constraints = [(columns[i], columns[j]) for i, j in paths]

    def select_source(*, candidates, graph, allowed_edge, score_fun):
        _, metadata = original_select(
            candidates=candidates, graph=graph, allowed_edge=allowed_edge, score_fun=score_fun
        )
        remaining = set(candidates)
        blocked = {target for source, target in constraints if source in remaining}
        eligible = [idx for idx, node in enumerate(candidates) if node not in blocked]
        if not eligible:
            raise ValueError("Path priors imply a cyclic partial order")
        best = min(eligible, key=metadata["incoming_pressure"].__getitem__)
        metadata["source_idx"] = best
        return candidates[best], metadata

    engine.search._next_node_in_topological_order = select_source
    result = engine.discover()
    return [int(node) for node in result.graph_search.topological_order]
