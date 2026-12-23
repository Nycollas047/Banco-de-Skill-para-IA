# Game workload example

Suppose a scene capture shows the same unchanged visibility query being rebuilt and sorted on every frame. First confirm the query result order and update conditions are part of the behavior. A candidate may reuse a capacity-managed buffer and refresh it only when scene visibility inputs change. It must still include the same visible objects in the same required order. Measure CPU time, allocations/RAM, draw submissions and frame-time distribution on the target engine; check VRAM and GPU work separately. If the scene can change between frames, stale visibility is a functional regression. No rendering setting or visual detail needs to be reduced for this hypothesis.

This is a review scenario, not a claim of measured savings or an engine-specific implementation.
