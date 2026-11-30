# The agent may send code; Operations run in worker processes, never in the viewer

`tt_viewer` forbade code through MCP (its ADR 0004): the agent could only name a quantity defined in a file. The tomoviewer reverses that. The agent sends Python functions that take Volumes or Projections and return a Volume, a number or plot data, and the viewer also ships a set of predefined Operations (difference, ratio, smoothing, …) written in the same form.

The reason it was acceptable to forbid code before is that the data was small and the operator could write a file. Here the data is large and the useful computations (differences, filters, Fourier transforms, custom metrics) are exactly the ones the agent will want to invent per task, so a closed vocabulary would be a constant bottleneck.

Operations run in separate worker processes with a time limit, memory cap and cancellation, and can be placed on a GPU node. The viewer process never imports agent code. The point is robustness, not security: the agent already has a shell on the same machine, but a hung or crashing snippet must not freeze the one rendering loop that serves every panel and the agent (tt_viewer D2). Workers write results only under the cache and operations folders; the viewer then opens them as Volumes.

Each Operation declares its locality: `pointwise`, `local(halo=r)` or `global`. Pointwise and local Operations are evaluated lazily per tile at any pyramid level; global ones are baked to a file as a job. A wrong declaration is the author's bug and appears as tile seams.

Readers are the exception: they run inside the viewer process, because chunk reads are on the pointer-rate path. They are read-only and bound by the same allowed-roots rule.

Rejected: running snippets in the viewer process (a hang blocks everything); keeping tt_viewer's "no code through MCP" rule (too restrictive for large data); inferring locality automatically (unreliable for arbitrary code).

## Status

accepted

## Consequences

- Supersedes tt_viewer's decision against code through MCP; the operator skill must say what agent-written code may and may not touch.
- A job system is needed: queue, progress, cancel, results as files. The Status reports running jobs.
- An in-process Reader that blocks or leaks can still stall the viewer; a Reader gets a loading test before first use.
