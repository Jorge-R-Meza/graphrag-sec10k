"""Query-side entry points for the single-index workspace.

- ``loaders``          — the ONE data-loading module (config, tables, graph)
- ``hop.v4`` / ``hop.v3`` — agentic graph-traversal engines (v4 = v3 + SPLITS)
- ``multiquery_local`` — decomposed local search
- ``corpus.json``      — corpus-specific data (filers, preset questions)

Everything reads the single ``my-project/output/`` index; there are no
variants and no path rewiring.
"""
