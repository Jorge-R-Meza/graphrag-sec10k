# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Toggleable extraction strategies wired into the extract_graph operation.

Each module here implements one experimental strategy and names the config
knob that enables it:

- ``two_phase``          — extract_graph.two_phase (+ relationship_prompt)
- ``inline_classify``    — extract_graph.inline_endpoint_classification
- ``orphan_classify``    — extract_graph.variant (v4_middle_path / v4_clean_inferred)
- ``self_reference``     — extract_graph.filer_alias_file
- ``stateless_gleaning`` — extract_graph.stateless_gleanings
- ``name_variants``      — extract_graph.merge_name_variants
"""
