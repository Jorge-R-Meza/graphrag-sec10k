# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Prompt for adjudicating whether two entities are the same concept."""

ANALOG_ADJUDICATION_PROMPT = """
You decide whether two entities name the SAME underlying concept. They may come
from different frameworks (for example the annual reports of two different
companies) and use different names or be scored on different scales
for the same underlying role — that still counts as the same concept.

Entity A: {a_title}  [document: {a_docs}]
{a_description}

Entity B: {b_title}  [document: {b_docs}]
{b_description}

Answer on ONE line in the format:
VERDICT | one short reason

VERDICT is exactly one of:
- SAME — A and B are the same concept or role (even if named differently or
  scored differently in each framework).
- DIFFERENT — A and B are distinct concepts.
- UNSURE — not enough evidence to decide.

Be conservative: answer SAME only when the two clearly describe the same role.
When in doubt, answer UNSURE.
Output:
"""
