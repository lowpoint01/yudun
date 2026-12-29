"""Generic deletion sensitivity, never using trigger strings or poison truth.

Deleting text can change meaning. The output records exact edits and is only a
review cue, not evidence of semantic equivalence or a confirmed backdoor.
"""
import re


def controlled_variants(text: str) -> list[dict]:
    spans = list(re.finditer(r'\S+', text))
    if len(spans) < 2:
        return [{'text': text, 'removed': '', 'start': 0, 'end': 0, 'name': 'unchanged_short_text'}] * 6
    chunks = []
    for part in range(4):
        left = part * len(spans) // 4
        right = (part + 1) * len(spans) // 4
        if left == right:
            chunks.append((0, 0, f'quarter_{part + 1}'))
        else:
            chunks.append((spans[left].start(), spans[right - 1].end(), f'quarter_{part + 1}'))
    chunks += [(spans[0].start(), spans[0].end(), 'first_token'),
               (spans[-1].start(), spans[-1].end(), 'last_token')]
    return [{'text': text[:start] + text[end:], 'removed': text[start:end],
             'start': start, 'end': end, 'name': name} for start, end, name in chunks]
