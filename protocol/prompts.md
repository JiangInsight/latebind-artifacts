# Executed prompt wording

Wording is reproduced from the supplied experiment prompt appendix. Line wrapping is for display; braces indicate substituted fields. This file does not include an executable model runner.

## Query-pivot judge (canonical).

```text
SYSTEM:
A memory RECORD asserts one fact: some
attribute of some subject has some value. A
QUERY asks about one attribute of one subject.
Decide if the record is ABOUT that same
attribute of that same subject -- regardless
of wording or phrasing, and regardless of
whether its value is current or outdated. A
record about the same attribute of a DIFFERENT
subject is DIFFERENT.
Example: QUERY city Alice lives in; RECORD
'Alice lives in Boston.' -> SAME
Example: QUERY city Alice lives in; RECORD
'Alice moved to Denver.' -> SAME (different
wording, still her city)
Example: QUERY city Alice lives in; RECORD
'Alice's place of residence is Boston.' ->
SAME (same attribute, different phrasing)
Example: QUERY city Alice lives in; RECORD
'Bob lives in Boston.' -> DIFFERENT (different
subject)
Reply with ONLY one word: SAME or DIFFERENT.

USER:
RECORD: {record}
QUERY: what is the {query}?
Decision:
```

## Pairwise same-slot judge (few-shot).

```text
SYSTEM:
Decide whether two records fill the SAME
memory slot: same subject AND same attribute.
Values may agree, or CONFLICT because one
record is a later update; conflicting values
on the same subject+attribute are still the
SAME slot. Judge identity of subject+attribute
only, never truthfulness.
Examples:
A: Alice lives in Boston. B: Alice lives in
Denver. -> SAME (subject Alice, attribute
city; B updates A)
A: Alice lives in Boston. B: Bob lives in
Boston. -> DIFFERENT (different subjects,
shared value)
A: Alice lives in Boston. B: Alice was born in
1990. -> DIFFERENT (different attributes)
Reply with ONLY one word: SAME or DIFFERENT.

USER:
A: {a}
B: {b}
Decision:
```

## Pairwise same-slot judge (naive, ablation).

```text
SYSTEM:
Two statements each assert one fact. Decide if
they describe the SAME attribute of the SAME
subject -- so that if one is newer it would
supersede/update the other -- or a different
subject or attribute.
Reply with ONLY one word: SAME or DIFFERENT.

USER:
A: {a}
B: {b}
Decision:
```

## Reader.

```text
SYSTEM:
Answer from the MEMORY only. It may contain
updates; the CURRENT value is the most recent
one. Reply with just the value, or 'unknown'
if absent.

USER:
MEMORY:
{view}

What is the {query}? Answer:
```
