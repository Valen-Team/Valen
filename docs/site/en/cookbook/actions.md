---
title: "Choose a function or a date"
description: "Constrain the possible actions and check when to ask for clarification."
image: /img/cookbook/function-calling.webp
mdx:
  format: mdx
---

# Choose a function or a date

## Select a function

Run the [function example](pathname:///cookbook/code/function_calling.py) from the [example bundle](pathname:///cookbook/valen-cookbook.zip). It returns a proposed call. Your application decides whether to execute it.

```bash
python function_calling.py --replay only
```

A request to share a note without edits produces a read-only `share_note` call.

```json
{"function":"share_note","kwargs":{"permission":"view"}}
```

The request that starts with a reminder and switches to a PDF returns `clarify`. Present the two candidates in `options`. If only an argument is uncertain, `clarify_arguments` identifies the fields in `unsure`.

## Extract a date {#dates}

The [date example](pathname:///cookbook/code/value_extraction.py) first identifies candidate spans in each [message](pathname:///cookbook/code/value_extraction_data.json). It checks whether the customer supplied a new delivery date before selecting a span.

```bash
python value_extraction.py --replay only
```

Order `po-1182` has four candidates. The chosen `span` is `16 March` and `delivery_date` is `2026-03-16`. For `po-1190` the status is `no_new_date`. Keep the existing date in that case.
