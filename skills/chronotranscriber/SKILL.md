---
name: chronotranscriber
description: >-
  Transcribe PDFs, scans, ebooks or recordings with ChronoTranscriber. Classify
  pages or documents, resume or repair a transcription, check batches, render or
  drop documents, or inspect chronotranscriber.sqlite and its .txt or .md outputs.
---

# ChronoTranscriber

Use the repository set up under "Installation" in `<clone>/README.md`. All
section names below refer to that file, even when this skill is installed
elsewhere. Use absolute paths because uv runs the command from the clone.
Check `<command> --help` for flags.

```bash
uv --directory <clone> run chronotranscriber <command> [options] --json
```

For inspection alone, read "Store" and "Output Contract". Query the views of
`chronotranscriber.sqlite` read-only, close the connection and report the
requested evidence. For an existing run, start with the relevant operation below.

## Transcribe

1. Choose the method under "Sources and Methods". For recordings read "Audio"
   and use `--type audio`. Local methods need no provider key. For a model call
   check the provider's key variable under "Installation". Get consent for
   billed audio before sending a recording. Use the configured model,
   effort, service tier and concurrency unless the user specifies a change.
2. Plan `transcribe --input <path> --dry-run --json` with the intended options.
   For a folder with several items use `--all`, `--select` or `--files`. Check
   subfolders with `--recursive`. Require exit 0, the intended methods and
   states in `to_process` and the expected values and sources in `spec`.
   Account for every skipped, blocked, refused or unstored item.
3. For a larger job, sample one short item or the first five pages
   (`--pages first:5`). For audio use a representative recording or chunk.
   Check quality and estimate the full job from the sample's duration and
   reported usage. Share the estimate before scaling up.
4. Run the full selection in the same output location to resume the sample.
   Run long jobs in the background and collect the final JSON. For a clean
   result require exit 0, no failed or blocked items, and an existing file
   for each path in `outputs`. Check `page_text` for the requested units,
   including failures, placeholders and omissions. Report any gaps.

## Other operations

- For page types before transcription, read "Decision pre-pass". Use it on
  request and report missing `page_type` values among the selected pages.
- For classification alone, read "Classifiers". Run `classify pages` or
  `classify documents` with `--classifier` and the transcription's output
  location and layout. Check `to_classify` in a dry run. For a large job
  sample pages or whole documents as appropriate. Require exit 0 and zero
  `items_refused`, `items_failed` and `units_failed`. Match the requested
  units to new or reused answers in `classifications`.
- For retries and schema or image mismatches, read "Resume". To replace
  selected pages read "Repairing pages" and dry-run `repair` first. Verify `repaired`
  against the selection, check `failed` and inspect the stored text and files.
- Before submitting or collecting batches, read "Batch Processing". Run
  `batch check --input <output folder> --wait`. A submission can exit 0
  while pages still await results. Check `pending`, `unresolved`, `failed`
  and `failed_pages` and verify the collected pages.
- Before `render` or `drop`, read the command in "Command Reference" and
  preview the selection with `--dry-run`. Check which files changed or
  stayed in place and report every refusal.

Get approval before deleting data, resetting documents or overwriting
edits. `transcribe --force` resets the entire document, even with `--pages`.
On a nonzero exit read "Exit Codes and JSON Summary". Exit 3 signals a
provider stop. Report `stopped` and any earlier failures. Resume pending
work once the provider is available.
