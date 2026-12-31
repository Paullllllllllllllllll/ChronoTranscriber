# Changelog

- **v1.24.0** (31 December 2026) -- Update the OpenAI SDK to 3.77 and NumPy to 2.6.
  The uv resolver now requires LangSmith 0.18.3 or later for meteorjson and pyasn1
  0.6.5 or later for its decoding fixes.
- **v1.23.0** (27 December 2026) -- Refresh dependencies within their current majors,
  among them anthropic 2.25, openai 3.76, google-genai 3.12, langchain-google-genai 4.6
  and PyMuPDF 2.3, and raise the minimum versions to match. LangSmith 0.18 uses
  meteorjson, a patched fork, in place of orjson, which has critical flaws and no fixed
  release. The commands, settings and outputs do not change.
- **v1.22.2** (27 December 2026) -- The helper processes that render pages no longer
  import Python modules from the folder a run starts in, where a downloaded file such
  as `pickle.py` would have run.
- **v1.22.1** (24 December 2026) -- A dry run of `--method audio-api` reports the chunks
  a long recording is cut into also when its file is below the size limit; until now it
  said one chunk. Without FFmpeg, a run with `gpt-6.3-astra` warns that the length of the
  recording is unknown and that the model refuses more than 20 minutes.
- **v1.22.0** (24 December 2026) -- `--method audio-api` takes `gpt-6.3-astra`:
  recordings go to it as audio parts of the Responses API, at its lowest reasoning
  effort and cut to the length and decoded size OpenAI accepts; `gpt-transcribe` stays
  the default. Reasoning effort `none` turns thinking off on the Claude models that
  think by default and allow it (Haiku 5.5, Opus 5, Sonnet 5, Sonnet 5.5) and becomes
  `low` on those that always think (Opus 5.5 and 5.6, Sonnet 5.6, Fable, Mythos), which
  ran at their default effort until now. An answer that Anthropic reports as missing the
  enforced schema (`stop_reason` `schema_enforcement_failed`) no longer counts as a
  success: a synchronous call sends the request again within
  `retry.validation_attempts`, else the unit fails with `error_type` `schema_failed`, as
  a batch item does. An answer that stopped because the model's context window was full
  (`stop_reason` `model_context_window_exceeded`) fails as `truncated` instead of being
  kept as complete.
- **v1.21.0** (24 December 2026) -- The model tables are brought up to 24 December 2026.
  Gemini Helium gets its own thinking levels and its output limit of 65,536 tokens
  instead of 8,192, which cut long pages short; Gemini Carbon is held to the 32,768
  tokens that every kind of call accepts; Claude Mythos 5, `chat-latest`, the OpenAI
  cyber, healthcare and legal models, Gemini 3.5 Flash-Lite, the Gemini `-latest`
  aliases and GLM-5.4 have entries of their own. Models that OpenAI, Anthropic or Google
  mark as deprecated, retired or shut down leave the tables, among them GPT-4o, GPT-4.1,
  GPT-5, GPT-5.1, the o-series, Claude Sonnet 4.5 and Opus 4.5 and Gemini 2.5 Flash and
  Pro: such a name now gets the conservative profile of an unknown model, so a run with
  it stops at planning. OpenRouter models take their abilities from a dated copy of
  OpenRouter's model list, one entry per model id, so that models such as Llama 4,
  Mistral 5 and Muse are accepted for images, and a documented effort level is sent as
  it is, `max` included, instead of as a token budget. Gemini models that document
  `xhigh` receive it, and Gemini 2.5 Flash-Lite now follows the reasoning effort. The
  model suggestions of the wizard name current models. The audio method likewise takes
  `gpt-transcribe` and the Gemini models, no longer `whisper-1` or the GPT-4o
  transcription models.
- **v1.20.2** (24 December 2026) -- Runs spend less time on their own work, most of all
  runs over many short documents and over scans. Writes that wait together share one
  commit, and page images that are wanted faster than one process renders them are built
  in up to four helper processes. MuPDF's cache of decoded scans is emptied regularly,
  which lowers the memory of long runs. The pages of native extraction, of batch
  submissions and of batch results are stored in blocks. The shared modules and the tool
  lose functions no command used. Requests, page images and stored results are
  unchanged.
- **v1.20.1** (24 December 2026) -- The shared modules lose code no tool called, above
  all the one-step batch submission that the separate upload and create steps had
  replaced, and the four image preset functions become one table. The tests of the
  shared modules are now the same files in AutoExcerpter, ChronoMiner and
  ChronoTranscriber, pinned by a manifest beside them. The wizard tests no longer scan
  the whole repository for run databases. Runs behave as before.
- **v1.20.0** (20 December 2026) -- The capability table adds OpenAI's
  gpt-6.3-astra with the reasoning efforts `low` to `max` and structured outputs but
  no Flex processing, and the wizard lists it among its model suggestions.
- **v1.19.2** (6 December 2026) -- Upgraded `filelock` from 4.2.4 to 4.3.3 in
  `uv.lock`, within its current major, for the 30 advisories against releases before
  4.3.0: GHSA-22wc-j8c9-7gxg, GHSA-386w-3w6q-9c53, GHSA-57mc-wxv7-332q,
  GHSA-5qxg-3g64-7g62, GHSA-69rv-9gxw-r2jh, GHSA-6hxh-7x44-pwfg, GHSA-6w8w-m5rc-xhvp,
  GHSA-7mx6-8qvh-pvc4, GHSA-8f2v-28m2-26xx, GHSA-8gxc-gmm5-cjc4, GHSA-c7vg-7rqj-fjhq,
  GHSA-cx2x-xp53-fq3w, GHSA-f37p-fqrx-f498, GHSA-f65c-c2qh-wf3m, GHSA-fff3-xpx8-wvvv,
  GHSA-fmp2-7mgr-gp5h, GHSA-gqj6-5294-r46r, GHSA-gvhc-qmqx-22pq, GHSA-h4mc-mqxc-5vrm,
  GHSA-hjx8-83j4-9x3q, GHSA-j77v-qg7h-37qr, GHSA-jcf5-mpj4-xfg8, GHSA-jcqr-c9r9-vgjh,
  GHSA-jw9g-h6rh-jp8v, GHSA-q5j8-xrw5-8mhf, GHSA-qg3h-xpfc-449f, GHSA-qhq2-c99f-cqjv,
  GHSA-v72p-9mx4-gh3c, GHSA-vggp-mrgc-7g8j and GHSA-x3f4-g3q6-f985. The package
  arrives through `huggingface-hub` in the `audio` extra. No source change.
- **v1.19.1** (6 December 2026) -- The Google clients now state the setup they
  support, the Gemini Developer API with an API key sent through `httpx2`. Batch and
  chat clients pass `vertexai=False`, and both refuse `GOOGLE_GENAI_HTTP_CLIENT=httpx`
  and a true `GOOGLE_GENAI_USE_VERTEXAI` or `GOOGLE_GENAI_USE_ENTERPRISE` with an
  error naming the variable; before, these settings silently skipped the capture
  hooks or sent requests to Vertex AI. The characterization tests clear these
  variables, so the goldens no longer depend on the machine.
- **v1.19.0** (6 December 2026) -- Moved to the next majors of the provider SDKs:
  `openai` 3.65, `anthropic` 2.17 and `google-genai` 3.7 with
  `langchain-google-genai` 4.5.4. The three SDKs now send through `httpx2`, so the
  shared clients, capture hooks, timeouts and retry classification use `httpx2`
  in place of `httpx`. Batch requests pin the Anthropic API version 2023-06-01,
  which still accepts `temperature`, `top_p` and `top_k` for older models, and the
  Gemini API version `v1beta`, which serves the preview models; both match what
  the LangChain chat classes send. Anthropic's schema transform now drops the
  `type` beside an `enum`. `opencv-python` stays below 5: OpenCV 5.1 changes the
  bicubic `warpAffine` of the deskew step, which flips up to 0.14% of the
  binarized pixels of a deskewed page.
- **v1.18.0** (6 December 2026) -- The shared capability table resolves the
  generally available Gemini 4 models `gemini-4-carbon`, `gemini-4-neon` and
  `gemini-4-hydrogen` to rules of their own, modeled on `gemini-4-argon`: a context
  window of 1,048,576 tokens, 65,536 output tokens, structured output, image and audio
  input, and the thinking levels each model page lists (low to high for Carbon, low
  to xhigh for Neon and Hydrogen). Before, they fell through to the generic Gemini
  rule, which clamped output to 8,192 tokens and sent no thinking level.
- **v1.17.0** (6 December 2026) -- Upgraded dependencies within their current majors
  and raised the matching floors: `langchain-core` 1.9.1, `langchain-openai` 1.8.7,
  `langchain-anthropic` 1.9.0, `lxml` 6.2.1, `numpy` 2.5.5, `pydantic` 2.14.4, `PyYAML`
  6.0.4 and `httpx` 0.29.0, plus the dev tools `coverage` 7.18.0, `pytest-asyncio`
  1.5.0, `ruff` 0.17.6 and `types-PyYAML` 6.0.12.20261122. No dependency was removed.
  The major releases of `anthropic` (2.x), `google-genai` (3.x), `openai` (3.x) and
  `opencv-python` (5.x) are held, and `langchain-google-genai` stays at 4.4.3 because
  4.5 requires `google-genai` 3.x.
- **v1.16.0** (29 November 2026) -- PyMuPDF moves from 1.28.2 to 2.2, and the
  requirement becomes `PyMuPDF>=2.2,<3`. PyMuPDF 2.0 fixes CVE-2026-82035, a path
  traversal in the font extraction of its command line, for which the 1.x line has
  no fixed release; ChronoTranscriber never calls that path. PyMuPDF 2.x requires
  new packages, so the lockfile adds pymupdf-layout, pymupdf4llm, psutil and
  tabulate; it already held numpy, onnxruntime and networkx. Its MuPDF rounds
  pixmap edges outward, so a PDF page whose rendered width falls just above a
  whole pixel comes out one pixel wider; the model size caps still hold. No source
  change.
- **v1.15.1** (28 November 2026) -- The batch clients send with every phase of the
  settings' `timeouts`: the write and pool timeouts were left at 30 seconds, so an
  upload of a large batch part over a slow line timed out whatever
  `timeouts.write` said. The example settings say what the write timeout bounds.
- **v1.15.0** (26 November 2026) -- `repair --ok --indices LIST` transcribes the
  chosen pages of a finished document again in the same store, also where they
  already hold text, synchronously or with `--batch`, and renders the document
  again. A chosen page keeps its text, its outcome and its place in the rendered
  file until an answer with text replaces it: a failed call, a blank answer, a
  rejected batch and an error result leave it as it was and count as a failed
  attempt. `--ok` needs `--indices`, names every requested index that is no
  stored page, and changes no table of the store.
- **v1.14.1** (25 November 2026) -- The capability table no longer lists Flex
  processing for gpt-6.2-sol and gpt-6.2-astra. OpenAI publishes no Flex price
  for them and its API refuses `service_tier=flex`, so a run with the `flex`
  tier failed on every request. These models now get no tier, with the usual
  warning.
- **v1.14.0** (17 November 2026) -- The capability table knows gpt-6.2-sol and
  gpt-6.2-astra. Both take text and image input with structured outputs and
  the reasoning efforts `low` to `max`, so `none` and `minimal` become `low`.
  gpt-6.2-sol otherwise takes the settings of gpt-6.1-sol and gpt-6.2-astra
  those of gpt-6-astra (Flex processing, image detail, prompt caching), and the
  wizard suggests both models.
- **v1.13.0** (14 November 2026) -- Schemas and classifiers can live in folders
  outside the repository. The repeatable flags `--schemas-dir` and
  `--classifiers-dir` and the settings lists `schemas_dirs` and `classifiers_dirs`
  name user folders that every lookup searches before the bundled `schemas/` and
  `classifiers/`. A user file shadows the bundled file of the same file name, and
  a name that two user folders hold is an error naming both files. Every LLM run
  with a schema now records the hash of its schema text in its run record
  (`schema_sha256` in `runs.spec`), the hash under which the text is stored in
  `artifacts`. A run that would write pages into a document while leaving in
  place a done page made under another recorded schema is refused: on resume,
  in `repair` unless it replaces every such page, and while a page of another
  schema awaits a batch. `--force` is never refused, and neither are pages of
  unknown schema, made by an earlier version, in the text format or without a
  model. `repair` now stores its schema text as an artifact. No table of the
  store changes.
- **v1.12.1** (14 November 2026) -- A README paragraph on the folders a search
  never enters is wrapped to the documentation's line length. Nothing else
  changed.
- **v1.12.0** (14 November 2026) -- The repository ships a skill for coding
  agents in `skills/chronotranscriber/`. `SKILL.md` gives the steps of a job (dry
  run, sample, run, verify) and the conventions for image settings, context files,
  the decision pre-pass, classifiers and the store; `REFERENCE.md` lists the fixes
  the error messages do not name. The skill defers to the README and `--help` for
  flags and behavior, and the README's new Agent Skill section says how to install
  it. The tool's code and behavior are unchanged.
- **v1.11.0** (13 November 2026) -- `transcribe` (methods llm and audio-api),
  `classify pages` and `classify documents` gain `--open-items N` (default 1,
  settable in `defaults:`). `--concurrency` now bounds the requests of the whole
  run (`concurrency.audio` for recordings), and `--open-items` sets how many
  items share them: the run opens the next item whenever the open ones cannot
  fill the limit, so a folder of small items no longer leaves most requests
  idle. 40 two-page PDFs at `--concurrency 16` against an endpoint answering
  after 1 s took 7.6 s with eight items open, against 46 s with one. Progress
  lines of open items interleave and name their document. Each item keeps its
  own lease, files are rendered one item at a time, and the summary and the exit
  code follow the item order whatever the timing. A provider stop closes every
  open item and counts the pending units over all of them; an item that was
  only opening then is left as it was, also under `--force`. The option has no
  effect, with a warning, under `--batch`, with a method that calls no provider
  and on a run of one item. The stored run spec records `open_items` only above
  1. With the default of 1 a run behaves as before. The shared package gains
  `common/scheduler.py`.

- **v1.10.0** (13 November 2026) -- ChronoTranscriber now reads input folders
  through the discovery module it shares with AutoExcerpter and ChronoMiner
  (`common/discovery.py`). A run processes its items in the natural order of
  their paths below the input folder (`p2` before `p10`, `vol_2/` before
  `vol_10/`, letter case ignored), the order `--select` numbers them in, so
  `--select N` can name another item than before; `--select` also searches those
  paths, and auto mode no longer groups its items by type or method.
  `--recursive` reads every level of subfolders in every mode, auto mode
  included. Under `--type images` it takes every folder at any depth that
  directly holds page images, instead of every direct subfolder, and skips with
  a warning an image folder that lies inside another. `--files` takes paths
  relative to the input folder, with forward or back slashes, and is now
  accepted in auto mode; two spellings of one path give one item, and a path
  that leaves the input folder is refused. Discovery skips `.mabillon`, the kept
  working folders, an `--output` folder inside the input and context sidecars,
  and enters no folder link or junction; a run that leaves out a folder named
  like a kept working folder (`audio_chunks`, `preprocessed_images_tesseract`)
  says so in a warning. Two items that would share an output
  are refused before any input is hashed, and the error names every pair.
  `classify pages` and `classify documents` gain `--concurrency` (default 16)
  and send up to that many requests of an item at once; a run stop lets the
  requests in flight finish and starts no further one. `--batch` renders and
  submits pages in slices of at most 64 MiB, so a large book becomes several
  batches and is never held in memory whole; a refused part leaves the pages
  after it pending. Document names and output paths are unchanged, so existing
  output folders resume as before.

- **v1.9.0** (13 November 2026) -- When the attempt context of `ext.py` answers a
  failed call with the new decision `STOP`, because a provider will serve no
  further calls of the run, `transcribe`, `repair` and `classify` stop at once
  with the new exit code 3. Before, they retried every page until all had failed.
  No further request is sent, calls already in flight finish, and the item in
  work is rendered from its finished units and released. Its unprocessed units
  stay pending; for `repair`, these are the pages it had reset, which a
  `transcribe` rerun takes up. No further item starts. The JSON lines of the
  three commands carry a new `stopped` field, null unless the run was stopped, one
  error line names the reason and how much was left, and `--help` lists the exit
  code. Planning hashes the inputs eight at a time and reads each output root's
  database once for all its items. A render reads each document when its turn
  comes and leaves it alone, without a lease or a write, when its files and rows
  already match the store. The stored message of a failed attempt names the
  transport error behind it, for example `(cause: httpx.ReadTimeout)`. The
  shared package gains `Decision.STOP`, `RunStopped`, `StopSignal`, `heed_stop`,
  `ExitCode.STOPPED` and the connection-level `resume_state`.
- **v1.8.2** (9 November 2026) -- The characterization test runner merges a nested
  condition into its final branch, so `ruff check` passes again; no behavior
  changes.
- **v1.8.1** (8 November 2026) -- pyasn1 moves from 0.6.4 to 0.6.5 in
  `uv.lock` for GHSA-2qm8-x737-gmw5, GHSA-9m75-vc3g-4x39, GHSA-fm9c-5rcf-2q5p
  and GHSA-mm57-4v3p-rchx. No source change.
- **v1.8.0** (8 November 2026) -- Native PDF renders now stay within the
  `max_pixels_per_page` memory guard (24 MP) like numeric renders and record
  `memory_guard` when it lowers the zoom. A shared `check_request_size` in
  `common/provider_requests.py` holds every request to its provider's limits: each
  image, the context image included, within the family's per-image payload limit, and a
  Google request's images and prompt text together within 20 MB; a request over a limit
  is not sent and fails its page or chunk with the reason, while the rest of a batch is
  submitted and requests within the limits are unchanged. A synchronous repair without
  recorded image settings now sends the detail and media resolution of the settings its
  pages are rendered with.
- **v1.7.0** (8 November 2026) -- Gemini models at `--image-detail original` now get
  their pages at the rendered size, without the 768x1536 box and its padding, and every
  image part of synchronous and batch requests carries media resolution `ultra_high`;
  before, Google dropped `original` and sent the box-fitted page at `high`. The shared
  `common/image_presets.py` sets the Google section accordingly and adds
  `native_render_unbounded`, which the local check of native renders now calls;
  ChronoTranscriber, ChronoMiner and AutoExcerpter carry the same copy. A synchronous
  repair now sends the context image with the pages' recorded detail, and the warning
  that a resize profile discards native resolution no longer appears for pages sent
  unscaled.
- **v1.6.0** (7 November 2026) -- Refreshed dependencies within their current majors:
  `langchain-core` 1.7.6, `langchain-openai` 1.7.4, `langchain-anthropic` 1.7.10,
  `langchain-google-genai` 4.4.3, `EbookLib` 0.21, and the dev tools `coverage` 7.17.2,
  `ruff` 0.17.4, `types-PyYAML` 6.0.12.20261103 and `pytest-asyncio` 1.4.1.post1, with
  their floors raised to match. Declared `pydantic>=2.14.3` as a direct runtime
  dependency, since `llm/client.py` imports it. No dependencies were removed. Held
  majors: `anthropic` 0.125 (2.x available), `openai` 2.54 (3.x), `google-genai` 2.34
  (3.x, now capped below 3), `PyMuPDF` 1.28 (2.x) and `opencv-python` 4.14 (5.x).
- **v1.5.0** (6 November 2026) -- `transcribe` and `repair` take
  `--presence-penalty`, `--frequency-penalty`, `--top-k`, `--min-p` and
  `--repetition-penalty`, settable from `defaults:` like `--temperature`. Unset, a
  request is unchanged. A set value goes to the providers that take it: OpenRouter
  and custom endpoints get all five, Google models that take samplers the penalties
  and `top_k`, Anthropic `top_k` when no thinking is sent; the OpenAI Responses API
  takes none of them. Elsewhere the run warns that the value has no effect, and the
  dry-run view drops it. The shared `common/` modules `provider_requests.py`,
  `spec_view.py` and `standard_options.py` are synced with AutoExcerpter and
  ChronoMiner.
- **v1.4.0** (6 November 2026) -- `transcribe` and `repair` take
  `--openrouter-provider NAME`, which pins the provider that serves OpenRouter model
  requests: each request then carries OpenRouter's routing object `{"order":
  [NAME], "allow_fallbacks": false, "require_parameters": true}` as `provider`, so
  one provider serves the run and a request it cannot serve fails instead of going
  to another provider. The flag is set on the command line only; for other providers
  it has no effect and says so, and the dry-run spec shows it for OpenRouter models.
  Decision-model requests keep OpenRouter's routing. The shared `common/` modules
  `provider_requests.py`, `spec_view.py` and `standard_options.py` are synced
  with AutoExcerpter and ChronoMiner.
- **v1.3.2** (6 November 2026) -- Discovery no longer enters `.mabillon` folders,
  in which Mabillon v0.10.0 keeps its working state below an output root it shares
  with ChronoTranscriber. A recursive run or an auto-mode scan over such a root used
  to take the agent's scratch images and unit files as inputs.
- **v1.3.1** (5 November 2026) -- A rerun of `transcribe` after a killed run no longer
  skips the killed run's items for the 10 minutes its leases stay valid. Before the
  run it reads the leases on its items again every 90 seconds; a lease whose expiry
  does not move belongs to a run that has stopped, and the rerun waits until it
  expires and then transcribes the item, while an item whose lease is renewed stays
  blocked and exits 1. A leased document without stored units is now blocked at
  planning.
- **v1.3.0** (1 November 2026) -- Refresh the dependencies within their current majors
  and cap `anthropic`, `openai` and PyMuPDF below their next majors. PDF and MOBI code
  imports `pymupdf` instead of the deprecated `fitz`, whose warning broke the interrupt
  and killed-submit handshakes. A new `error_type_of` in `common/capture.py` keeps
  stored error types at their provider names under the LangChain 1.7 error wrappers, so
  a server error is still recorded as `InternalServerError`. The shared capability
  table adds `gemini-4-argon`, with audio input, and corrects the context limit of
  `gemini-3.8-flash` and `gemini-3.7-flash` to 1,048,576 tokens.
- **v1.2.3** (30 October 2026) -- A complete document no longer takes a
  requested file the store holds no record of as current: such a file is
  rendered, so the overwrite guard records it when it matches the rendering and
  otherwise keeps it with the warning about a file changed outside the tool.
  Earlier the run skipped it silently. `set_units_stale` in the shared
  `common/store.py` also marks the document's rendered files stale when it
  flags a unit.
- **v1.2.2** (30 October 2026) -- A rendered file no longer stays current after
  a later run changes the units it was rendered from. Each write that creates,
  writes, resets or deletes a document's units, and the abandonment of a batch
  submission that holds them, marks every rendered file of the document stale
  in the same transaction, and rendering clears the flag of each file it
  records. Earlier, a format rendered by a partial run (`--pages 1 --formats
  txt`) stayed current after a run in another format completed the document,
  so a later `--formats txt` run kept the incomplete file. The change is in the
  shared `common/store.py`, which ChronoMiner and AutoExcerpter vendor.
- **v1.2.1** (30 October 2026) -- A resumed document no longer mixes two
  versions of its input. Every document now records the identity of its input,
  a file's SHA-256 or, for an image folder, which recorded none before, the
  SHA-256 of its images in page order with their file names, and a
  transcription run refuses an item whose stored identity differs, partial and
  complete alike, until `--force` transcribes it from scratch; `repair` refuses
  such a document too, and so does a run whose input changes between planning
  and the item's turn or cannot be hashed. Earlier, a resume recorded the new
  file's hash and transcribed only the pending pages from it. Planning now reads
  every input once. A document that records no identity, such as every image
  folder transcribed so far, is trusted and records its identity on the next run
  that writes it, with a note. The page order of an image folder breaks ties of
  the natural order by file name (`page_01.png` before `page_1.png`), so it no
  longer depends on how the file system lists the folder; this reorders only
  folders whose names tie. Tesseract no longer files a folder image named like
  a PDF page (`page_1.png`) under the page number in its name, which could
  store a page at another image's index; it takes its place in the page order
  and records its file name as source index. A resume or repair refuses a
  folder document, with or without an identity, whose stored pages no longer
  fit its images (an image added or removed, or a page labeled with another
  image than the one at its index) until `--force`, and the classify commands
  refuse it, so that no answer joins the page of another image. A run and
  `repair` check the input and the stored identity again under the document's
  lease and
  record an identity only there. A forced replacement writes the new unit
  plan, the image settings and the new identity, drops the old pre-pass page
  types and the units outside the plan, and marks every rendered file stale,
  all in one transaction that an open or unresolved batch submission holding
  any of the document's units refuses. The classify
  commands record the same identity; folder answers recorded by v1.2.0 count
  as answers about another input, so classify those folders again.
- **v1.2.0** (30 October 2026) -- `classify pages` and `classify documents`
  ask a decision model the questions of a classifier file about the pages of
  PDFs and image folders, or about each item from its first pages, and record
  the answers without transcribing or gating anything. The commands select
  items as `transcribe` does, take the name of the stored document of the same
  input path, join `page_text` on the page's ordinal, reuse the stored answers
  of an unchanged request unless `--force` is given, flag the answers of a
  changed input (a file's SHA-256 or an image folder's digest) stale, refuse an
  item whose stored document records another input file, and report the asked, reused and
  failed units with their `classify` usage in the JSON summary. Five public
  classifiers ship in `classifiers/` (`page_kind`, `script_and_hand`,
  `language`, `layout`, `document_type`). The answers land in the new
  `classifications` view of the store, whose component registers beside the
  tool's own; that component steps to version 3, so earlier releases refuse an
  upgraded store. The vendored common package gains the shared classification
  core: classifier files (`classifiers.py`), request planning and the decision
  runner (`decision_runner.py`), the `classifications` store component
  (`classify_store.py`), `images.decision_jpeg`, `store.write_unleased` and the
  shared classify options. The page-type pre-pass of `--decisions` runs on the
  shared runner and sends the same requests as before; as a deliberate change,
  it now counts the billed usage of a malformed answer, which the earlier pass
  dropped.
- **v1.1.3** (29 October 2026) -- The Pillow requirement is raised to
  13.0, the first release that fixes the FlashPix, TIFF-writer and
  multi-frame loader advisories, so that no install resolves a vulnerable
  Pillow. The lock already held 13.0.0.
- **v1.1.2** (29 October 2026) -- The guided UI asks for the decision-model
  pre-pass of an LLM transcription after the page images: off, shadow or
  apply, and with the pass on, the decision model, its API and its endpoint.
  The printed command carries the answers as `--decisions`,
  `--decision-model`, `--decision-provider` and `--decision-endpoint`.
- **v1.1.1** (29 October 2026) -- The decision pre-pass keeps the retry budgets of
  the transcription calls: timed-out attempts stop at `retry.timeout_attempts`,
  malformed answers count against `retry.validation_attempts`, and the vendored
  `decision_client.py` raises `DecisionStatusError`, whose HTTP status the retry
  ladder reads. A pre-pass that fails after its retries leaves every page to
  transcription with a warning instead of stopping the document.
- **v1.1.0** (29 October 2026) -- `--decisions shadow|apply` adds a decision-model
  pre-pass to `--method llm`: OpenAI's `/v1/decisions` or OpenRouter's decision
  API (default `typesafe/jev-1.14`) gives every page still to transcribe one of
  18 general page types, or 21 under `decisions.profile: culinary`, read in
  groups of `decisions.pages_per_request` downscaled pages. The types land in
  the new `page_types` table and the `page_type` column of `page_text` (store
  component version 2). `apply` skips pages that are likely binding, blank or
  scan target, with the outcome `skipped_no_text`, but only where
  `decisions.thresholds` holds a threshold for the run's request fingerprint;
  `repair --skipped` transcribes such pages. The vendored common package gains
  `decisions.py` (request bodies and typed answers for both dialects),
  `decision_client.py`, `page_types.py` and the shared decision options and
  settings block.
- **v1.0.5** (27 October 2026) -- The lockfile moves `filelock` from 3.32.2
  to 4.2.4 and `setuptools` from 83.0.0 to 84.2.1, which closes the open
  Dependabot advisories (one high and one low for `filelock`, fixed in 4.2.1;
  one low for `setuptools`, fixed in 84.1.0). Both are transitive: `filelock`
  comes through `huggingface-hub` and `setuptools` through `ctranslate2`, both
  under the `audio` extra. The code imports neither, and the test suite,
  ruff and mypy pass unchanged.
- **v1.0.4** (27 October 2026) -- The capability table knows `gpt-6.1-terra`:
  it takes text and image input and structured outputs like `gpt-6.1-sol`,
  accepts the reasoning efforts none to max, and shares the GPT-6 handling of
  verbosity, Flex and prompt caching. Before, the model resolved as text-only
  and image transcription refused it. The vendored `chronotranscriber/common/`
  modules now meet the Google docstring rules as well, so ruff no longer
  exempts them. The Ctrl+Break test hands its child process a settings file in
  the test's temporary folder, so the child no longer reads
  `config/settings.yaml` or writes to the repository's `logs/`.
- **v1.0.3** (27 October 2026) -- Documentation patch: ruff now checks
  docstrings with the pydocstyle rules (`D`) under the Google convention, and
  the package's docstrings follow it, with one-sentence summaries and new
  docstrings for the protocol members of the run events, the batch submitter,
  the transcription methods and the submitted document. The vendored
  `chronotranscriber/common/` modules are exempt, since they stay
  byte-identical with the other tools. Behavior is unchanged.
- **v1.0.2** (26 October 2026) -- Security patch: the lockfile moves Pillow to
  13.0.0, which closes the Pillow 12.3.0 advisories, among them the TIFF decoder
  reads GHSA-c6hw-5grf-ff96 and GHSA-q45j-58j2-45rg and the MIC frame-count loop
  GHSA-22hg-r758-rrw9, which scanned page images can reach. Dependency versions
  only; no code changes.
- **v1.0.1** (24 October 2026) -- Security patch: the lockfile moves certifi to
  2026.10.23, which closes GHSA-6q48-6c7w-9gw2, and urllib3 to 2.8.0, which closes
  GHSA-8988-9cw3-xx77, GHSA-vxq7-64xx-v4gw and GHSA-gh4c-6fx4-qh6g. Dependency versions
  only; no code changes.
- **v1.0.0** (19 October 2026) -- First release. ChronoTranscriber is one
  `chronotranscriber` package whose core in `run.py` has three entry points,
  discover, plan and run; the command line (`cli/`) and the guided terminal UI
  (`ui/`) both call them, and the core reports through run events instead of
  printing. The commands `transcribe`, `repair`, `batch check`, `batch cancel`,
  `render`, `drop` and `ui` are each built from an option table in `spec.py`, from
  which the argparse parser and the wizard steps follow; every command offers
  `--dry-run`, a one-line `--json` summary and documented exit codes.
  `settings.py` reads one settings file of machine values (API key variables,
  endpoints, timeouts, rate limits, retries) with an optional `defaults:` block
  keyed by option names; a flag wins over a settings default, and a settings
  default over the code default. Six sources (PDF, image folder, EPUB, MOBI, audio,
  and an auto mode for mixed folders) meet five methods: `llm` (a vision model on
  OpenAI, Anthropic, Google, OpenRouter or a named OpenAI-compatible endpoint, with
  the response formats `schema`, `json` and `text`), `tesseract`, `native` (the
  text layer), `whisper` (faster-whisper) and `audio-api`; the default model is
  gpt-6-luna at `xhigh` effort. Every output folder holds a
  `chronotranscriber.sqlite` store that commits each unit as it finishes, together
  with every provider response verbatim, the runs with their effective specs and
  the batch submissions; its views `page_text`, `document_status` and
  `page_attempts` are the read contract. Leases keep two runs from working one
  document, resume reads only the store, `render` writes the `txt` and `md` files
  from it without model calls, `drop` deletes documents from it, and `repair`
  transcribes failed pages again. The batch layer submits, checks (once or with
  `--wait`), finalizes and cancels through the batch APIs of OpenAI, Anthropic and
  Google, and records each submission before its upload, so that an unconfirmed
  submission can be adopted or abandoned. The logic shared with AutoExcerpter and
  ChronoMiner lives in `common/`, vendored byte-identically and pinned by hash in
  `common/MANIFEST.json`: the store and its SQLite writer, the option tables and
  standard option rows, the settings schema and loader, the wizard framework, the
  provider request builders and request options, the model capability table with
  its sourced vendor facts, the image presets, retry, rate limits, structured
  calls, response capture, item selection, the batch backends with batch
  reconciliation, interrupt handling and the heartbeat file. ChronoTranscriber
  passes its own image presets and request rules to them. The extension seam
  `ext.py` defines the hooks through which a local access layer extends the tool:
  extra arguments (`register_args`, `extra_argv`), settings blocks
  (`settings_blocks`), wizard steps (`wizard_steps`), a startup hook (`startup`),
  consent to batch submission (`batch_allowed`), the key variables and the access
  line of the review screen (`key_variables`, `describe_access`), client options
  (`client_options`) and an attempt context around every model call (`attempt`).
  In this release every hook passes everything through.
