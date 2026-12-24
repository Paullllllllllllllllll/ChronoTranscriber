"""The LLM method: PDF pages and folder images sent to a vision model.

Every page of the item is a ``page`` unit of the item's store document,
planned as ``pending`` before the first call, so a ``--pages`` run leaves
the document partial. The pages still to do (pending, plus failed with
``--retry-errors``) are rendered and encoded in memory and transcribed
concurrently through
:class:`~chronotranscriber.llm.transcription.PageTranscriber`, each unit
committed to the store as it finishes; under ``--batch`` they are submitted
to the provider's batch API instead. The method writes no file: the run core
renders the item from the store.

With ``--decisions shadow`` or ``apply`` a decision model first gives every
page still to do its page type (:mod:`chronotranscriber.llm.decide`), stored
in the ``page_types`` table. Under ``apply``, with a threshold the settings
hold for the request's fingerprint, a page whose no-text probability reaches
it is written as done with outcome ``skipped_no_text`` and never sent to the
vision model.
"""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Mapping
from pathlib import Path
from typing import Any

import httpx2

from chronotranscriber.common.decisions import MalformedAnswer
from chronotranscriber.common.native import changed_image_settings
from chronotranscriber.common.page_types import VERSION as TAXONOMY_VERSION
from chronotranscriber.common.store import PlannedUnit
from chronotranscriber.llm.decide import SKIPPED_OUTCOME, PageDecider, page_bytes
from chronotranscriber.llm.transcription import ROLE, PageTranscriber
from chronotranscriber.methods import Item, Job, NothingSelectedError, PageCounter
from chronotranscriber.methods.pages import transcribe_payload
from chronotranscriber.methods.units import DocumentHandle, run_unit_stream
from chronotranscriber.output.store import image_settings_record, page_type_rows
from chronotranscriber.sources.images import (
    FolderPages,
    PageImage,
    folder_image_name,
    list_folder_images,
    resolve_image_settings,
    stream_pages,
)
from chronotranscriber.sources.pdf import PDF_PAGE_NAME, PdfPages, PDFProcessor
from chronotranscriber.spec import RunSpec

__all__ = [
    "ROLE",
    "BatchSubmissionFailedError",
    "ImageSettingsChangedError",
    "LlmTranscriber",
    "image_record",
]

logger = logging.getLogger(__name__)


class ImageSettingsChangedError(RuntimeError):
    """The document's stored pages were produced with other image settings."""


class BatchSubmissionFailedError(RuntimeError):
    """A batch submission was refused without a fallback, or left unresolved."""


def image_record(
    spec: RunSpec, original_max_side_px: int | None = None
) -> dict[str, Any]:
    """Return the image-settings record of *spec*'s model and image options.

    *original_max_side_px* is the ``images`` setting of that name.

    Raises:
        ValueError: An image setting is invalid.
    """
    model = spec.model
    settings, model_type, _section = resolve_image_settings(
        model.provider, model.model, spec.images, original_max_side_px
    )
    return image_settings_record(settings, model_type)


def _recorded(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return dict(value) if isinstance(value, Mapping) else None


class LlmTranscriber:
    """Transcribe PDFs and image folders with the run's vision model.

    In batch mode the pages go to the batch API. A client is opened there
    only with ``--sync-fallback``, so that the pages of a refused submission
    are transcribed synchronously.
    """

    def __init__(self, job: Job) -> None:
        self.job = job
        self._client: PageTranscriber | None = None
        self._decider: PageDecider | None = None

    async def open(self) -> None:
        """Build the transcription client; in batch mode only for the fallback.

        The decision client is built whenever ``--decisions`` is not off.
        """
        if self.job.spec.decision.mode != "off":
            self._decider = PageDecider(self.job.spec.decision, self.job.env)
        if self.job.batch and not self.job.spec.run.sync_fallback:
            return
        spec = self.job.spec
        self._client = PageTranscriber(
            spec.model,
            self.job.env,
            schema_path=self.job.schema_path,
            prompt_path=spec.prompt.prompt,
            image_detail=spec.images.detail,
            role=ROLE,
            schema_text=self.job.schema_text,
        )

    async def close(self) -> None:
        """Close the client."""
        client, self._client = self._client, None
        if client is not None:
            await client.close()
        decider, self._decider = self._decider, None
        if decider is not None:
            await decider.aclose()

    async def transcribe(self, item: Item) -> list[Path]:
        """Transcribe one PDF or image folder into its store document.

        Returns no paths: the run core renders the item.

        Raises:
            RuntimeError: The run core opened no store document for the item.
            NothingSelectedError: The page range selects no page.
            ImageSettingsChangedError: The stored pages used other image
                settings.
            UnitsFailedError: A page failed or could not be stored.
        """
        if item.document is None:
            raise RuntimeError(f"No store document is open for '{item.name}'.")
        handle = item.document
        client: PageTranscriber | None = None
        if self._client is not None:
            client = self._client.for_item(item.context, item.context_image)
        is_folder = item.source == "images"
        units = self._units(item.path, is_folder)
        if not units:
            noun = "images" if is_folder else "pages"
            self.job.events.warning(f"No {noun} found in '{item.name}'.")
            return []
        selected = list(range(len(units)))
        if item.pages is not None:
            selected = item.pages.resolve(len(units))
            if not selected:
                noun = "images" if is_folder else "pages"
                raise NothingSelectedError(
                    f"Page range '{item.pages.describe()}' yielded no {noun} for "
                    f"'{item.name}' ({len(units)} {noun}). Skipping."
                )
        model = self.job.spec.model
        img_cfg, model_type, section = resolve_image_settings(
            model.provider,
            model.model,
            self.job.spec.images,
            self.job.settings.images.original_max_side_px,
        )
        if client is not None:
            client.page_detail = str(img_cfg.get("resolved_detail") or "") or None
        record = image_settings_record(img_cfg, model_type)
        todo = await self._plan(handle, units, record)
        needed = [index for index in selected if index in todo]
        already = len(selected) - len(needed)
        if already:
            logger.info("Skipped %d pages already stored for %s", already, item.name)

        async def source(indices: list[int]) -> AsyncGenerator[PageImage]:
            pages_type = FolderPages if is_folder else PdfPages
            pages = pages_type(item.path, img_cfg, model_type, section=section)
            # Closing this generator must close the page source at once: a
            # refused batch reads the same file again right after.
            async with contextlib.aclosing(stream_pages(pages, indices)) as stream:
                async for page in stream:
                    yield page

        needed = await self._decide(handle, needed, source, record)
        if not needed:
            return []

        if self.job.batch:
            if await self._submit(item, handle, source(needed)):
                return []
            # Parts accepted before the refused one stay held by their batch.
            todo = set(handle.todo(retry_errors=self.job.retry_errors))
            needed = [index for index in needed if index in todo]

        counter = PageCounter(
            self.job.events,
            item.name,
            total=len(needed),
            unit="image" if is_folder else "page",
            already_complete=already,
            document=handle,
        )
        item.lane.expect(len(needed))
        await run_unit_stream(
            handle,
            source(needed),
            client,
            transcribe_payload,
            concurrency=self.job.spec.run.concurrency,
            delay=self.job.settings.concurrency.delay_between_tasks,
            on_unit=counter,
            lane=item.lane,
        )
        return []

    async def _decide(
        self,
        handle: DocumentHandle,
        needed: list[int],
        source: Callable[[list[int]], AsyncIterator[PageImage]],
        upstream: Mapping[str, Any],
    ) -> list[int]:
        """Record the page types of *needed*; return the pages still to send.

        Without a decision model, *needed* comes back unchanged. *upstream*
        is the image-settings record the pages are rendered with.

        Under ``apply`` with a threshold for the request, pages at or above it
        are written as skipped and left out of the returned list.
        """
        decider = self._decider
        if decider is None or not needed:
            return needed

        async def images() -> AsyncIterator[tuple[int, bytes]]:
            async for page in source(needed):
                if page.render_error is None and page.base64:
                    yield page.index, page_bytes(page.base64)

        try:
            decisions = await decider.classify(handle.name, images())
        except (httpx2.HTTPError, MalformedAnswer, OSError) as exc:
            self.job.events.warning(
                f"The decision pre-pass failed for '{handle.name}' ({exc}); "
                "its pages are transcribed without it."
            )
            return needed
        if not decisions:
            return needed
        fingerprint = decider.fingerprint(upstream)
        await handle.store.write(
            handle.lease,
            page_type_rows(
                handle.name,
                [(d.idx, d.page_type, d.probabilities) for d in decisions],
                taxonomy=TAXONOMY_VERSION,
                profile=decider.profile,
                model=decider.spec.model,
                fingerprint=fingerprint,
                run_id=handle.run_id,
            ),
        )
        threshold = decider.threshold(fingerprint)
        if self.job.spec.decision.mode != "apply" or threshold is None:
            if self.job.spec.decision.mode == "apply":
                self.job.events.warning(
                    f"No validated decision threshold for request {fingerprint}; "
                    f"'{handle.name}' is recorded only (see decisions.thresholds)."
                )
            return needed
        skipped = {d.idx: d for d in decisions if d.no_text >= threshold}
        for idx, decision in skipped.items():
            await handle.write(
                idx,
                status="done",
                content=f"[No transcribable text: {decision.page_type}]",
                outcome=SKIPPED_OUTCOME,
                provenance={
                    "decision": {
                        "page_type": decision.page_type,
                        "no_text": round(decision.no_text, 4),
                        "threshold": threshold,
                        "fingerprint": fingerprint,
                    }
                },
                model=decider.spec.model,
                provider=decider.dialect,
            )
        if skipped:
            logger.info(
                "Skipped %d pages without text in %s", len(skipped), handle.name
            )
        return [idx for idx in needed if idx not in skipped]

    @staticmethod
    def _units(path: Path, is_folder: bool) -> list[PlannedUnit]:
        """Return every page of the item as an expected unit."""
        if is_folder:
            return [
                PlannedUnit(idx, name, name)
                for idx, name in enumerate(
                    folder_image_name(image) for image in list_folder_images(path)
                )
            ]
        total = PDFProcessor(path).page_count()
        return [
            PlannedUnit(idx, PDF_PAGE_NAME.format(number=idx + 1), idx)
            for idx in range(total)
        ]

    async def _plan(
        self, handle: DocumentHandle, units: list[PlannedUnit], record: dict[str, Any]
    ) -> set[int]:
        """Plan *units* with the image settings *record*; return those to do.

        ``--force`` starts the document over instead.

        Raises:
            ImageSettingsChangedError: A user image setting changed.
        """
        retry_errors = self.job.retry_errors
        if self.job.force:
            await handle.replace_units(units, image_settings=record)
            return set(handle.todo(retry_errors=retry_errors))
        if not handle.fresh:
            self._check_settings(handle, record)
        return set(
            await handle.plan_work(
                units, retry_errors=retry_errors, image_settings=record
            )
        )

    @staticmethod
    def _check_settings(handle: DocumentHandle, record: dict[str, Any]) -> None:
        """Compare the document's image settings with *record*.

        A changed model alone passes; a changed user setting refuses
        the item while it holds stored pages.

        Raises:
            ImageSettingsChangedError: A user image setting changed.
        """
        row = handle.store.document(handle.doc_id)
        recorded = _recorded(row.image_settings) if row is not None else None
        stored = row is not None and (row.units_done + row.units_failed) > 0
        if recorded is not None and stored:
            changed = changed_image_settings(recorded, record)
            if changed:
                raise ImageSettingsChangedError(
                    f"Image settings changed for '{handle.name}': "
                    f"{', '.join(changed)}. Skipping it; use --force to replace "
                    "the existing run."
                )

    async def _submit(
        self, item: Item, handle: DocumentHandle, payloads: AsyncGenerator[PageImage]
    ) -> bool:
        """Submit the pages as they render; False to transcribe them synchronously.

        A refused submission fails the item unless ``--sync-fallback`` is
        set; an unresolved one always fails it, its pages left blocked. The
        page stream is closed when the submission ends.

        Raises:
            BatchSubmissionFailedError: The submission was not accepted.
        """
        submit = self.job.submit
        if submit is None:
            raise RuntimeError("The run core set no batch submitter.")
        fallback = self.job.spec.run.sync_fallback
        try:
            outcome = await submit(
                payloads,
                document=handle,
                spec=self.job.spec,
                settings=self.job.settings,
                schema_path=self.job.schema_path,
                context=item.context,
                context_image=item.context_image,
                schema_text=self.job.schema_text,
            )
        finally:
            await payloads.aclose()
        if outcome.status == "submitted":
            return True
        if outcome.status == "refused":
            detail = outcome.detail or "the provider refused the batch"
            if not fallback:
                raise BatchSubmissionFailedError(detail)
            self.job.events.warning(
                f"Batch submission failed for '{item.name}' ({detail}); falling "
                "back to synchronous processing (--sync-fallback enabled)."
            )
            return False
        detail = f" ({outcome.detail})" if outcome.detail else ""
        raise BatchSubmissionFailedError(
            f"The batch submission of '{item.name}' is unresolved{detail}: the "
            "provider may have created the batch. Its pages stay blocked; run "
            "'chronotranscriber batch check' to reconcile it."
        )
