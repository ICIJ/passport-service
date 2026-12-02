import asyncio
import hashlib
import logging
import os
from collections.abc import AsyncGenerator, Iterable
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache, partial
from pathlib import Path

import pymupdf
from aiohttp import ClientResponseError
from icij_common.pydantic_utils import safe_copy
from PIL import Image, UnidentifiedImageError
from pymupdf import Document, EmptyFileError, FileDataError

from ..constants import (
    COLOR_LUT,
    GOTENBERG_SUPPORTED_EXTS,
    PDF_EXT,
    PIL_PNG,
    PNG_EXT,
    Colorspace,
)
from ..exceptions import REPORTED_ERRORS as _REPORTED_ERRORS
from ..exceptions import (
    InvalidImage,
    InvalidPDF,
    ProcessingTimeout,
    UnsupportedDocExtension,
)
from ..objects import DocMetadata, Error, ProcessingReport
from ..utils import run_with_concurrency
from .pdf_conversion import GotenbergClient

DEFAULT_DOC_PROCESSING_BATCH_SIZE = 10

logger = logging.getLogger(__name__)


def get_pil_supported_extensions() -> list[str]:
    exts = Image.registered_extensions()
    return [ex for ex, f in exts.items() if f in Image.OPEN]


PIL_SUPPORTED_EXTENSIONS = get_pil_supported_extensions()
SUPPORTED_DOC_EXTS = set([PDF_EXT] + PIL_SUPPORTED_EXTENSIONS)
SUPPORTED_DOC_EXTS_LIST = sorted(SUPPORTED_DOC_EXTS)

REPORTED_ERRORS = _REPORTED_ERRORS


async def preprocess_docs(
    docs_metadata: list[DocMetadata],
    output_dir: Path,
    executor: ProcessPoolExecutor,
    gotenberg_client: GotenbergClient,
    preprocessing_batch_size: int,
    *,
    pdf_conversion_concurrency: int = 2,
    # TODO: use an enum here ?
    colorspace: Colorspace = Colorspace.RGB,
) -> AsyncGenerator[ProcessingReport, None]:
    n_processes = executor._max_workers
    # TODO: remove this when a proper PDF service is running
    docs_metadata = deepcopy(docs_metadata)
    # TODO: input data should be deduped based on doc.path to avoid processing the same
    #  file several times
    n_docs = len(docs_metadata)
    logger.debug("Pre processing %s docs...", n_docs)
    to_convert_to_pdf = [
        (i, meta)
        for i, meta in enumerate(docs_metadata)
        if should_convert_to_pdf(meta.extension)
    ]
    # If all docs are PDFs, let's say the conversion takes about 80% of the time
    if to_convert_to_pdf:
        logger.debug("Convert %s docs to PDF...", len(to_convert_to_pdf))
        n_pdf = 0
        pdf_it = _convert_to_pdf(
            to_convert_to_pdf,
            client=gotenberg_client,
            max_concurrency=pdf_conversion_concurrency,
        )
        async for doc_i, doc_path, pdf_bytes in pdf_it:
            pdf_path = output_dir / make_pdf_filename(doc_path)
            pdf_path.write_bytes(pdf_bytes)
            docs_metadata[doc_i] = safe_copy(
                docs_metadata[doc_i], update={"pdf_path": pdf_path}
            )
            n_pdf += 1
    chunk_size = (
        1
        if n_docs < n_processes * preprocessing_batch_size
        else preprocessing_batch_size
    )
    process_doc_fn = partial(
        preprocess_doc, output_dir=output_dir, colorspace=colorspace
    )
    for report in executor.map(process_doc_fn, docs_metadata, chunksize=chunk_size):
        yield report


def preprocess_doc(
    meta: DocMetadata, output_dir: Path, colorspace: Colorspace
) -> ProcessingReport:
    try:
        if meta.extension == PDF_EXT:  # Original pdf
            processing_fn = partial(
                process_pdf, pdf_path=meta.path, colorspace=colorspace
            )
        elif meta.pdf_path is not None:  # Converted to PDF
            processing_fn = partial(
                process_pdf, pdf_path=meta.pdf_path, colorspace=colorspace
            )
        elif meta.extension in PIL_SUPPORTED_EXTENSIONS:
            processing_fn = partial(process_image, image_path=meta.path)
        else:
            logger.info("file type ending with %s not supported.", meta.extension)
            raise UnsupportedDocExtension(meta.extension, SUPPORTED_DOC_EXTS_LIST)
        pages = processing_fn(output_dir=output_dir)
    except REPORTED_ERRORS as e:
        logger.exception("error while processing %s", meta)
        report = ProcessingReport(
            doc_path=meta.path,
            pdf_path=meta.pdf_path,
            error=Error.from_exception(e),
        )
        return report
    report = ProcessingReport(doc_path=meta.path, pdf_path=meta.pdf_path, pages=pages)
    return report


@lru_cache(maxsize=1000)
def hash_filepath(filepath: Path, size: int | None = None) -> str:
    hashed = hashlib.md5(str(filepath).encode()).hexdigest()
    return hashed[:size]


def make_page_filename(parent_doc: Path, page: int) -> str:
    parent_hash = hash_filepath(parent_doc, size=12)
    filename_without_ext, ext = os.path.splitext(parent_doc.name)
    if ext:
        ext = ext[1:]
    prefix = f"{parent_hash}_"
    suffix = f"_{ext}_page_{page}{PNG_EXT}"
    unsafe_name = f"{prefix}{filename_without_ext}{suffix}"
    offset = len(prefix.encode()) + len(suffix.encode())
    candidate_path = parent_doc / unsafe_name
    safe_file_name = _safe_name(candidate_path, offset)
    return f"{prefix}{safe_file_name}{suffix}"


def _safe_name(path: Path, offset: int, *, hash_size: int = 12) -> str:
    max_size = os.pathconf(path.parent, "PC_NAME_MAX") - offset
    as_bytes = path.name.encode()
    if len(as_bytes) <= max_size:
        return path.name
    digest = hashlib.sha256(as_bytes).hexdigest()[:hash_size]
    keep = offset - len(digest) - 1
    return as_bytes[:keep].decode("utf-8", "ignore") + "_" + digest


def make_pdf_filename(source_path: Path) -> str:
    parent_hash = hash_filepath(source_path, size=12)
    filename_without_ext, ext = os.path.splitext(source_path.name)
    if ext:
        ext = ext[1:]
    prefix = f"{parent_hash}_"
    suffix = f"_{ext}_converted{PDF_EXT}"
    unsafe_name = f"{prefix}{filename_without_ext}{suffix}"
    offset = len(prefix.encode()) + len(suffix.encode())
    candidate_path = source_path / unsafe_name
    safe_file_name = _safe_name(candidate_path, offset)
    return safe_file_name


def process_pdf(
    pdf_path: Path,
    pdf_bytes: bytes | None = None,
    *,
    output_dir: Path,
    colorspace: Colorspace,
    force_reprocessing: bool = False,
) -> list[Path]:
    if pdf_bytes is None:
        pdf_bytes = pdf_path.read_bytes()
    mode = COLOR_LUT[colorspace]
    pages = []
    try:
        with pymupdf.open("pdf", pdf_bytes) as pdf_doc:
            if pdf_doc.is_encrypted:
                raise InvalidPDF(pdf_path, reason="PDF is encrypted")
            for page_i in range(pdf_doc.page_count):
                page_filename = make_page_filename(pdf_path, page_i)
                page_path = output_dir / page_filename
                if not force_reprocessing and is_valid_image(page_path):
                    pages.append(page_path)
                    logger.debug("valid page image found at: %s", page_path)
                    continue
                page = pdf_doc.load_page(page_i)
                pix = page.get_pixmap(colorspace=mode)
                # convert pixmap to pillow image
                # https://github.com/pymupdf/PyMuPDF/issues/322
                img = Image.frombytes(mode, (pix.w, pix.h), pix.samples)
                img.save(page_path, format=PIL_PNG)
                pages.append(page_path)
    except (EmptyFileError, FileDataError) as e:
        raise InvalidPDF(pdf_path) from e
    return pages


async def async_process_pdf(
    pdf_doc: Document,
    pdf_path: Path,
    *,
    output_dir: Path,
    colorspace: Colorspace,
    force_reprocessing: bool = False,
    skip: set[int] | None = None,
) -> list[Path]:
    mode = COLOR_LUT[colorspace]
    pages = []
    if skip is None:
        skip = set()
    try:
        if pdf_doc.is_encrypted:
            raise InvalidPDF(pdf_doc.path, reason="PDF is encrypted")
        for page_i in range(pdf_doc.page_count):
            if page_i in skip:
                logger.debug("skipping page %s as requested", page_i)
                continue
            page_filename = make_page_filename(pdf_path, page_i)
            page_path = output_dir / page_filename
            if not force_reprocessing and is_valid_image(page_path):
                pages.append(page_path)
                logger.debug("valid page image found at: %s", page_path)
                continue
            page = await asyncio.to_thread(pdf_doc.load_page, page_i)
            pix = page.get_pixmap(colorspace=mode)
            # convert pixmap to pillow image
            # https://github.com/pymupdf/PyMuPDF/issues/322
            img = await asyncio.to_thread(
                Image.frombytes, mode, (pix.w, pix.h), pix.samples
            )
            await asyncio.to_thread(img.save, page_path, format=PIL_PNG)
            pages.append(page_path)
    except (EmptyFileError, FileDataError) as e:
        raise InvalidPDF(pdf_path) from e
    return pages


async def _convert_to_pdf(
    docs: Iterable[tuple[int, DocMetadata]],
    client: GotenbergClient,
    max_concurrency: int,
) -> AsyncGenerator[tuple[int, Path, bytes], None]:
    aws = (_pdf_conversion_wrapper(doc, doc_ix, client) for doc_ix, doc in docs)
    async for res in run_with_concurrency(aws, max_concurrency):
        yield res


async def _pdf_conversion_wrapper(
    doc: DocMetadata,
    doc_ix: int,
    client: GotenbergClient,
) -> tuple[int, Path, bytes]:
    doc_bytes = doc.path.read_bytes()
    try:
        converted = await client.convert_doc_to_pdf(doc_bytes, doc.extension)
    except ClientResponseError as e:
        if e.status == 429:
            raise ProcessingTimeout(doc.path) from e
        raise
    return doc_ix, doc.path, converted


def process_image(
    image_path: Path, *, output_dir: Path, force_reprocessing: bool = False
) -> list[Path]:
    pages = []
    try:
        with image_path.open("rb") as f:
            im = Image.open(f)
            has_multiple_images = (
                hasattr(im, "tag") and ("ImageDescription" in im.tag)
            ) or (hasattr(im, "is_animated") and im.is_animated)
            if has_multiple_images:
                for frame_i in range(im.n_frames):
                    # Iterate over each frame
                    filename = make_page_filename(image_path, frame_i)
                    page_path = output_dir / filename
                    if not force_reprocessing and is_valid_image(page_path):
                        pages.append(page_path)
                        logger.debug("valid page image found at: %s", page_path)
                        continue
                    im.seek(frame_i)
                    save_rgb_image(im, page_path)
                    pages.append(page_path)
            else:
                filename = make_page_filename(image_path, 0)
                page_path = output_dir / filename
                if force_reprocessing or not is_valid_image(page_path):
                    save_rgb_image(im, page_path)
                else:
                    logger.debug("valid page image found at: %s", page_path)
                pages.append(page_path)
    except UnidentifiedImageError as e:
        raise InvalidImage(image_path) from e
    return pages


def save_rgb_image(im: Image, page_path: Path) -> None:
    if im.mode != "RGB":
        im = im.convert("RGB")
    # We convert image to RGB with no alpha (no RGBA) so transparency is not supported,
    # if it's set the save will fail
    transparency = getattr(im, "encoderinfo", dict()).get(
        "transparency", getattr(im, "info", dict()).get("transparency")
    )
    if isinstance(transparency, int):
        transparency = None
    im.save(page_path, PIL_PNG, transparency=transparency)


def should_convert_to_pdf(ext: str) -> bool:
    if ext in set(get_pil_supported_extensions()):
        return False
    convert = ext in GOTENBERG_SUPPORTED_EXTS
    return convert


def is_valid_image(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        Image.open(path, formats=(PIL_PNG,))
    except UnidentifiedImageError:
        return False
    return True
