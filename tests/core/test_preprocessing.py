import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest
from icij_common.test_utils import fail_if_exception
from PIL import Image

from passport_service.core.pdf_conversion import GotenbergClient
from passport_service.core.preprocessing import (
    make_page_filename,
    make_pdf_filename,
    preprocess_docs,
    save_rgb_image,
)
from passport_service.objects import DocMetadata
from tests import TEST_DATA_DIR, TEST_DIR


# TODO: add a PDF in here when PDFs are supported
async def test_preprocess_docs(
    tmpdir: Path, test_gotenberg_client: GotenbergClient
) -> None:
    # Given
    tmpdir = Path(tmpdir)
    doc_root = TEST_DATA_DIR.joinpath("passports")
    docs = [
        DocMetadata(path=doc_root / "not_a_passport.jpg", extension=".jpg"),
        DocMetadata(path=doc_root / "passport.png", extension=".png"),
        DocMetadata(path=doc_root / "passport.pdf", extension=".pdf"),
        DocMetadata(path=doc_root / "passport.docx", extension=".docx"),
    ]
    with ProcessPoolExecutor(max_workers=2) as executor:
        # When
        reports = [
            report
            async for report in preprocess_docs(
                docs,
                tmpdir,
                executor,
                preprocessing_batch_size=1,
                gotenberg_client=test_gotenberg_client,
            )
        ]
        reports = sorted(reports, key=lambda r: r.doc_path)

    # Then
    docs = sorted(docs, key=lambda d: d.path)
    assert len(reports) == len(docs)
    for doc, report in zip(docs, reports, strict=True):
        assert report.error is None
        assert report.doc_path == doc.path
        assert report.pages
        for page in report.pages:
            assert page.exists()
            with fail_if_exception(f"Failed to read valid png at {page}"):
                Image.open(page, formats=("png",))


def test_long_make_page_filename(tmpdir: Path) -> None:
    # Given
    test_dir = Path(tmpdir)
    os_lim = os.pathconf(TEST_DIR, "PC_NAME_MAX")
    just_long_enough = "a" * (os_lim - 5) + ".pdf"
    parent_doc = test_dir / just_long_enough
    parent_doc.mkdir()
    unsafe = parent_doc.parent / f"{parent_doc.stem}_page_0.png"
    # When
    with pytest.raises(OSError) as ctx:  # noqa: PT011
        unsafe.write_text("")
    assert ctx.value.strerror == "File name too long"

    short_enough = test_dir / make_page_filename(parent_doc, page=0)
    short_enough.write_text("test")


def test_long_make_pdf_filename(tmpdir: Path) -> None:
    # Given
    test_dir = Path(tmpdir)
    os_lim = os.pathconf(TEST_DIR, "PC_NAME_MAX")
    just_long_enough = "a" * (os_lim - 5) + ".docx"
    parent_doc = test_dir / just_long_enough
    parent_doc.mkdir()
    unsafe = parent_doc.parent / f"{parent_doc.stem}_converted.pdf"
    # When
    with pytest.raises(OSError) as ctx:  # noqa: PT011
        unsafe.write_text("")
    assert ctx.value.strerror == "File name too long"

    short_enough = test_dir / make_pdf_filename(parent_doc)
    short_enough.write_text("test")


def test_save_corrupted_transparency_rgb_image(tmpdir: Path) -> None:
    # Given
    output_path = Path(tmpdir) / "im.png"
    im_path = TEST_DATA_DIR / "passports" / "not_a_passport.jpg"
    corrupted = Image.open(im_path)
    corrupted.info["transparency"] = 1
    # When
    save_rgb_image(corrupted, output_path)
