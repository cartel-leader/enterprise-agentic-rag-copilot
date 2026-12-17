import subprocess
import sys
from pathlib import Path
from uuid import UUID

from app.services.document_ids import chunk_id, chunking_fingerprint, document_id, document_version
from app.services.ingestion import chunk_documents, load_file


def test_chunk_ids_are_stable_across_processes():
    code = """
from app.services.document_ids import *
print(chunk_id(document_id("kb/a.md"), document_version(b"vpn"),
               chunking_fingerprint("recursive", 900, 120), 0, 1))
"""

    def run():
        return subprocess.check_output(
            [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2], text=True
        ).strip()

    first = run()
    assert UUID(first).version == 5
    assert first == run()


def test_version_changes_independently_of_identity(tmp_path, offline_settings):
    path = tmp_path / "vpn.md"
    path.write_text("Use VPN")

    def read(source):
        return chunk_documents(load_file(path, source=source), settings=offline_settings)[0]

    first = read("team/vpn.md")
    assert first == read("team/vpn.md")
    copy = read("another/vpn.md")
    assert first.id != copy.id
    assert first.metadata["document_version"] == copy.metadata["document_version"]
    path.write_text("Use VPN with MFA")
    edited = read("team/vpn.md")
    assert edited.metadata["document_id"] == first.metadata["document_id"]
    assert edited.metadata["document_version"] != first.metadata["document_version"]
    assert edited.id != first.id


def test_position_and_config_are_part_of_chunk_id():
    def uid(page=0, index=0, strategy="recursive", size=900, overlap=120):
        return chunk_id(
            document_id("a.pdf"),
            document_version(b"x"),
            chunking_fingerprint(strategy, size, overlap),
            page,
            index,
        )

    assert (
        len(
            {
                uid(),
                uid(page=1),
                uid(index=1),
                uid(strategy="section"),
                uid(size=500),
                uid(overlap=0),
            }
        )
        == 6
    )


def test_logical_source_survives_temporary_filename(tmp_path):
    ids = []
    for filename in ("upload1.md", "upload2.md"):
        path = tmp_path / filename
        path.write_text("VPN")
        ids.append(load_file(path, source="kb/vpn.md")[0].metadata)
    assert ids[0] == ids[1]
