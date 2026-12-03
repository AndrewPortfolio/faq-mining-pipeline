# Streams messages out of a Gmail Takeout mbox, one line at a time
# ~98% of the file is attachments, so text parts are kept and everything else is only measured

# ruff: noqa: F401
# ^ scaffold only: stops `ruff check --fix` deleting imports you haven't used yet. Delete both lines when you're done

import base64
import binascii
import quopri
import re
from collections.abc import Iterator
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from typing import Self

# The line that starts every message (digits = Gmail thread ID)
ENVELOPE_RE = re.compile(rb"^From \d+@xxx ")


# Part decoding


def decode_part(raw: bytes, encoding: str | None, charset: str | None) -> str:
    encoding = encoding.strip().lower() if encoding else ""
    decoded = ""
    try: 
        if encoding == 'base64':
            raw = raw.strip()
            decoded = base64.b64decode(raw)
        elif encoding == 'quoted-printable':
            decoded = quopri.decodestring(encoding)
            decoded = "".join(char for char in decoded if char.isalnum())
    except (binascii.Error, LookupError, UnicodeDecodeError): 
        if binascii.Error:
            return ""
        if LookupError:
            



    return decoded

# Headers


def _parse_headers(raw: bytes) -> EmailMessage:
    # policy.default decodes headers like =?utf-8?q?caf=C3=A9?=; without it they stay encoded
    return BytesParser(policy=policy.default).parsebytes(raw)


def _ct_params(value: str) -> tuple[str, dict[str, str]]:
    raise NotImplementedError  # Yours: see _ct_params in refactor_plan.md


# Streaming reader


class MessageBuilder:
    # One message, built up while its lines stream past

    def __init__(self, offset: int) -> None:
        raise NotImplementedError  # Yours: see __init__ in refactor_plan.md

    def _flush_part(self) -> None:
        raise NotImplementedError  # Yours: see _flush_part in refactor_plan.md

    def _apply_part_headers(self, msg: EmailMessage) -> None:
        raise NotImplementedError  # Yours: see _apply_part_headers in refactor_plan.md

    def _is_boundary(self, line: bytes) -> bool:
        raise NotImplementedError  # Yours: see _is_boundary in refactor_plan.md

    def feed(self, line: bytes) -> None:
        raise NotImplementedError  # Yours: see feed in refactor_plan.md

    def finish(self) -> Self:
        raise NotImplementedError  # Yours: see finish in refactor_plan.md


def iter_messages(path: str, start_offset: int = 0) -> Iterator[MessageBuilder]:
    raise NotImplementedError  # Yours: see iter_messages in refactor_plan.md
