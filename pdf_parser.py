"""
pdf_parser.py
=============
A from-scratch PDF lexer + recursive-descent parser.

No external dependencies.  Works on standard cross-reference table PDFs
(PDF 1.0 – 1.4 and most 1.5+ files that include a traditional xref table).

Architecture
------------
                  bytes
                    │
              ┌─────▼──────┐
              │   Lexer    │   cursor-based, reads one token at a time
              │  (offset)  │   never backtracks more than one token
              └─────┬──────┘
                    │ Token stream
              ┌─────▼──────┐
              │   Parser   │   recursive descent, builds Python objects
              └─────┬──────┘
                    │ PdfObject list  +  xref table  +  trailer dict
              ┌─────▼──────┐
              │  PdfFile   │   high-level facade
              └────────────┘

Token types
-----------
  INTEGER   REAL   BOOL   NULL   NAME   STRING   HEX_STRING
  ARRAY_OPEN  ARRAY_CLOSE  DICT_OPEN  DICT_CLOSE
  STREAM_DATA   OBJ_START   OBJ_END   REF
  KEYWORD (catch-all for: xref, trailer, startxref, …)
"""

import argparse
import os
import pydoc
import shlex
import shutil
import subprocess
import sys
import zlib
from typing import Any

from lexer import TT
from parser import ParseError, Parser, PdfObject, PdfRef


def _format_content_operand(value: Any) -> str:
    """Render a parsed content-stream operand compactly and without losing bytes."""
    if isinstance(value, PdfRef):
        return str(value)
    if isinstance(value, bytes):
        # PDF text strings are often font-encoded rather than Unicode. Keep
        # printable bytes readable and escape everything else unambiguously.
        pieces = []
        for b in value:
            if b == 0x28:
                pieces.append(r'\(')
            elif b == 0x29:
                pieces.append(r'\)')
            elif b == 0x5C:
                pieces.append(r'\\')
            elif b == 0x0A:
                pieces.append(r'\n')
            elif b == 0x0D:
                pieces.append(r'\r')
            elif b == 0x09:
                pieces.append(r'\t')
            elif 0x20 <= b <= 0x7E:
                pieces.append(chr(b))
            else:
                pieces.append(f'\\{b:03o}')
        return '(' + ''.join(pieces) + ')'
    if isinstance(value, str):
        return '/' + value
    if isinstance(value, list):
        return '[' + ' '.join(_format_content_operand(v) for v in value) + ']'
    if isinstance(value, dict):
        inner = ' '.join(f'/{k} {_format_content_operand(v)}' for k, v in value.items())
        return '<< ' + inner + ' >>'
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'true' if value else 'false'
    return str(value)


def format_content_stream(data: bytes, *, max_line_width: int = 110) -> str:
    """Format a decoded PDF page-content stream as one operator per line.

    Operands remain attached to their operator, arrays (including TJ arrays)
    are kept together, and the order of all instructions is preserved. This is
    a readability formatter, not a semantic text extractor or full validator.
    """
    parser = Parser(data)
    lines: list[str] = []
    operands: list[str] = []
    text_depth = 0

    def emit(operator: str) -> None:
        nonlocal operands, text_depth
        # ET closes the current text object, so align it with its BT.
        if operator == 'ET':
            text_depth = max(0, text_depth - 1)
        prefix = '    ' * max(text_depth, 0)
        body = ' '.join(operands + [operator])
        # Wrap long operand lists without splitting individual strings/arrays.
        if len(prefix) + len(body) <= max_line_width:
            lines.append(prefix + body)
        else:
            current = prefix
            for part in operands:
                if len(current) > len(prefix) and len(current) + len(part) + 1 > max_line_width:
                    lines.append(current)
                    current = prefix + '    ' + part
                else:
                    current += ('' if current == prefix else ' ') + part
            if current == prefix:
                current += operator
            else:
                current += ' ' + operator
            lines.append(current)
        operands = []
        if operator == 'BT':
            text_depth += 1

    try:
        while True:
            tok = parser._peek()
            if tok.type == TT.EOF:
                break
            if tok.type == TT.KEYWORD:
                operator = parser._next().value
                # Inline images have a separate mini-language and raw binary
                # payload. Don't misrepresent the payload as ordinary operands.
                if operator == 'BI':
                    if operands:
                        lines.append(' '.join(operands))
                        operands = []
                    lines.append('BI  % inline image data (formatter stops at inline image)')
                    break
                emit(str(operator))
            else:
                value = parser.parse_value()
                operands.append(_format_content_operand(value))
    except (ParseError, ValueError, IndexError) as exc:
        if operands:
            lines.append(' '.join(operands) + '  % incomplete operands')
        lines.append(f'% Formatter stopped: {exc}')

    if operands:
        lines.append(' '.join(operands) + '  % trailing operands (no operator)')
    return '\n'.join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# PdfFile  –  high-level facade
# ══════════════════════════════════════════════════════════════════════════════

class PdfFile:
    """
    Load and inspect a PDF at the raw-object level.

        pdf = PdfFile("doc.pdf")
        pdf.print_objects()
        subset = pdf.select([3, 5, 7])
        pdf.write_subset(subset, "out.pdf")
    """

    def __init__(self, path: str):
        self.path = path
        with open(path, 'rb') as f:
            self.data = f.read()
        parser = Parser(self.data)
        self.objects, self.xref, self.trailer, self.header = parser.parse_file()
        self._by_num: dict[int, PdfObject] = {o.objnum: o for o in self.objects}
        self.object_stream_errors: list[str] = []
        self._compressed_from: dict[int, int] = {}
        self._expand_object_streams()

    # ── Querying ──────────────────────────────────────────────────────────────

    def _expand_object_streams(self) -> None:
        """Extract compressed indirect objects from every /Type /ObjStm.

        An object stream's decoded data consists of:
          * /N pairs of integers: (object number, offset)
          * /First bytes of index data, followed by the embedded objects

        The offsets are relative to the first byte after the index. Objects
        stored in an object stream always have generation number zero.
        """
        containers = [
            obj for obj in self.objects
            if isinstance(obj.value, dict)
            and obj.value.get("Type") == "ObjStm"
            and obj.stream is not None
        ]

        extracted: list[PdfObject] = []

        for container in containers:
            label = f"object stream {container.objnum}"
            try:
                n = container.value.get("N")
                first = container.value.get("First")

                if not isinstance(n, int) or isinstance(n, bool) or n < 0:
                    raise ParseError(f"{label}: /N must be a nonnegative integer")
                if not isinstance(first, int) or isinstance(first, bool) or first < 0:
                    raise ParseError(f"{label}: /First must be a nonnegative integer")

                decoded = container.decode_stream()
                if decoded is None:
                    raise ParseError(f"{label}: stream could not be decoded")
                if first > len(decoded):
                    raise ParseError(f"{label}: /First exceeds decoded stream length")

                # Parse the object-number/relative-offset index.
                index_parser = Parser(decoded[:first])
                entries: list[tuple[int, int]] = []

                for _ in range(n):
                    objnum_tok = index_parser._expect(TT.INTEGER)
                    offset_tok = index_parser._expect(TT.INTEGER)
                    objnum = objnum_tok.value
                    relative_offset = offset_tok.value

                    if objnum < 0 or relative_offset < 0:
                        raise ParseError(f"{label}: negative object number or offset")
                    entries.append((objnum, relative_offset))

                body = decoded[first:]

                # Validate offsets before slicing. The index is expected to
                # list objects in the same order as their offsets in the body.
                offsets = [offset for _, offset in entries]
                if offsets != sorted(offsets):
                    raise ParseError(f"{label}: embedded-object offsets are not ordered")
                if any(offset > len(body) for offset in offsets):
                    raise ParseError(f"{label}: embedded-object offset is out of range")

                for i, (objnum, relative_offset) in enumerate(entries):
                    end = offsets[i + 1] if i + 1 < n else len(body)
                    if end < relative_offset:
                        raise ParseError(f"{label}: invalid object boundary")

                    # Compressed objects are ordinary PDF values, not complete
                    # indirect objects: there is no "n g obj" or "endobj".
                    value_parser = Parser(body[relative_offset:end])
                    value = value_parser.parse_value()

                    # Do not replace a directly stored object with a compressed
                    # duplicate. A valid xref table/stream determines which
                    # representation is active; this parser currently uses
                    # its existing physical-object index as the baseline.
                    if objnum in self._by_num:
                        continue

                    extracted.append(PdfObject(
                        objnum=objnum,
                        gennum=0,
                        value=value,
                        stream=None,
                        # The embedded object has no physical file offset.
                        # Keep the containing stream's offset as provenance.
                        offset=container.offset,
                    ))
                    self._compressed_from[objnum] = container.objnum

            except (ParseError, ValueError, IndexError, zlib.error) as exc:
                self.object_stream_errors.append(f"{label}: {exc}")

        if extracted:
            self.objects.extend(extracted)
            self.objects.sort(key=lambda obj: (obj.objnum, obj.gennum))
            self._by_num.update({obj.objnum: obj for obj in extracted})

    def get(self, objnum: int) -> PdfObject | None:
        return self._by_num.get(objnum)

    def resolve(self, value: Any) -> Any:
        """Follow a PdfRef and return its PdfObject's value."""
        if isinstance(value, PdfRef):
            obj = self._by_num.get(value.objnum)
            return obj.value if obj else None
        return value

    def pages(self) -> list[PdfObject]:
        return [o for o in self.objects if o.is_page]

    def fonts(self) -> list[PdfObject]:
        return [o for o in self.objects
                if isinstance(o.value, dict) and o.value.get('Type') == 'Font']

    def images(self) -> list[PdfObject]:
        return [o for o in self.objects
                if isinstance(o.value, dict)
                and o.value.get('Type') == 'XObject'
                and o.value.get('Subtype') == 'Image']

    # ── Display ───────────────────────────────────────────────────────────────

    def print_objects(self, verbose: bool = False) -> None:
        print(f"\n{'─'*70}")
        print(f"  PDF: {self.path}")
        print(f"  {len(self.objects)} indirect objects  |  {len(self.pages())} pages")
        print(f"{'─'*70}")
        print(f"  {'#':>3}  {'ObjNum':>6}  {'Type':<28}  {'Detail'}")
        print(f"  {'─'*3}  {'─'*6}  {'─'*28}  {'─'*30}")
        for i, obj in enumerate(self.objects, 1):
            print(f"  {i:>3}  {obj.objnum:>6}  {(obj.type_name or 'scalar'):<28}  {_short_detail(obj)}")
        print()

    def show_content_stream(self, objnum: int) -> None:
        """Decode and pretty-print a page content stream."""
        obj = self._by_num.get(objnum)
        if obj is None:
            print(f"Object {objnum} not found.")
            return
        if obj.stream is None:
            print(f"Object {objnum} has no stream.")
            return
        decoded = obj.decode_stream()
        if decoded is None:
            print(f"Object {objnum}: stream could not be decoded.")
            return
        heading = f"Object {objnum} formatted content stream ({len(decoded)} decoded bytes)"
        display = f"{heading}\n{'─' * len(heading)}\n\n{format_content_stream(decoded)}\n"
        self._page_text(display)

    @staticmethod
    def _page_text(text: str) -> None:
        """Display long output in the user's terminal pager (normally less)."""
        pager = os.environ.get("PAGER", "less")
        command = shlex.split(pager)

        # Prefer a real pager so the user gets less-style navigation and search.
        if command and shutil.which(command[0]):
            try:
                subprocess.run(command, input=text, text=True, check=False)
                return
            except (OSError, subprocess.SubprocessError):
                pass

        # pydoc supplies a basic terminal pager when no external pager is available.
        pydoc.pager(text)

    def _references_in(self, value: Any, path: str = ""):
        """Yield (reference, path) pairs found recursively in a PDF value."""
        if isinstance(value, PdfRef):
            yield value, path or "<value>"
        elif isinstance(value, dict):
            for key, child in value.items():
                child_path = f"{path}/{key}" if path else f"/{key}"
                yield from self._references_in(child, child_path)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                yield from self._references_in(child, f"{path}[{index}]")

    def _pretty_value(self, value: Any, indent: int = 0) -> str:
        """Render complete dictionaries and arrays without item-count truncation."""
        pad = " " * indent
        child_pad = " " * (indent + 2)
        if isinstance(value, PdfRef):
            return str(value)
        if isinstance(value, dict):
            if not value:
                return "<< >>"
            lines = ["<<"]
            for key, child in value.items():
                rendered = self._pretty_value(child, indent + 2)
                lines.append(f"{child_pad}/{key} {rendered}")
            lines.append(f"{pad}>>")
            return "\n".join(lines)
        if isinstance(value, list):
            if not value:
                return "[]"
            lines = ["["]
            for child in value:
                lines.append(f"{child_pad}{self._pretty_value(child, indent + 2)}")
            lines.append(f"{pad}]")
            return "\n".join(lines)
        if isinstance(value, bytes):
            return "<" + value.hex() + ">"
        if isinstance(value, str):
            return "/" + value
        return repr(value)

    def _objects_reachable_from_page(self, page: PdfObject) -> set[int]:
        """Find objects used by a page, including inherited page-tree resources."""
        reachable: set[int] = set()
        visited: set[tuple[int, int, bool]] = set()

        def visit_value(value: Any):
            if isinstance(value, PdfRef):
                visit_object(value.objnum, inherited_parent=False)
            elif isinstance(value, dict):
                for child in value.values():
                    visit_value(child)
            elif isinstance(value, list):
                for child in value:
                    visit_value(child)

        def visit_object(number: int, inherited_parent: bool = False):
            obj = self._by_num.get(number)
            if obj is None:
                return
            state = (obj.objnum, obj.gennum, inherited_parent)
            if state in visited:
                return
            visited.add(state)
            reachable.add(obj.objnum)
            if not isinstance(obj.value, dict):
                visit_value(obj.value)
                return
            for key, child in obj.value.items():
                if inherited_parent and key in ("Kids", "Parent"):
                    continue
                if key == "Parent" and isinstance(child, PdfRef):
                    # Page-tree ancestors can supply inherited resources and boxes.
                    visit_object(child.objnum, inherited_parent=True)
                else:
                    visit_value(child)

        visit_object(page.objnum)
        reachable.discard(page.objnum)
        return reachable

    def inspect(self, objnum: int) -> None:
        """Print a complete object plus its incoming references and page usage."""
        obj = self._by_num.get(objnum)
        if obj is None:
            print(f"Object {objnum} not found.")
            return

        print(f"\n── Object {obj.objnum} (gen {obj.gennum}) at offset {obj.offset} ──")
        print(f"  Type   : {obj.type_name}")
        if objnum in getattr(self, "_compressed_from", {}):
            print(f"  Stored : compressed inside object stream {self._compressed_from[objnum]}")
        print("  Value  :")
        print(self._pretty_value(obj.value, indent=4))

        if obj.stream is not None:
            print(f"\n  Stream : {len(obj.stream)} raw bytes")
            decoded = obj.decode_stream()
            if decoded is not None and decoded != obj.stream:
                print(f"  Decoded: {len(decoded)} bytes")
                preview = decoded[:200].replace(b'\n', b' ')
                print(f"  Preview (first 200 bytes): {preview!r}")

        # Direct incoming references: identify the source object and exact path.
        incoming = []
        for source in self.objects:
            for ref, path in self._references_in(source.value):
                if ref.objnum == obj.objnum and ref.gennum == obj.gennum:
                    incoming.append((source, path))

        print("\n  Referenced by:")
        if incoming:
            for source, path in incoming:
                description = source.type_name or "scalar"
                print(f"    object {source.objnum} ({description}) at {path}")
        else:
            print("    <no direct references found>")

        # Trace indirect references outward from each page. This also follows
        # inherited /Resources entries through /Parent, without traversing /Kids.
        using_pages = []
        for page in self.pages():
            if obj.objnum in self._objects_reachable_from_page(page):
                using_pages.append(page.objnum)

        if using_pages:
            print("\n  Page objects that use/reach this object:")
            for page_objnum in using_pages:
                print(f"    page object {page_objnum}")
        elif obj.is_page:
            print("\n  This object is itself a page object.")
        else:
            print("\n  Pages that use/reach this object: <none found>")
        print()

    # ── Selection & reconstruction ────────────────────────────────────────────

    def select(self, display_indices: list[int]) -> list[PdfObject]:
        """
        Given a list of 1-based display indices (as shown by print_objects),
        return the corresponding PdfObject list.
        """
        selected = []
        for idx in display_indices:
            if 1 <= idx <= len(self.objects):
                selected.append(self.objects[idx - 1])
        return selected

    def write_subset(self, objects: list[PdfObject], out_path: str) -> None:
        """
        Serialise the given objects into a valid PDF with a fresh xref table.

        The objects are written verbatim (streams re-encoded as-is).
        A minimal Catalog and Pages tree are prepended so the file is valid.
        Pages in the selection are wired into the Pages tree; all other objects
        are included as orphaned indirect objects (still in the xref table).
        """
        # Assign new object numbers
        # 1 = Catalog, 2 = Pages, 3+ = selected objects
        pages = [o for o in objects if o.is_page]
        others = [o for o in objects if not o.is_page and not o.is_pages and not o.is_catalog]

        out = bytearray()
        offsets: dict[int, int] = {}   # new_objnum -> byte offset

        # ── Header ──────────────────────────────────────────────────────────
        out += b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n'   # header + binary comment

        # ── Write selected objects (3-based) ---------------------------------
        # Map original objnum -> new objnum
        remap: dict[int, int] = {}
        new_num = 3

        all_objs_ordered = pages + others
        for obj in all_objs_ordered:
            remap[obj.objnum] = new_num
            new_num += 1

        def remap_value(val):
            """Recursively remap PdfRef object numbers."""
            if isinstance(val, PdfRef):
                new = remap.get(val.objnum)
                if new is not None:
                    return PdfRef(new, val.gennum)
                return val   # keep original if not in subset
            if isinstance(val, dict):
                return {k: remap_value(v) for k, v in val.items()}
            if isinstance(val, list):
                return [remap_value(v) for v in val]
            return val

        def serialise_value(val) -> bytes:
            if val is None:
                return b'null'
            if isinstance(val, bool):
                return b'true' if val else b'false'
            if isinstance(val, int):
                return str(val).encode()
            if isinstance(val, float):
                return f"{val:g}".encode()
            if isinstance(val, str):
                return ('/' + val).encode()
            if isinstance(val, bytes):
                # Write as hex string
                return b'<' + val.hex().encode() + b'>'
            if isinstance(val, PdfRef):
                return f"{val.objnum} {val.gennum} R".encode()
            if isinstance(val, dict):
                inner = b''
                for k, v in val.items():
                    inner += b'/' + k.encode() + b' ' + serialise_value(v) + b'\n'
                return b'<<\n' + inner + b'>>'
            if isinstance(val, list):
                return b'[' + b' '.join(serialise_value(v) for v in val) + b']'
            return str(val).encode()

        def write_obj(buf: bytearray, num: int, gen: int, value, stream: bytes | None) -> int:
            offset = len(buf)
            header_line = f"{num} {gen} obj\n".encode()
            body = serialise_value(value) + b'\n'
            buf += header_line + body
            if stream is not None:
                # Update /Length
                if isinstance(value, dict):
                    value = dict(value)
                    value['Length'] = len(stream)
                    body = serialise_value(value) + b'\n'
                    buf[-len(body):] = b''   # rewind
                    buf += header_line
                    buf[-len(header_line):] = b''
                    # rewrite completely
                    buf[offset:] = header_line + serialise_value(value) + b'\nstream\n' + stream + b'\nendstream\n'
                else:
                    buf += b'stream\n' + stream + b'\nendstream\n'
            buf += b'endobj\n\n'
            return offset

        # ── Write selected objects ───────────────────────────────────────────
        for obj in all_objs_ordered:
            n = remap[obj.objnum]
            remapped_val = remap_value(obj.value)
            offsets[n] = write_obj(out, n, obj.gennum, remapped_val, obj.stream)

        # ── Pages tree ───────────────────────────────────────────────────────
        page_refs = [PdfRef(remap[p.objnum], p.gennum) for p in pages]
        pages_dict = {
            'Type':  'Pages',
            'Kids':  page_refs,
            'Count': len(pages),
        }
        pages_offset = len(out)
        offsets[2] = pages_offset
        out += b'2 0 obj\n' + serialise_value(pages_dict) + b'\nendobj\n\n'

        # ── Patch /Parent into each page ─────────────────────────────────────
        # We need to rewrite each page to include /Parent 2 0 R.
        # Simplest approach: reserialise from scratch (we already have offsets).
        # Instead we just regenerate the pages above with /Parent included.
        # Actually let's redo pages properly:
        out2 = bytearray()
        out2 += b'%PDF-1.4\n%\xe2\xe3\xcf\xd3\n'
        offsets2: dict[int, int] = {}

        for obj in all_objs_ordered:
            n = remap[obj.objnum]
            val = remap_value(obj.value)
            if isinstance(val, dict) and val.get('Type') == 'Page':
                val = dict(val)
                val['Parent'] = PdfRef(2, 0)
            offsets2[n] = len(out2)
            write_obj(out2, n, obj.gennum, val, obj.stream)

        # Pages node
        offsets2[2] = len(out2)
        out2 += b'2 0 obj\n' + serialise_value({
            'Type':  'Pages',
            'Kids':  page_refs,
            'Count': len(pages),
        }) + b'\nendobj\n\n'

        # Catalog (always obj 1)
        catalog = {'Type': 'Catalog', 'Pages': PdfRef(2, 0)}
        offsets2[1] = len(out2)
        out2 += b'1 0 obj\n' + serialise_value(catalog) + b'\nendobj\n\n'

        # ── xref table ───────────────────────────────────────────────────────
        xref_offset = len(out2)
        all_nums = sorted(offsets2.keys())
        # Build contiguous xref sections
        # Object 0 is always the free head
        obj_nums = [0] + all_nums
        out2 += b'xref\n'
        out2 += f'0 {max(obj_nums) + 1}\n'.encode()
        # Write entry 0 (free head)
        out2 += b'0000000000 65535 f \r\n'
        prev = 0
        for num in sorted(all_nums):
            # Fill gaps with free entries
            for gap in range(prev + 1, num):
                out2 += b'0000000000 65535 f \r\n'
            out2 += f'{offsets2[num]:010d} 00000 n \r\n'.encode()
            prev = num

        # ── trailer ──────────────────────────────────────────────────────────
        size = max(obj_nums) + 1
        out2 += (
            b'trailer\n'
            + serialise_value({'Size': size, 'Root': PdfRef(1, 0)})
            + b'\nstartxref\n'
            + str(xref_offset).encode()
            + b'\n%%EOF\n'
        )

        with open(out_path, 'wb') as f:
            f.write(out2)

        print(f"\n  Written -> {out_path}")
        print(f"  {len(pages)} page(s)  |  {len(all_objs_ordered)} objects  |  {len(out2)} bytes")


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def _repr_value(v: Any, depth: int = 0) -> str:
    if isinstance(v, PdfRef):
        return str(v)
    if isinstance(v, dict):
        if depth > 1:
            return f"<dict {len(v)} keys>"
        inner = ', '.join(f"/{k}: {_repr_value(vv, depth+1)}" for k, vv in list(v.items())[:6])
        return '<< ' + inner + (' …' if len(v) > 6 else '') + ' >>'
    if isinstance(v, list):
        return '[' + ' '.join(_repr_value(i, depth+1) for i in v[:6]) + (']' if len(v) <= 6 else ' …]')
    if isinstance(v, bytes):
        return f"<{len(v)}B>"
    return repr(v)


def _short_detail(obj: PdfObject) -> str:
    if isinstance(obj.value, dict):
        d = obj.value
        parts = []
        if 'BaseFont' in d:  parts.append(str(d['BaseFont']))
        if 'Width' in d and 'Height' in d:
            parts.append(f"{d['Width']}x{d['Height']}px")
        if 'MediaBox' in d:
            mb = d['MediaBox']
            if isinstance(mb, list) and len(mb) == 4:
                parts.append(f"{float(mb[2]):.0f}x{float(mb[3]):.0f}pt")
        if obj.stream:
            parts.append(f"stream {len(obj.stream)}B")
        return '  '.join(parts)
    if obj.stream:
        return f"stream {len(obj.stream)}B"
    return _repr_value(obj.value)[:50]


def _parse_indices(raw: str, max_idx: int) -> list[int]:
    out: set[int] = set()
    for tok in raw.replace(';', ',').split(','):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok == 'all':
            return list(range(1, max_idx + 1))
        if '-' in tok:
            a, b = tok.split('-', 1)
            try:
                out.update(range(int(a), int(b) + 1))
            except ValueError:
                print(f"  Warning: skipping '{tok}'")
        else:
            try:
                out.add(int(tok))
            except ValueError:
                print(f"  Warning: skipping '{tok}'")
    return sorted(i for i in out if 1 <= i <= max_idx)


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

MENU = """
+--------------------------------------------+
|         PDF Raw Object Inspector           |
+--------------------------------------------+
| l   list all objects                       |
| i N inspect object number N                |
| d N decode & format content stream N       |
| s   select objects & write subset PDF      |
| q   quit                                   |
+--------------------------------------------+"""


def run_interactive(path: str, out: str) -> None:
    print(f"\nLoading {path} …")
    pdf = PdfFile(path)
    pdf.print_objects()

    while True:
        print(MENU)
        raw = input("Choice: ").strip().lower()

        if raw == 'q':
            break
        elif raw == 'l':
            pdf.print_objects()
        elif raw.startswith('i '):
            try:
                pdf.inspect(int(raw[2:]))
            except ValueError:
                print("Usage: i <objnum>")
        elif raw.startswith('d '):
            try:
                n   = int(raw[2:])
                obj = pdf.get(n)
                if obj is None:
                    print(f"Object {n} not found.")
                elif obj.stream is None:
                    print(f"Object {n} has no stream.")
                else:
                    pdf.show_content_stream(n)
            except ValueError:
                print("Usage: d <objnum>")
        elif raw == 's':
            print("\nEnter display indices (1-based), ranges, or 'all':")
            print("  Example: 3,5-8,11")
            sel_raw  = input("Selection: ").strip()
            indices  = _parse_indices(sel_raw, len(pdf.objects))
            if not indices:
                print("Nothing selected.")
                continue
            selected = pdf.select(indices)
            print(f"\n{len(selected)} objects selected:")
            for o in selected:
                print(f"  [{o.objnum}] {o.summary()}")
            if input(f"\nWrite to '{out}'? [y/N] ").strip().lower() == 'y':
                pdf.write_subset(selected, out)
        else:
            print("Unknown command.")


def main() -> None:
    ap = argparse.ArgumentParser(description="PDF raw object inspector and subset builder.")
    ap.add_argument('input',            help="Source PDF")
    ap.add_argument('output', nargs='?', help="Output PDF (default: <input>_subset.pdf)")
    ap.add_argument('--list',           action='store_true', help="List objects and exit")
    ap.add_argument('--inspect', metavar='N', type=int,      help="Inspect object N and exit")
    ap.add_argument('--select', metavar='INDICES',           help="Non-interactive subset selection")
    args = ap.parse_args()

    if not os.path.isfile(args.input):
        sys.exit(f"File not found: {args.input}")

    out = args.output or (os.path.splitext(args.input)[0] + '_subset.pdf')

    if args.list:
        PdfFile(args.input).print_objects()
        return
    if args.inspect:
        PdfFile(args.input).inspect(args.inspect)
        return
    if args.select:
        pdf     = PdfFile(args.input)
        indices = _parse_indices(args.select, len(pdf.objects))
        pdf.write_subset(pdf.select(indices), out)
        return

    run_interactive(args.input, out)


if __name__ == '__main__':
    main()
