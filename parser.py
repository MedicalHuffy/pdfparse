import re
import zlib
from dataclasses import dataclass
from typing import Any

from lexer import Lexer, Token, TT


@dataclass
class PdfRef:
    """Indirect reference: n g R"""
    objnum: int
    gennum: int
    def __repr__(self): return f"{self.objnum} {self.gennum} R"
    def __hash__(self): return hash((self.objnum, self.gennum))
    def __eq__(self, other): return isinstance(other, PdfRef) and self.objnum == other.objnum and self.gennum == other.gennum


@dataclass
class PdfObject:
    """A parsed indirect object: 'n g obj ... endobj'"""
    objnum:  int
    gennum:  int
    value:   Any          # parsed PDF value (dict, list, int, str, …)
    stream:  bytes | None = None   # raw stream bytes (None if no stream)
    offset:  int = 0              # byte offset of 'n g obj' in the file

    @property
    def is_page(self) -> bool:
        return isinstance(self.value, dict) and self.value.get('Type') == 'Page'

    @property
    def is_pages(self) -> bool:
        return isinstance(self.value, dict) and self.value.get('Type') == 'Pages'

    @property
    def is_catalog(self) -> bool:
        return isinstance(self.value, dict) and self.value.get('Type') == 'Catalog'

    @property
    def type_name(self) -> str | None:
        if isinstance(self.value, dict):
            t = self.value.get('Type')
            sub = self.value.get('Subtype')
            if t and sub:
                return f"{t}/{sub}"
            return t
        return None

    def decode_stream(self) -> bytes | None:
        """Return decoded stream bytes (handles /FlateDecode)."""
        if self.stream is None:
            return None
        filters = []
        if isinstance(self.value, dict):
            f = self.value.get('Filter')
            if isinstance(f, list):
                filters = f
            elif f is not None:
                filters = [f]
        data = self.stream
        for filt in filters:
            if filt == 'FlateDecode':
                try:
                    data = zlib.decompress(data)
                except zlib.error:
                    try:
                        data = zlib.decompress(data, -15)   # raw deflate
                    except zlib.error:
                        pass   # return whatever we have
            # Add more filters here (LZWDecode, ASCII85Decode, …) as needed
        return data

    def summary(self) -> str:
        parts = [f"obj {self.objnum} {self.gennum}"]
        if isinstance(self.value, dict):
            t    = self.value.get('Type', '')
            sub  = self.value.get('Subtype', '')
            parts.append(f"type={t}" + (f"/{sub}" if sub else ""))
            if 'Width' in self.value and 'Height' in self.value:
                parts.append(f"size={self.value['Width']}x{self.value['Height']}")
            if 'BaseFont' in self.value:
                parts.append(f"font={self.value['BaseFont']}")
            if 'MediaBox' in self.value:
                mb = self.value['MediaBox']
                if isinstance(mb, list) and len(mb) == 4:
                    parts.append(f"page={mb[2]:.0f}x{mb[3]:.0f}pt")
        if self.stream is not None:
            parts.append(f"stream={len(self.stream)}B")
        return "  ".join(parts)


@dataclass
class XRefEntry:
    offset: int    # byte offset in file  (0 for free objects)
    gennum: int
    in_use: bool   # True = 'n',  False = 'f'


# ══════════════════════════════════════════════════════════════════════════════
# Parser
# ══════════════════════════════════════════════════════════════════════════════

class ParseError(Exception):
    pass


class Parser:
    """
    Recursive-descent parser that consumes tokens from the Lexer.

    Grammar (simplified):
        file        := header body xref trailer
        body        := object*
        object      := INTEGER INTEGER 'obj' value ('stream' BYTES 'endstream')? 'endobj'
        value       := dict | array | INTEGER | REAL | BOOL | NULL | NAME | STRING | HEX_STRING | ref
        dict        := '<<' (NAME value)* '>>'
        array       := '[' value* ']'
        ref         := INTEGER INTEGER 'R'
    """

    def __init__(self, data: bytes):
        self.lexer  = Lexer(data)
        self.data   = data
        self._lookahead: list[Token] = []

    # ── Token management ──────────────────────────────────────────────────────

    def _next(self) -> Token:
        if self._lookahead:
            return self._lookahead.pop(0)
        return self.lexer.next_token()

    def _peek(self, n: int = 1) -> Token:
        while len(self._lookahead) < n:
            self._lookahead.append(self.lexer.next_token())
        return self._lookahead[n - 1]

    def _expect(self, tt: TT) -> Token:
        tok = self._next()
        if tok.type != tt:
            raise ParseError(f"Expected {tt} but got {tok.type}({tok.value!r}) at offset {tok.offset}")
        return tok

    # ── Value parser ──────────────────────────────────────────────────────────

    def parse_value(self) -> Any:
        """Parse any PDF value and return a Python equivalent."""
        tok = self._peek()

        if tok.type == TT.DICT_OPEN:
            return self.parse_dict()

        if tok.type == TT.ARRAY_OPEN:
            return self.parse_array()

        if tok.type in (TT.STRING, TT.HEX_STRING):
            self._next()
            return tok.value   # bytes

        if tok.type == TT.NAME:
            self._next()
            return tok.value   # str (without the leading /)

        if tok.type == TT.BOOL:
            self._next()
            return tok.value

        if tok.type == TT.NULL:
            self._next()
            return None

        if tok.type == TT.REAL:
            self._next()
            return tok.value

        # INTEGER: might be start of "n g R" (indirect ref) or "n g obj"
        if tok.type == TT.INTEGER:
            # Peek ahead to see if this is n g R or just a number
            p2 = self._peek(2)
            p3 = self._peek(3)
            if p2.type == TT.INTEGER and p3.type == TT.KEYWORD and p3.value == 'R':
                n = self._next().value
                g = self._next().value
                self._next()   # consume 'R'
                return PdfRef(n, g)
            self._next()
            return tok.value   # plain integer

        raise ParseError(f"Unexpected token {tok.type}({tok.value!r}) at offset {tok.offset}")

    def parse_dict(self) -> dict:
        self._expect(TT.DICT_OPEN)
        d = {}
        while True:
            t = self._peek()
            if t.type == TT.DICT_CLOSE:
                self._next()
                break
            if t.type == TT.EOF:
                raise ParseError("Unterminated dictionary")
            if t.type != TT.NAME:
                raise ParseError(f"Expected NAME key in dict, got {t.type}({tok.value!r})")
            key = self._next().value
            val = self.parse_value()
            d[key] = val
        return d

    def parse_array(self) -> list:
        self._expect(TT.ARRAY_OPEN)
        items = []
        while True:
            t = self._peek()
            if t.type == TT.ARRAY_CLOSE:
                self._next()
                break
            if t.type == TT.EOF:
                raise ParseError("Unterminated array")
            items.append(self.parse_value())
        return items

    # ── Indirect object parser ────────────────────────────────────────────────

    def parse_indirect_object(self, obj_offset: int) -> PdfObject:
        """
        Parse:   n g obj  <value>  [stream <bytes> endstream]  endobj
        Cursor must be positioned just *before* the leading integer.
        """
        n = self._expect(TT.INTEGER).value
        g = self._expect(TT.INTEGER).value
        kw = self._next()
        if kw.type != TT.KEYWORD or kw.value != 'obj':
            raise ParseError(f"Expected 'obj' keyword, got {kw!r}")

        value = self.parse_value()

        stream_data = None
        t = self._peek()

        # After the value there may be a 'stream' keyword
        if t.type == TT.KEYWORD and t.value == 'stream':
            self._next()   # consume 'stream'
            # Determine length from the dictionary we just parsed
            length = 0
            if isinstance(value, dict) and 'Length' in value:
                raw_len = value['Length']
                # If it's an indirect ref we can't resolve it easily at lex time;
                # fall back to scanning for endstream
                if isinstance(raw_len, int):
                    length = raw_len
                elif isinstance(raw_len, PdfRef):
                    length = -1   # sentinel: scan mode
            else:
                length = -1

            if length >= 0:
                stream_data = self.lexer.read_stream(length)
            else:
                # Scan for endstream as a fallback
                if self.data[self.lexer.pos] in (ord('\r'), ord('\n')):
                    self.lexer.pos += 1
                if self.data[self.lexer.pos] == ord('\n'):
                    self.lexer.pos += 1
                idx = self.data.find(b'endstream', self.lexer.pos)
                if idx == -1:
                    raise ParseError("Could not find endstream")
                stream_data = self.data[self.lexer.pos:idx]
                self.lexer.pos = idx + len(b'endstream')

        # Consume endobj
        t = self._peek()
        if t.type == TT.OBJ_END:
            self._next()

        return PdfObject(
            objnum=n,
            gennum=g,
            value=value,
            stream=stream_data,
            offset=obj_offset,
        )

    # ── Cross-reference table parser ──────────────────────────────────────────

    def parse_xref_table(self) -> dict[int, XRefEntry]:
        """
        Parse a traditional xref table:
            xref
            <start> <count>
            oooooooooo ggggg n/f
            ...
        Returns {objnum: XRefEntry}.
        """
        kw = self._next()
        if kw.type != TT.KEYWORD or kw.value != 'xref':
            raise ParseError(f"Expected 'xref', got {kw!r}")
        entries: dict[int, XRefEntry] = {}
        while True:
            t = self._peek()
            if t.type != TT.INTEGER:
                break
            start = self._next().value
            count = self._next().value
            # Each entry is exactly 20 bytes: "oooooooooo ggggg n \r\n"
            # We read them as raw bytes for precision
            self.lexer.skip_whitespace()
            for i in range(count):
                raw = self.lexer.read(20)
                if len(raw) < 20:
                    break
                offset_b = raw[0:10]
                gennum_b = raw[11:16]
                flag     = raw[17:18]
                try:
                    offset = int(offset_b)
                    gen    = int(gennum_b)
                    in_use = (flag == b'n')
                    entries[start + i] = XRefEntry(offset, gen, in_use)
                except ValueError:
                    pass
        return entries

    def parse_trailer_dict(self) -> dict:
        kw = self._next()
        if kw.type != TT.KEYWORD or kw.value != 'trailer':
            raise ParseError(f"Expected 'trailer', got {kw!r}")
        return self.parse_dict()

    # ── Full file parse ───────────────────────────────────────────────────────

    def parse_file(self) -> tuple[list[PdfObject], dict[int, XRefEntry], dict, bytes]:
        """
        Parse the entire PDF.
        Returns (objects, xref_entries, trailer_dict, header_bytes).
        """
        # 1. Capture header (everything before the first indirect object)
        first_obj_re = re.search(rb'\d+\s+\d+\s+obj', self.data)
        header = self.data[:first_obj_re.start()] if first_obj_re else b'%PDF-1.4\n'

        # 2. Parse the traditional xref table (search from the end)
        xref_entries: dict[int, XRefEntry] = {}
        trailer_dict: dict = {}
        xref_start = self._find_startxref()
        if xref_start is not None:
            saved_pos = self.lexer.pos
            self.lexer.pos = xref_start
            self._lookahead.clear()
            try:
                xref_entries = self.parse_xref_table()
                trailer_dict = self.parse_trailer_dict()
            except ParseError:
                pass
            self.lexer.pos = saved_pos
            self._lookahead.clear()

        # 3. Parse all indirect objects by seeking to each offset
        #    Use xref offsets if available, else scan for "n g obj" patterns
        objects: list[PdfObject] = []
        if xref_entries:
            for objnum, entry in sorted(xref_entries.items()):
                if not entry.in_use or objnum == 0:
                    continue
                try:
                    self.lexer.pos = entry.offset
                    self._lookahead.clear()
                    obj = self.parse_indirect_object(entry.offset)
                    objects.append(obj)
                except ParseError:
                    pass
        else:
            # Fallback: scan the file for all "n g obj" markers
            for m in re.finditer(rb'(\d+)\s+(\d+)\s+obj', self.data):
                try:
                    self.lexer.pos = m.start()
                    self._lookahead.clear()
                    obj = self.parse_indirect_object(m.start())
                    objects.append(obj)
                except ParseError:
                    pass

        objects.sort(key=lambda o: o.objnum)
        return objects, xref_entries, trailer_dict, header

    def _find_startxref(self) -> int | None:
        """Scan backwards from EOF to find 'startxref' and return the xref table offset."""
        tail = self.data[-1024:]
        idx  = tail.rfind(b'startxref')
        if idx == -1:
            return None
        # Read the integer on the next line
        m = re.search(rb'startxref\s+(\d+)', tail[idx:])
        if m:
            return int(m.group(1))
        return None
