from dataclasses import dataclass
from enum import Enum, auto
from typing import Any


"""
Token types
-----------
  INTEGER   REAL   BOOL   NULL   NAME   STRING   HEX_STRING
  ARRAY_OPEN  ARRAY_CLOSE  DICT_OPEN  DICT_CLOSE
  STREAM_DATA   OBJ_START   OBJ_END   REF
  KEYWORD (catch-all for: xref, trailer, startxref, …)
"""


class TT(Enum):
    INTEGER      = auto()
    REAL         = auto()
    BOOL         = auto()
    NULL         = auto()
    NAME         = auto()
    STRING       = auto()   # literal  (...)
    HEX_STRING   = auto()   # hex      <...>
    ARRAY_OPEN   = auto()   # [
    ARRAY_CLOSE  = auto()   # ]
    DICT_OPEN    = auto()   # <<
    DICT_CLOSE   = auto()   # >>
    STREAM_DATA  = auto()   # raw bytes between stream / endstream
    REF          = auto()   # "n g R"
    OBJ_START    = auto()   # "n g obj"
    OBJ_END      = auto()   # endobj
    KEYWORD      = auto()   # xref, trailer, startxref, n, f, …
    EOF          = auto()


@dataclass
class Token:
    type:  TT
    value: Any        # Python int / float / bool / bytes / str / None
    offset: int = 0   # byte offset in the file where this token starts


WHITESPACE = b'\x00\t\n\x0c\r '
DELIMITERS = b'()<>[]{}/%'

class LexError(Exception):
    pass


class Lexer:
    """Cursor-based lexer over a bytes buffer."""

    def __init__(self, data: bytes):
        self.data   = data
        self.pos    = 0
        self.length = len(data)

    # ── Low-level navigation ──────────────────────────────────────────────────

    def peek(self, n: int = 1) -> bytes:
        return self.data[self.pos: self.pos + n]

    def read(self, n: int) -> bytes:
        chunk = self.data[self.pos: self.pos + n]
        self.pos += n
        return chunk

    def skip_whitespace(self) -> None:
        while self.pos < self.length and self.data[self.pos:self.pos+1] in [bytes([b]) for b in WHITESPACE]:
            self.pos += 1

    def skip_whitespace_and_comments(self) -> None:
        while self.pos < self.length:
            b = self.data[self.pos]
            if b in WHITESPACE:
                self.pos += 1
            elif b == ord('%'):   # comment – skip to end of line
                while self.pos < self.length and self.data[self.pos] not in (ord('\n'), ord('\r')):
                    self.pos += 1
            else:
                break

    def at_end(self) -> bool:
        return self.pos >= self.length

    # ── Read until delimiter (for keywords / numbers) ─────────────────────────

    def read_regular_chars(self) -> bytes:
        start = self.pos
        while self.pos < self.length:
            b = self.data[self.pos]
            if b in WHITESPACE or bytes([b]) in [bytes([d]) for d in DELIMITERS]:
                break
            self.pos += 1
        return self.data[start:self.pos]

    # ── Token readers ─────────────────────────────────────────────────────────

    def read_literal_string(self) -> bytes:
        """Read (...) with balanced parens and escape sequences."""
        assert self.data[self.pos] == ord('(')
        self.pos += 1
        result = bytearray()
        depth  = 1
        while self.pos < self.length and depth > 0:
            b = self.data[self.pos]
            if b == ord('\\'):
                self.pos += 1
                esc = self.data[self.pos]
                escapes = {ord('n'): b'\n', ord('r'): b'\r', ord('t'): b'\t',
                           ord('b'): b'\b', ord('f'): b'\f',
                           ord('('): b'(', ord(')'): b')', ord('\\'): b'\\'}
                if esc in escapes:
                    result += escapes[esc]
                elif esc in (ord('\n'), ord('\r')):
                    pass   # line continuation – discard
                elif ord('0') <= esc <= ord('7'):
                    # Octal escape: up to 3 digits
                    oct_str = bytes([esc])
                    for _ in range(2):
                        if self.pos + 1 < self.length and ord('0') <= self.data[self.pos+1] <= ord('7'):
                            self.pos += 1
                            oct_str += bytes([self.data[self.pos]])
                        else:
                            break
                    result += bytes([int(oct_str, 8)])
                else:
                    result += bytes([esc])
            elif b == ord('('):
                depth += 1
                result += bytes([b])
            elif b == ord(')'):
                depth -= 1
                if depth > 0:
                    result += bytes([b])
            else:
                result += bytes([b])
            self.pos += 1
        return bytes(result)

    def read_hex_string(self) -> bytes:
        """Read <hexdigits>."""
        assert self.data[self.pos] == ord('<')
        self.pos += 1
        hex_chars = bytearray()
        while self.pos < self.length and self.data[self.pos] != ord('>'):
            b = self.data[self.pos]
            if b not in WHITESPACE:
                hex_chars.append(b)
            self.pos += 1
        self.pos += 1   # skip >
        # Pad to even length
        if len(hex_chars) % 2:
            hex_chars.append(ord('0'))
        return bytes.fromhex(hex_chars.decode('ascii'))

    def read_name(self) -> str:
        """Read /Name, handling #xx hex escapes."""
        assert self.data[self.pos] == ord('/')
        self.pos += 1
        raw = bytearray()
        while self.pos < self.length:
            b = self.data[self.pos]
            if b in WHITESPACE or bytes([b]) in [bytes([d]) for d in DELIMITERS]:
                break
            if b == ord('#') and self.pos + 2 < self.length:
                hex_pair = self.data[self.pos+1:self.pos+3]
                raw.append(int(hex_pair, 16))
                self.pos += 3
            else:
                raw.append(b)
                self.pos += 1
        return raw.decode('latin-1')

    def read_stream(self, length: int) -> bytes:
        """
        Called by the parser (which already knows /Length).
        Skips the 'stream' keyword + exactly one newline, reads `length` bytes,
        then skips optional whitespace + 'endstream'.
        """
        # Skip the newline after 'stream' (may be \r\n or \n)
        if self.pos < self.length and self.data[self.pos] == ord('\r'):
            self.pos += 1
        if self.pos < self.length and self.data[self.pos] == ord('\n'):
            self.pos += 1
        raw = self.data[self.pos: self.pos + length]
        self.pos += length
        # Skip to 'endstream'
        idx = self.data.find(b'endstream', self.pos)
        if idx != -1:
            self.pos = idx + len(b'endstream')
        return raw

    # ── Main next_token ───────────────────────────────────────────────────────

    def next_token(self) -> Token:
        self.skip_whitespace_and_comments()
        if self.at_end():
            return Token(TT.EOF, None, self.pos)

        offset = self.pos
        b      = self.data[self.pos]
        peek2  = self.data[self.pos:self.pos+2]

        # Dictionary delimiters
        if peek2 == b'<<':
            self.pos += 2
            return Token(TT.DICT_OPEN, '<<', offset)
        if peek2 == b'>>':
            self.pos += 2
            return Token(TT.DICT_CLOSE, '>>', offset)

        # Array delimiters
        if b == ord('['):
            self.pos += 1
            return Token(TT.ARRAY_OPEN, '[', offset)
        if b == ord(']'):
            self.pos += 1
            return Token(TT.ARRAY_CLOSE, ']', offset)

        # Literal string
        if b == ord('('):
            return Token(TT.STRING, self.read_literal_string(), offset)

        # Hex string or dict-open already handled
        if b == ord('<'):
            return Token(TT.HEX_STRING, self.read_hex_string(), offset)

        # Name
        if b == ord('/'):
            return Token(TT.NAME, self.read_name(), offset)

        # Regular token: keyword or number
        word = self.read_regular_chars()
        return self._classify_word(word, offset)

    def _classify_word(self, word: bytes, offset: int) -> Token:
        if word == b'true':
            return Token(TT.BOOL, True, offset)
        if word == b'false':
            return Token(TT.BOOL, False, offset)
        if word == b'null':
            return Token(TT.NULL, None, offset)
        if word == b'endobj':
            return Token(TT.OBJ_END, 'endobj', offset)

        # Try integer
        try:
            return Token(TT.INTEGER, int(word), offset)
        except ValueError:
            pass
        # Try float
        try:
            return Token(TT.REAL, float(word), offset)
        except ValueError:
            pass

        return Token(TT.KEYWORD, word.decode('latin-1', errors='replace'), offset)
