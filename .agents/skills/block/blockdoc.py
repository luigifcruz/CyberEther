#!/usr/bin/env python3
"""Extract, check, and embed CyberEther block documentation.

    python3 .agents/skills/block/blockdoc.py extract <block.hh> [out.md]
    python3 .agents/skills/block/blockdoc.py check <block.hh | doc.md> [--model out.py]
    python3 .agents/skills/block/blockdoc.py embed <block.hh> <doc.md> [--summary "<text>"]
    python3 .agents/skills/block/blockdoc.py compare <block.hh> [doc.md] [--against <git-ref>]

`compare` lists terms from the committed doc (git HEAD by default) that the new
doc (doc.md, or the header itself when no doc.md is given) no longer mentions.

`check` exits with status 1 when any rule fails. `--model` also writes the
Under the Hood Python model to a file so it can be run.
"""

import ast
import io
import os
import re
import subprocess
import sys
import textwrap
import tokenize

SECTION_RANK = {
    "Ports": 0, "Settings": 1, "Readouts": 2, "Recipes": 3, "Troubleshooting": 4,
    "Controls": 5, "Setup": 5, "Reference": 5, "Under the Hood": 6, "See Also": 7,
}
SECTIONS = list(SECTION_RANK)
TABLE_HEADERS = {
    "Ports": [["Port", "Type", "Shape"]],
    "Settings": [["Setting", "Default", "Range", "Effect"]],
    "Readouts": [["Readout", "Shows"]],
    "Recipes": [["Goal", "Settings", "Input", "Output"], ["Goal", "Settings", "Output"]],
    "Troubleshooting": [["Symptom", "Cause", "Fix"]],
    "Controls": [["Action", "Input"]],
    "Setup": [["Platform", "Requirement"]],
    "Reference": [["Entry", "Meaning"]],
}
DEVICE_CLAIM = r"\b(runs|computes|draws) on (the )?(CPU|CUDA|GPU|Metal|Vulkan|WebGPU)\b"
FORMULA = r"\s[=*+^/-]\s"
LEGACY = {"Arguments", "Useful For", "Examples", "Implementation", "Behavior", "Interaction"}

SUMMARY_TARGET_WORDS = 7
SUMMARY_TARGET_CHARS = 40
SUMMARY_WORDS = 12
SUMMARY_CHARS = 70
INTRO_SENTENCE_WORDS = 25
BULLETS = (2, 4)
LEAD_WORDS = 8
BULLET_SENTENCE_WORDS = 18
RECIPE_ROWS = (3, 5)
TROUBLESHOOTING_ROWS = 5
HOOD_SENTENCES = 3
HOOD_SENTENCE_WORDS = 25
MODEL_LINES = 12
MODEL_LOOP_LINES = 14
MODEL_TOTAL_LINES = 32
MODEL_FUNCTION_LINES = 6
MODEL_MANY_MODES = 3
MODEL_LINE_CHARS = 85
SEE_ALSO_WORDS = 10
CELL_SENTENCES = 3
CELL_WARN_CHARS = 60
TYPE_NAMES = {"F16", "CF16", "F32", "CF32", "F64", "CF64", "I8", "U8", "I16", "U16", "I32", "U32", "I64", "U64",
              "CI8", "CU8", "CI16", "CU16", "CI32", "CU32", "CI64", "CU64"}
TABLE_SECTIONS = {"Ports", "Settings", "Readouts", "Recipes", "Troubleshooting", "Controls", "Setup"}


class BlockDocError(Exception):
    pass


def literals(header):
    start = header.find("JST_BLOCK_DESCRIPTION(")
    if start < 0:
        raise BlockDocError("no JST_BLOCK_DESCRIPTION in this file")
    end = header.find("\n    );", start)
    if end < 0:
        raise BlockDocError("JST_BLOCK_DESCRIPTION is not closed with '    );' on its own line")
    spans = [(m.start() + start, m.end() + start, m.group(0))
             for m in re.finditer(r'"(?:[^"\\]|\\.)*"', header[start:end])]
    if len(spans) < 3:
        raise BlockDocError("JST_BLOCK_DESCRIPTION needs a name, a summary, and markdown")
    return start, end, spans


def extract(header):
    _, _, spans = literals(header)
    parts = [ast.literal_eval(s) for _, _, s in spans]
    name = parts[0]
    summary = parts[1]
    markdown = "".join(parts[2:])
    return name, summary, markdown


def to_literals(markdown):
    lines = markdown.rstrip("\n").split("\n")
    out = []
    fenced = False
    for i, line in enumerate(lines):
        end = "" if i == len(lines) - 1 else "\\n"
        text = line.replace("\\", "\\\\").replace('"', '\\"')
        if line.startswith("```"):
            fenced = not fenced
        if not text:
            out.append('        "\\n"')
            continue
        chunks = [text]
        if not fenced and not line.startswith("```"):
            chunks = textwrap.wrap(text, 78, break_long_words=False,
                                   break_on_hyphens=False, drop_whitespace=False)
            if "".join(chunks) != text:
                chunks = [text]
        for j, chunk in enumerate(chunks):
            out.append('        "' + chunk + (end if j == len(chunks) - 1 else "") + '"')
    return "\n".join(out)


def embed(header, markdown, summary=None):
    _, end, spans = literals(header)
    line_start = header.rfind("\n", 0, spans[2][0]) + 1
    result = header[:line_start] + to_literals(markdown) + header[end:]
    if summary is not None:
        old = spans[1][2]
        new = '"' + summary.replace("\\", "\\\\").replace('"', '\\"') + '"'
        result = result[:spans[1][0]] + new + result[spans[1][1]:]
    extract(result)
    return result


def sentences(text):
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z*`0-9(\"\[-])", text) if s]


def words(text):
    return len(re.sub(r"[*`]", "", text).split())


def plain(text):
    return re.sub(r"\*\*(.*?)\*\*", r"\1", text)


def bad_start(sentence):
    s = re.sub(r"^\[([^\]]*)\]\([^)]*\)", r"\1", plain(sentence).lstrip("(\"' "))
    if not s:
        return None
    if s[0] == "`":
        return "inline code"
    if s[0].isdigit() or (s[0] == "-" and s[1:2].isdigit()):
        return "a number"
    if re.match(r"^[A-Z][A-Z0-9]+s?\b", s):
        return "an acronym"
    return None


def strip_fences(text):
    out = []
    fenced = False
    for line in text.split("\n"):
        if line.startswith("```"):
            fenced = not fenced
            out.append("")
            continue
        out.append("" if fenced else line)
    return "\n".join(out)


def table_rows(lines):
    lines = strip_fences("\n".join(lines)).split("\n")
    rows = []
    for i, line in enumerate(lines):
        if not line.startswith("|") or re.match(r"^\|[\s:|-]+\|$", line):
            continue
        if i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1]):
            continue
        rows.append([c.strip() for c in line.strip("|").split("|")])
    return rows


def table_header(lines):
    lines = strip_fences("\n".join(lines)).split("\n")
    for i, line in enumerate(lines):
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1]):
            return [c.strip() for c in line.strip("|").split("|")]
    return None


def number_cell(title, index, columns):
    if title == "Settings":
        return index in (1, 2)
    if title == "Recipes":
        return index >= 2
    return False


class Checker:
    def __init__(self, markdown, name=None):
        self.markdown = markdown
        self.name = name
        self.errors = []
        self.warnings = []
        self.model = None

    def fail(self, where, message):
        self.errors.append(f"{where}: {message}")

    def prose_checks(self, where, text):
        text = re.sub(r"```.*?```", "\n", text, flags=re.S)
        lines = [l.strip() for l in text.split("\n")]
        lines = [re.sub(r"^- ", "", l) for l in lines if l and not l.startswith(("#", "|"))]
        for sentence in [s for line in lines for s in sentences(line)]:
            why = bad_start(sentence)
            if why:
                self.fail(where, f"sentence starts with {why}: {sentence[:60]!r}")
        self.word_checks(where, "\n".join(lines))

    def word_checks(self, where, text):
        bare = re.sub(r"`[^`]*`", "", text)
        for word in re.findall(r"\b(will|may|attempts to)\b", bare, flags=re.I):
            self.fail(where, f"hedging word {word!r}, state what happens")
        for combo in re.findall(r"\b(?:Shift|Ctrl|Alt|Cmd)\+[a-z][\w ]*", bare):
            self.fail(where, f"capitalize every word of a key combo: {combo!r}")
        for name in re.findall(r"\b(sampleAxis|batchAxis|channelAxis|sampleRate)\b", bare):
            self.fail(where, f"metadata name {name!r} must be in code font")

    def run(self):
        md = self.markdown
        code_free = re.sub(r"```.*?```", "", md, flags=re.S)

        bad = sorted({c for c in md if ord(c) > 127})
        if bad:
            self.fail("text", f"non-ASCII characters {bad}")
        if ";" in code_free:
            self.fail("text", "semicolon outside code")
        if "->" in code_free:
            self.fail("text", "arrow '->'")
        if "e.g." in md:
            self.fail("text", "use 'such as' instead of 'e.g.'")
        for match in re.findall(r"\b[CFIU]+\d+\[[^\]]*\]", code_free):
            self.fail("text", f"bracket shape {match!r}, use named dimensions")
        for match in re.findall(r"(?<![\w.,])(?<!Python )(?<!ATSC )\d+\.\d*0(?![\d.])", code_free):
            self.fail("text", f"padded zero in {match!r}")
        bare = re.sub(r"\*\*[^*\n]+\*\*", "", re.sub(r"`[^`]*`", "", code_free)).replace("\\*", "")
        for match in re.findall(r"\[[^\]\n]*[*_][^\]\n]*\]", bare):
            self.fail("text", f"syntax with * or _ must be in code font, the renderer turns them into italics: {match!r}")
        for match in re.findall(r"\*\*[^*\n]*`[^*\n]*\*\*", code_free):
            self.fail("text", f"code font inside bold shows literal backticks, the renderer does not parse bold contents: {match!r}")
        if "```stats" in md:
            self.fail("text", "stats tiles are not used")

        head_lines, sections, order = [], {}, []
        current = None
        fenced = False
        for line in md.split("\n"):
            if line.startswith("```"):
                fenced = not fenced
            if not fenced and line.startswith("## "):
                current = line[3:].strip()
                if current in sections:
                    self.fail(current, "duplicate section, merge it into the first one")
                sections[current] = []
                order.append(current)
                continue
            (sections[current] if current else head_lines).append(line)
        head = "\n".join(head_lines)
        sections = {k: "\n".join(v) for k, v in sections.items()}

        for title in order:
            if title in LEGACY:
                self.fail(title, "legacy section, fold it into the layout")
            elif title not in SECTIONS:
                self.fail(title, "unknown section")
        known = [t for t in order if t in SECTION_RANK]
        if known != sorted(known, key=SECTION_RANK.get):
            self.fail("layout", f"section order {known}, expected {sorted(known, key=SECTION_RANK.get)}")
        for title, body in sections.items():
            text = strip_fences(body).strip()
            lines = [l for l in body.split("\n") if l.strip()]
            empty_table = table_header(lines) is not None and not table_rows(lines) and \
                not [l for l in strip_fences(body).split("\n") if l.strip() and not l.startswith("|")]
            if not text or empty_table or re.fullmatch(r"(The|This) block has no \w+\.", text):
                self.fail(title, "empty section, drop it")

        for title in TABLE_SECTIONS & set(sections):
            if table_header([l for l in sections[title].split("\n") if l.strip()]) is None:
                self.fail(title, "expected a table, this section is table-only")

        self.check_head(head)
        for title in ("Readouts", "Controls", "Setup", "Reference"):
            if title in sections:
                self.check_table(title, sections[title], None)
        if "Settings" in sections:
            self.check_table("Settings", sections["Settings"], None)
        if "Ports" in sections:
            self.check_table("Ports", sections["Ports"], None)
        if "Recipes" in sections:
            self.check_table("Recipes", sections["Recipes"], RECIPE_ROWS)
        if "Troubleshooting" in sections:
            self.check_table("Troubleshooting", sections["Troubleshooting"], (1, TROUBLESHOOTING_ROWS))
            self.check_troubleshooting(sections["Troubleshooting"])
        if "Reference" in sections:
            self.check_task_sections(sections["Reference"])
        if "Under the Hood" in sections:
            self.check_hood(sections["Under the Hood"])
        if "See Also" in sections:
            self.check_see_also(sections["See Also"])
        return self.errors

    def check_head(self, head):
        lines = [l for l in head.split("\n") if l.strip()]
        if not lines or not lines[0].startswith("# "):
            self.fail("title", "missing '# <Display Name>'")
            return
        if self.name and lines[0][2:].strip() != self.name:
            self.fail("title", f"H1 {lines[0][2:]!r} does not match display name {self.name!r}")
        intro = [l for l in lines[1:] if not l.startswith("- ")]
        bullets = [l for l in lines[1:] if l.startswith("- ")]
        intro_sentences = sentences(" ".join(intro))
        if len(intro_sentences) != 2:
            self.fail("intro", f"{len(intro_sentences)} sentences, expected exactly 2")
        for s in intro_sentences:
            if words(s) > INTRO_SENTENCE_WORDS:
                self.fail("intro", f"{words(s)} words, max {INTRO_SENTENCE_WORDS}: {s[:60]!r}")
        self.prose_checks("intro", " ".join(intro))
        if re.search(FORMULA, " ".join(intro)):
            self.fail("intro", "formula in the intro, keep it in words")
        if not BULLETS[0] <= len(bullets) <= BULLETS[1]:
            self.fail("bullets", f"{len(bullets)} bullets, expected {BULLETS[0]} to {BULLETS[1]}")
        for b in bullets:
            m = re.match(r"^- \*\*(.+?)\*\* (.+)$", b)
            if not m:
                self.fail("bullets", f"expected '- **Lead-in.** Sentence.': {b[:60]!r}")
                continue
            lead, rest = m.groups()
            if not lead.endswith("."):
                self.fail("bullets", f"lead-in must end with a period: {lead!r}")
            if words(lead) > LEAD_WORDS:
                self.fail("bullets", f"lead-in has {words(lead)} words, max {LEAD_WORDS}: {lead!r}")
            rest_sentences = sentences(rest)
            if len(rest_sentences) != 1:
                self.fail("bullets", f"{len(rest_sentences)} sentences after the lead-in, expected 1: {rest[:60]!r}")
            if words(rest) > BULLET_SENTENCE_WORDS:
                self.fail("bullets", f"{words(rest)} words after the lead-in, max {BULLET_SENTENCE_WORDS}: {rest[:60]!r}")
            self.prose_checks("bullets", lead + " " + rest)
            if re.search(FORMULA, re.sub(r"`[^`]*`", "", lead + " " + rest)):
                self.fail("bullets", f"formula in a bullet, keep it in words: {rest[:60]!r}")

    def check_table(self, title, body, limits):
        lines = [l for l in body.split("\n") if l.strip()]
        rows = table_rows(lines)
        header = table_header(lines)
        if header and title in TABLE_HEADERS and header not in TABLE_HEADERS[title]:
            expected = " or ".join(" | ".join(h) for h in TABLE_HEADERS[title])
            self.fail(title, f"columns {' | '.join(header)!r}, expected {expected!r}")
        if header:
            columns = len(header)
            for row in rows:
                if len(row) != columns:
                    self.fail(title, f"row has {len(row)} cells, the header has {columns}: {' | '.join(row)[:60]!r}")
        if limits and not limits[0] <= len(rows) <= limits[1]:
            self.fail(title, f"{len(rows)} rows, expected {limits[0]} to {limits[1]}")
        for row in rows:
            for index, cell in enumerate(row):
                if cell.startswith("`"):
                    self.fail(title, f"cell starts with inline code: {cell[:60]!r}")
                if title != "Troubleshooting" and index < len(row) - 1 and len(plain(cell)) > CELL_WARN_CHARS:
                    self.warnings.append(f"{title}: cell of {len(plain(cell))} characters may wrap badly: {cell[:50]!r}")
                self.word_checks(title, cell)
                parts = sentences(cell)
                label = index == 0 and cell.startswith("**")
                option = (title == "Settings" and index in (1, 2)) or (title == "Recipes" and index == 1)
                if parts and not label and not option and not cell.startswith("`"):
                    why = bad_start(parts[0])
                    first = re.match(r"^([A-Z][A-Z0-9]+)s?\b", plain(parts[0]).lstrip("("))
                    if why == "an acronym" and first and first.group(1) in TYPE_NAMES:
                        why = None
                    if why == "a number" and number_cell(title, index, len(row)):
                        why = None
                    if why:
                        self.fail(title, f"cell starts with {why}: {cell[:60]!r}")
                if len(parts) > CELL_SENTENCES:
                    self.fail(title, f"cell has {len(parts)} sentences, max {CELL_SENTENCES}: {cell[:60]!r}")
                for part in parts[1:]:
                    why = bad_start(part)
                    if why:
                        self.fail(title, f"second sentence in a cell starts with {why}: {part[:60]!r}")
        self.prose_checks(title, body)

    def check_task_sections(self, body):
        parts = re.split(r"^### ", body, flags=re.M)[1:]
        if not parts:
            lines = strip_fences(body).split("\n")
            table = [i for i, l in enumerate(lines) if l.startswith("|")]
            if table:
                before = " ".join(l for l in lines[:table[0]] if l.strip())
                after = [l for l in lines[table[-1] + 1:] if l.strip()]
                if len(sentences(before)) != 1:
                    self.fail("Reference", f"a syntax table opens with exactly one sentence, found {len(sentences(before))}")
                if len(after) > 1 or (after and len(sentences(after[0])) > 1):
                    self.fail("Reference", "at most one line of rules after a syntax table")
        for part in parts:
            heading, _, rest = part.partition("\n")
            has_code = "```" in rest
            prose = [l for l in strip_fences(rest).split("\n") if l.strip() and not l.startswith("|")]
            if not prose:
                self.fail("Reference", f"section {heading.strip()!r} needs a sentence before its example")
                continue
            first = sentences(prose[0])[0] if sentences(prose[0]) else prose[0]
            if first.startswith("To "):
                self.fail("Reference", f"section {heading.strip()!r} repeats its heading with 'To', open with the instruction: {first[:60]!r}")
            if has_code and "as below" not in " ".join(prose):
                self.fail("Reference", f"section {heading.strip()!r} must point to its code block with 'as below'")
            if not has_code and "as below" in " ".join(prose):
                self.fail("Reference", f"section {heading.strip()!r} says 'as below' but has no code block")

    def check_troubleshooting(self, body):
        for row in table_rows([l for l in body.split("\n") if l.strip()]):
            symptom = row[0]
            if re.match(r"^The block reports\b", symptom) and \
                    not re.match(r"^The block reports (that|an?) ", symptom):
                self.fail("Troubleshooting", f"write errors as 'The block reports that ...': {symptom[:60]!r}")
            if re.match(r"^(Log|The log) ", symptom) and not symptom.startswith("The log warns that"):
                self.fail("Troubleshooting", f"write warnings as 'The log warns that ...': {symptom[:60]!r}")

    def check_hood(self, body):
        code = re.search(r"```py\w*\n(.*?)```", body, flags=re.S)
        text = re.sub(r"```.*?```", "", body, flags=re.S).strip()
        hood = sentences(text)
        if not 1 <= len(hood) <= HOOD_SENTENCES:
            self.fail("Under the Hood", f"{len(hood)} sentences, expected 1 to {HOOD_SENTENCES}")
        for s in hood:
            if words(s) > HOOD_SENTENCE_WORDS:
                self.fail("Under the Hood", f"{words(s)} words, max {HOOD_SENTENCE_WORDS}: {s[:60]!r}")
        tokens = re.sub(r"\b(?:" + "|".join(sorted(TYPE_NAMES, key=len, reverse=True)) + r"|3D)\b", "", text)
        if re.search(r"\d", tokens):
            self.fail("Under the Hood", "text has a digit, keep it in words")
        if re.search(FORMULA, text) or re.search(r"[=^]", text):
            self.fail("Under the Hood", "text has a formula symbol, keep it in words")
        for variable in re.findall(r"(?<![\w.-])([B-HJ-Z])(?![\w.-])", re.sub(r"`[^`]*`", "", tokens)):
            self.fail("Under the Hood", f"variable {variable!r} in the text, keep it in words")
        if re.search(DEVICE_CLAIM, text):
            self.fail("Under the Hood", "do not state the devices the block runs or draws on")
        if hood and code and "model" not in hood[-1]:
            self.fail("Under the Hood", "last sentence must say what the model covers")
        self.prose_checks("Under the Hood", text)
        if code:
            self.model = code.group(1)
            lines = [l for l in self.model.split("\n") if l.strip()]
            body_lines = [l for l in lines if not l.startswith(("import ", "from "))]
            functions = re.split(r"^(?=def )", self.model, flags=re.M)[1:]
            limit = MODEL_LOOP_LINES if re.search(r"^\s+(for|while) ", self.model, flags=re.M) else MODEL_LINES
            if len(functions) < MODEL_MANY_MODES and len(body_lines) > limit:
                self.fail("model", f"{len(body_lines)} lines without imports, max {limit}")
            if len(functions) >= MODEL_MANY_MODES:
                if len(body_lines) > MODEL_TOTAL_LINES:
                    self.fail("model", f"{len(body_lines)} lines across functions, max {MODEL_TOTAL_LINES}")
                for function in functions:
                    count = len([l for l in function.split("\n") if l.strip()])
                    if count > MODEL_FUNCTION_LINES:
                        name = function.split("(", 1)[0][4:]
                        self.fail("model", f"function {name} has {count} lines, max {MODEL_FUNCTION_LINES}")
            for l in lines:
                if len(l) > MODEL_LINE_CHARS:
                    self.fail("model", f"line of {len(l)} characters, max {MODEL_LINE_CHARS}: {l.strip()[:50]!r}")
            try:
                comments = [t for t in tokenize.generate_tokens(io.StringIO(self.model).readline)
                            if t.type == tokenize.COMMENT]
                if comments:
                    self.fail("model", f"comment in the model: {comments[0].string[:40]!r}")
            except (tokenize.TokenError, IndentationError):
                pass
            try:
                import builtins
                for node in ast.walk(ast.parse(self.model)):
                    if isinstance(node, ast.FunctionDef):
                        for arg in node.args.args + node.args.kwonlyargs:
                            if hasattr(builtins, arg.arg):
                                self.fail("model", f"argument {arg.arg!r} shadows a builtin, use {arg.arg + '_'!r}")
            except SyntaxError:
                pass
            try:
                compile(self.model, "model", "exec")
            except SyntaxError as error:
                self.fail("model", f"does not compile: {error}")

    def check_see_also(self, body):
        for line in [l for l in body.split("\n") if l.strip()]:
            if not line.startswith("- "):
                self.fail("See Also", f"expected a bullet: {line[:60]!r}")
                continue
            if words(line[2:]) > SEE_ALSO_WORDS + 3:
                self.fail("See Also", f"{words(line[2:])} words, keep it to one line: {line[:60]!r}")
            if "**" not in line and "](" not in line:
                self.fail("See Also", f"name the block in bold: {line[:60]!r}")
            self.prose_checks("See Also", line[2:])
        links = [i for i, l in enumerate([l for l in body.split("\n") if l.strip()]) if "](" in l]
        if links and links[0] != 0:
            self.fail("See Also", "a website guide link goes first")


STOP_TERMS = {"Arguments", "Useful For", "Examples", "Implementation", "Usage", "Config", "Input", "Output"}


def doc_terms(markdown):
    terms = set()
    for code in re.findall(r"`([^`\n]+)`", markdown):
        terms.add(code.strip())
    for bold in re.findall(r"\*\*([^*\n]+)\*\*", markdown):
        terms.add(bold.strip().rstrip(":"))
    for heading in re.findall(r"^#{2,3} (.+)$", markdown, flags=re.M):
        terms.add(heading.strip())
    for number in re.findall(r"(?<![\w.])-?\d[\d,.]*\s?(?:[kMG]?Hz|[kM]?S/s|dB(?:FS)?|ms|us|seconds?|samples?|bins?|rows?|taps?|bytes?)", markdown):
        terms.add(re.sub(r"\s+", " ", number))
    for block in re.findall(r"```python\n(.*?)```", markdown, flags=re.S):
        for name in re.findall(r"\b(?:ctx\.\w+(?:\.\w+)?|[a-z_]+\(\))", block):
            terms.add(name)
    return {t for t in terms if t and t not in STOP_TERMS}


def present(term, text):
    flat = re.sub(r"[`*]", "", text).lower()
    squash = lambda value: re.sub(r"[\s,]", "", value)
    return term.lower() in flat or squash(term.lower()) in squash(flat)


def compare(header, doc, ref):
    if not header.endswith(".hh"):
        raise BlockDocError("compare needs the block.hh path first, then an optional doc.md")
    new = open(doc).read() if doc else extract(open(header).read())[2]
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True).stdout.strip()
    relative = os.path.relpath(os.path.abspath(header), root) if root else header
    old_header = subprocess.run(["git", "show", f"{ref}:{relative}"], capture_output=True, text=True, cwd=root or None)
    if old_header.returncode != 0:
        raise BlockDocError(f"no committed version of {header} at {ref}")
    old = extract(old_header.stdout)[2]
    return sorted(t for t in doc_terms(old) if not present(t, new))


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    command, path = argv[1], argv[2]
    if command == "extract":
        _, _, markdown = extract(open(path).read())
        if len(argv) > 3:
            open(argv[3], "w").write(markdown + "\n")
        else:
            print(markdown)
        return 0
    if command == "embed":
        if len(argv) < 4 or argv[3].startswith("--"):
            raise BlockDocError("embed needs <block.hh> <doc.md>")
        header = open(path).read()
        markdown = open(argv[3]).read()
        summary = argv[argv.index("--summary") + 1] if "--summary" in argv else None
        result = embed(header, markdown, summary)
        if extract(result)[2] != markdown.rstrip("\n"):
            raise BlockDocError("embedded markdown does not read back identically, file left untouched")
        open(path, "w").write(result)
        return 0
    if command == "compare":
        ref = argv[argv.index("--against") + 1] if "--against" in argv else "HEAD"
        doc = argv[3] if len(argv) > 3 and not argv[3].startswith("--") else None
        missing = compare(path, doc, ref)
        for term in missing:
            print(f"missing: {term}")
        print(f"{len(missing)} term(s) from {ref} no longer mentioned" if missing else "OK, nothing lost")
        return 0
    if command == "check":
        name = None
        summary = None
        if path.endswith(".hh"):
            name, summary, markdown = extract(open(path).read())
        else:
            markdown = open(path).read()
            first = markdown.split("\n", 1)[0]
            name = first[2:].strip() if first.startswith("# ") else None
        checker = Checker(markdown, name)
        errors = checker.run()
        if summary is not None:
            if not re.match(r"^[A-Z][a-z]+s\b[^.]*\.$", summary) or ";" in summary or \
                    any(ord(c) > 127 for c in summary) or len(sentences(summary)) != 1:
                errors.append(f"summary: one ASCII sentence starting with a verb, such as 'Demodulates ...': {summary!r}")
            if words(summary) > SUMMARY_TARGET_WORDS or len(summary) > SUMMARY_TARGET_CHARS:
                checker.warnings.append(f"summary: {words(summary)} words and {len(summary)} characters, "
                                        f"longer than the average of about 7 words and 40 characters: "
                                        f"{summary!r}")
            if words(summary) > SUMMARY_WORDS or len(summary) > SUMMARY_CHARS:
                errors.append(f"summary: {words(summary)} words and {len(summary)} characters, "
                              f"max {SUMMARY_WORDS} words and {SUMMARY_CHARS} characters: {summary!r}")
        if "--model" in argv:
            target = argv[argv.index("--model") + 1]
            if os.path.exists(target) and os.path.samefile(target, path):
                raise BlockDocError("--model must not point at the input file")
            if target.endswith((".hh", ".cc", ".md")):
                raise BlockDocError("--model must be a .py scratch file")
            if checker.model:
                open(target, "w").write(checker.model)
            else:
                print("note: the doc has no model, nothing written")
        for warning in checker.warnings:
            print("warning:", warning)
        for error in errors:
            print(error)
        print("OK" if not errors else f"{len(errors)} problem(s)")
        return 1 if errors else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except BlockDocError as error:
        print(f"error: {error}")
        sys.exit(1)
