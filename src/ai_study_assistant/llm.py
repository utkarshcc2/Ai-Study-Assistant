"""Multi-provider LLM adapters, grounded prompts, and quiz JSON parsing."""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterator
from typing import Protocol

from ai_study_assistant.models import Flashcard, QuizQuestion, RetrievedChunk
from ai_study_assistant.pptx_loader import strip_document_extension

OPENAI_COMPATIBLE_PRESETS: dict[str, tuple[str | None, str]] = {
    "openai": (None, "gpt-4o-mini"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1", "google/gemini-2.0-flash-001"),
    "ollama": ("http://localhost:11434/v1", "llama3.2"),
}


class LLMProvider(Protocol):
    """Protocol implemented by all chat completion backends."""

    provider_name: str
    model_name: str

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a completion given system and user prompts."""


class GeminiProvider:
    """Google Gemini chat adapter powered by LangChain."""

    def __init__(self, api_key: str, model_name: str = "gemini-2.5-flash") -> None:
        if not api_key.strip():
            raise ValueError("Google API key cannot be empty.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        self.provider_name = "gemini"
        self.model_name = model_name
        self._client = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=0.2,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Call Gemini via LangChain messages."""
        from langchain_core.messages import HumanMessage, SystemMessage

        response = self._client.invoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        content = response.content
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                str(item.get("text", item)) if isinstance(item, dict) else str(item)
                for item in content
            ]
            return "\n".join(parts).strip()
        return str(content).strip()

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Stream Gemini response chunks via LangChain."""
        from langchain_core.messages import HumanMessage, SystemMessage

        for chunk in self._client.stream(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        ):
            content = chunk.content
            if isinstance(content, str) and content:
                yield content
            elif isinstance(content, list):
                text = "".join(
                    str(item.get("text", item)) if isinstance(item, dict) else str(item)
                    for item in content
                )
                if text:
                    yield text

    def extract_image_text(self, image_png: bytes, prompt: str | None = None) -> str:
        """Transcribe text from a scanned PDF page image using Gemini multimodal vision."""
        from langchain_core.messages import HumanMessage

        b64 = base64.b64encode(image_png).decode("ascii")
        instruction = prompt or (
            "Transcribe all readable study text, headings, formulas, and bullet points from "
            "this scanned page verbatim in plain clean text."
        )
        response = self._client.invoke(
            [
                HumanMessage(
                    content=[
                        {"type": "text", "text": instruction},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ]
                )
            ]
        )
        content = response.content
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts = [
                str(item.get("text", item)) if isinstance(item, dict) else str(item)
                for item in content
            ]
            return "\n".join(parts).strip()
        return str(content).strip()


class OpenAICompatibleProvider:
    """Adapter for OpenAI, Groq, OpenRouter, and local Ollama servers."""

    def __init__(
        self,
        provider_name: str,
        api_key: str,
        model_name: str,
        base_url: str | None = None,
    ) -> None:
        from openai import OpenAI

        self.provider_name = provider_name
        self.model_name = model_name
        self._client = OpenAI(api_key=api_key or "ollama", base_url=base_url)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Call OpenAI-compatible chat completions endpoint."""
        completion = self._client.chat.completions.create(
            model=self.model_name,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        message = completion.choices[0].message.content
        return (message or "").strip()

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Stream tokens from OpenAI-compatible chat completions endpoint."""
        stream = self._client.chat.completions.create(
            model=self.model_name,
            temperature=0.2,
            stream=True,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta

    def extract_image_text(self, image_png: bytes, prompt: str | None = None) -> str:
        """Transcribe scanned page text via OpenAI-compatible vision endpoints."""
        if self.provider_name not in {"openai", "openrouter"}:
            return ""
        b64 = base64.b64encode(image_png).decode("ascii")
        instruction = prompt or (
            "Transcribe all readable study text, headings, formulas, and bullet points from "
            "this scanned page verbatim in plain clean text."
        )
        completion = self._client.chat.completions.create(
            model=self.model_name,
            temperature=0.0,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
        )
        message = completion.choices[0].message.content
        return (message or "").strip()


class ExtractiveFallbackProvider:
    """Offline study responder using grounded sentence extraction when no API key is set."""

    def __init__(self) -> None:
        self.provider_name = "offline-extractive"
        self.model_name = "extractive-rag-v1"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return grounded, clean study notes or quiz fallback without external API calls."""
        if "Return ONLY a valid JSON array" in user_prompt:
            return "[]"
        marker = "Study Material Context:\n"
        if marker not in user_prompt:
            return "Upload your study PDFs to extract grounded notes and citations."

        context_block = user_prompt.split(marker, maxsplit=1)[1]
        question = ""
        if "\n\nUser Question:" in context_block:
            context_block, q_part = context_block.split("\n\nUser Question:", maxsplit=1)
            question = q_part.strip()

        blocks = [b.strip() for b in context_block.split("\n\n") if b.strip()]
        if "structured study guide" in system_prompt.lower():
            return self._format_offline_summary(blocks[:8])
        limit = 6 if self._looks_like_overview(question) else 4
        return self._format_offline_qa(blocks[:limit], question)

    def stream_generate(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        """Yield formatted offline study notes in smooth token groups."""
        full_text = self.generate(system_prompt, user_prompt)
        parts = re.findall(r"\S+\s*", full_text)
        step = 3
        for idx in range(0, len(parts), step):
            yield "".join(parts[idx : idx + step])

    def _format_offline_qa(self, blocks: list[str], question: str) -> str:
        source_names = self._distinct_source_names(blocks)
        single_doc = len(source_names) <= 1
        is_overview = self._looks_like_overview(question)
        q_terms = {
            tok
            for tok in re.findall(r"[a-z0-9]+", question.lower())
            if len(tok) > 2
            and tok
            not in {
                "short",
                "brief",
                "briefly",
                "explain",
                "summary",
                "summarize",
                "what",
                "how",
                "why",
                "unit",
                "notes",
            }
        }

        sections: list[tuple[str, str, list[str]]] = []
        seen_text: set[str] = set()
        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            citation = self._compact_citation(lines[0], single_doc=single_doc)
            heading, candidates = self._extract_structured_points(lines[1:])
            if not candidates:
                continue

            if is_overview or not q_terms:
                ordered = candidates
            else:
                ordered = sorted(
                    candidates,
                    key=lambda s: self._score_point(s, q_terms),
                    reverse=True,
                )

            chosen: list[str] = []
            max_per_block = 3 if is_overview else 4
            for item in ordered:
                if self._is_example_only(item):
                    continue
                norm = re.sub(r"\W+", "", item.lower())[:55]
                if norm in seen_text:
                    continue
                seen_text.add(norm)
                chosen.append(self._bold_leading_term(item))
                if len(chosen) >= max_per_block:
                    break

            if chosen:
                sections.append((heading, citation, chosen))

        if not sections:
            return "I could not find this in the uploaded notes."

        if is_overview:
            return self._render_overview_answer(sections)
        return self._render_focused_answer(sections)

    def _render_overview_answer(self, sections: list[tuple[str, str, list[str]]]) -> str:
        intro_points: list[str] = []
        topic_blocks: list[str] = []
        seen_headings: set[str] = set()
        for heading, _citation, points in sections[:6]:
            added_to_intro = False
            if len(intro_points) < 2:
                intro_cand = next(
                    (p for p in points if len(p) >= 48),
                    points[0],
                )
                intro_points.append(intro_cand)
                added_to_intro = True
            detail_pts = (
                [p for p in points if not (added_to_intro and p == intro_points[-1])][:3]
                if len(points) > 1
                else points[:3]
            )
            if not detail_pts:
                continue
            title = heading or "Key Concepts"
            title_key = title.lower()
            bullet_lines = "\n".join(f"- {pt}" for pt in detail_pts)
            if title_key in seen_headings:
                topic_blocks.append(bullet_lines)
            else:
                seen_headings.add(title_key)
                topic_blocks.append(f"#### {title}\n{bullet_lines}")

        return (
            "### Short Summary\n"
            + "\n".join(f"- {line}" for line in intro_points)
            + "\n\n### Detailed Points by Topic\n"
            + "\n\n".join(topic_blocks)
        )

    def _render_focused_answer(self, sections: list[tuple[str, str, list[str]]]) -> str:
        top_heading, _top_cite, top_points = sections[0]
        short_line = top_points[0]

        detail_lines: list[str] = []
        for idx, (heading, _citation, points) in enumerate(sections[:4]):
            start_at = 1 if idx == 0 and len(points) > 1 else 0
            selected = points[start_at:] or points
            if heading:
                detail_lines.append(f"#### {heading}")
            for pt in selected[:3]:
                detail_lines.append(f"- {pt}")

        return (
            "### Short Explanation\n"
            f"- {short_line}\n\n"
            "### Detailed Points\n"
            + "\n".join(detail_lines)
        )

    def _format_offline_summary(self, blocks: list[str]) -> str:
        source_names = self._distinct_source_names(blocks)
        single_doc = len(source_names) <= 1
        topic_blocks: list[str] = []
        seen_text: set[str] = set()
        seen_headings: set[str] = set()
        for block in blocks:
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            citation = self._compact_citation(lines[0], single_doc=single_doc)
            sections = self._extract_subsection_blocks(lines[1:])
            if not sections:
                heading, candidates = self._extract_structured_points(lines[1:])
                sections = [(heading, candidates)]

            for heading, candidates in sections:
                bullets: list[str] = []
                for item in candidates:
                    if self._is_example_only(item):
                        continue
                    cleaned_item = re.sub(
                        r"^(?:Simple\s+Meaning|Meaning)\s*:\s+",
                        "",
                        item,
                        flags=re.I,
                    ).strip()
                    norm = re.sub(r"\W+", "", cleaned_item.lower())[:55]
                    if not cleaned_item or norm in seen_text:
                        continue
                    seen_text.add(norm)
                    bullets.append(f"- {self._bold_leading_term(cleaned_item)}")
                    if len(bullets) >= 4:
                        break
                if bullets:
                    _ = citation
                    title = heading or "Highlights"
                    title_key = title.lower()
                    if title_key in seen_headings and title != "Highlights":
                        topic_blocks.append("\n".join(bullets))
                    else:
                        seen_headings.add(title_key)
                        topic_blocks.append(f"#### {title}\n" + "\n".join(bullets))

        if not topic_blocks:
            return (
                "### Key Points from Notes\n"
                "- Upload structured PDF notes to generate a study guide."
            )
        return "### Study Guide — Key Concepts\n\n" + "\n\n".join(topic_blocks)

    @staticmethod
    def _looks_like_overview(question: str) -> bool:
        if re.search(r"\b(?:unit\s+\d+|chapter\s+\d+|all\s+units|syllabus)\b", question, re.I):
            return True
        tokens = re.findall(r"[a-z0-9]+", question.lower())
        generic = {
            "short",
            "brief",
            "briefly",
            "concise",
            "concisely",
            "quick",
            "quickly",
            "detail",
            "detailed",
            "details",
            "explain",
            "explanation",
            "summary",
            "summarize",
            "summarise",
            "overview",
            "notes",
            "note",
            "pdf",
            "document",
            "docs",
            "file",
            "points",
            "point",
            "key",
            "main",
            "important",
            "topics",
            "topic",
            "chapter",
            "chapters",
            "units",
            "unit",
            "all",
            "everything",
            "whole",
            "entire",
            "full",
            "complete",
            "this",
            "that",
            "about",
            "what",
            "is",
            "are",
            "in",
            "the",
            "of",
            "for",
            "to",
            "me",
            "give",
            "please",
            "tell",
            "tldr",
            "gist",
            "describe",
        }
        return bool(tokens) and all(tok in generic for tok in tokens)

    @staticmethod
    def _is_example_only(sentence: str) -> bool:
        """Return True when a sentence is just an orphaned 'Ex:' / 'Figure:' snippet."""
        return bool(
            re.match(
                r"^(?:ex|e\.g\.|example|examples|figure\s+\d+)\s*:",
                sentence.strip(),
                flags=re.I,
            )
        )

    @staticmethod
    def _is_section_heading(line: str) -> bool:
        """Detect clean section/unit headings like '1.1 Semantic Web' or 'Unit 2: ...'."""
        if re.match(r"^(?:unit\s+\d+\s*:|chapter\s+\d+\s*:|\d+\.\d+\s+[A-Z])", line, re.I):
            return len(line) <= 95
        return False

    @staticmethod
    def _is_boilerplate_line(line: str) -> bool:
        """Detect title-page banners, diagram fragments, table headers, and page markers."""
        stripped = line.strip()
        if not stripped:
            return True
        if stripped.startswith(('"', "\u201c", "\u2018")) or (
            stripped.count("\u201d") > stripped.count("\u201c")
        ):
            return True
        if re.search(
            r"(?:[, ]\s*(?:19|20)\d{2}\s*,?\s*pp?\.?$|[\u201d\"]\s+[A-Z][a-z]+\s+[A-Z])",
            stripped,
        ):
            return True
        if re.match(r"^(?:page\s+\d+(?:\s+of\s+\d+)?|figure\s+\d+\s*:)", line, re.I):
            return True
        if re.match(r"^(?:\d+\s+)?chapter\s+\d+\s*[•\-:]", line, re.I):
            return True
        if re.match(r"^draft\s+of\s+[a-z]+\s+\d{1,2},\s+\d{4}\.?$", line, re.I):
            return True
        if re.match(
            r"^[A-Z][a-z]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-z]+)?\s*&\s*"
            r"[A-Z][a-z]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-z]+)?\.?$",
            line,
        ):
            return True
        if re.match(r"^(?:\(\d+(?:\.\d+)+\)|/[0-9a-zA-Z]+|\[[^\]]+\]\s+\S+)", line):
            return True
        if re.search(
            r"\b(?:semester|complete\s+unit[-\s]?wise|easy\s+exam\s+notes|"
            r"simple\s+english,\s+clear\s+points|version\s+name\s*&\s*simple\s+analogy|"
            r"what\s+users\s+do\s*&\s*examples|name\s*&\s*simple\s*analogy|"
            r"tool\s+type|best\s+used\s+for|easy\s+exam\s+points)\b",
            line,
            re.I,
        ):
            return True
        if "•" in line and re.search(r"\b\d{2}[A-Z]{2,5}\d{2,4}[A-Z]?\b", line):
            return True
        if re.match(r"^(?:before|after)\s+bridge\s+removal", line, re.I):
            return True
        if re.match(r"^web\s+\d+(?:\.\d+)?$", line, re.I):
            return True
        # Diagram node-label lines like "A B C" or "0 1 0" or "ex:Alice ex:JavaCourse"
        if re.match(r"^(?:[A-Z]\s+){2,}[A-Z]$", line) or re.match(r"^(?:[01]\s+){2,}[01]$", line):
            return True
        if line.count("ex:") >= 2 and len(line) < 60:
            return True
        letters = [ch for ch in line if ch.isalpha()]
        upper_ratio = sum(1 for ch in letters if ch.isupper()) / len(letters) if letters else 0.0
        return bool(letters and upper_ratio > 0.78 and len(line) > 12)

    @classmethod
    def _filter_clean_parts(
        cls,
        raw_line: str,
        line_idx: int,
    ) -> list[str]:
        _ = line_idx
        parts = [
            p.strip()
            for p in re.split(
                r"(?<!\bp)(?<!\bpp)(?<!\bFig)(?<!\bEq)(?<!\bNo)(?<=[.!?])\s+",
                raw_line,
            )
            if p.strip()
        ]
        merged_parts = cls._attach_examples(parts)
        cleaned_out: list[str] = []
        for part in merged_parts:
            part = re.sub(r"^\d{3}\s+(?=[A-Z][a-z]{2,})", "", part).strip()
            if not part or cls._is_boilerplate_line(part):
                continue
            if re.search(
                r"(?:[=(\[:,;\-]|\s(?:and|or|to|of|for|with|from|in|on|by|the|a|an))$",
                part,
                re.I,
            ):
                continue
            if part[0].islower() or part[0] in "),.;:/":
                continue
            if re.match(r"^\d+(?:\.\d+)?\s*[,):]", part):
                continue
            if part.count(")") > part.count("(") or part.count("\u201d") > part.count("\u201c"):
                continue
            has_structure = bool(
                re.search(
                    r"[:=]|\b(?:is|are|was|were|means|uses|connects|shows|stores|defines|"
                    r"works|helps|builds|guarantees|occurs|allows|caches|removes|prevents|"
                    r"encodes|decodes|computes|learns|maps|generates|translates|attends|"
                    r"produces|predicts|represents|combines|tracks|ranks|counts|manages|"
                    r"handles|provides|enables|supports|evaluates|reduces|improves)\b",
                    part,
                    re.I,
                )
            )
            word_count = len(part.split())
            if word_count <= 6 and not has_structure:
                continue
            if not has_structure and (word_count < 7 or not part.endswith((".", "!", "?"))):
                continue
            if len(part) >= 24 or "=" in part or ":" in part:
                cleaned_out.append(part)
        return cleaned_out

    @classmethod
    def _extract_subsection_blocks(
        cls,
        body_lines: list[str],
    ) -> list[tuple[str, list[str]]]:
        """Split a chunk into clean (subheading, bullet_points) groups preserving X.Y topics."""
        blocks: list[tuple[str, list[str]]] = []
        current_heading = ""
        current_pts: list[str] = []

        def flush() -> None:
            if current_pts:
                blocks.append((current_heading, list(current_pts)))
                current_pts.clear()

        for idx, raw in enumerate(body_lines):
            cleaned = re.sub(r"^[•\-\*]\s*", "", raw).strip()
            if not cleaned or cls._is_boilerplate_line(cleaned):
                continue
            if cls._is_section_heading(cleaned):
                is_sub = bool(re.match(r"^\d+\.\d+\s+", cleaned))
                if is_sub or not current_heading:
                    flush()
                    current_heading = cleaned.rstrip(":")
                elif not current_pts:
                    current_heading = cleaned.rstrip(":")
                continue
            if cleaned.endswith(":") and len(cleaned) <= 55:
                continue
            current_pts.extend(cls._filter_clean_parts(cleaned, idx))

        flush()
        return blocks

    @classmethod
    def _extract_structured_points(cls, body_lines: list[str]) -> tuple[str, list[str]]:
        """Extract an optional section heading and clean, complete study points."""
        heading = ""
        units: list[str] = []
        for idx, raw in enumerate(body_lines):
            cleaned = re.sub(r"^[•\-\*]\s*", "", raw).strip()
            if not cleaned or cls._is_boilerplate_line(cleaned):
                continue
            if cls._is_section_heading(cleaned):
                is_sub = bool(re.match(r"^\d+\.\d+\s+", cleaned))
                if not heading or (
                    is_sub and re.match(r"^(?:unit|chapter)\s+\d+", heading, re.I)
                ):
                    heading = cleaned.rstrip(":")
                continue
            # Skip short category sub-labels ending with ':' (e.g., "3 Core Building Blocks:")
            if cleaned.endswith(":") and len(cleaned) <= 55:
                continue
            units.extend(cls._filter_clean_parts(cleaned, idx))

        return heading, units

    @classmethod
    def _attach_examples(cls, parts: list[str]) -> list[str]:
        """Keep 'Ex: ...' attached to the preceding concept instead of orphaned."""
        merged: list[str] = []
        for part in parts:
            if cls._is_example_only(part):
                if merged and len(merged[-1]) < 180:
                    merged[-1] = f"{merged[-1]} ({part})"
                continue
            merged.append(part)
        return merged

    @classmethod
    def _score_point(cls, sentence: str, q_terms: set[str]) -> tuple[int, int, int]:
        lower = sentence.lower()
        term_hits = sum(1 for t in q_terms if t in lower)
        is_meaning = 3 if lower.startswith(("simple meaning:", "what is ")) else 0
        has_def = (
            2
            if (":" in sentence or "=" in sentence or " is " in lower or " are " in lower)
            else 0
        )
        return (term_hits, is_meaning + has_def, min(len(sentence), 180))

    @staticmethod
    def _bold_leading_term(sentence: str) -> str:
        match = re.match(r"^([A-Za-z0-9+/\-() ]{2,42}?)\s*([:=])\s+(.+)$", sentence)
        if match:
            term, sep, rest = match.groups()
            if sep == ":":
                return f"**{term.strip()}:** {rest.strip()}"
            return f"**{term.strip()}** = {rest.strip()}"
        return sentence

    @staticmethod
    def _distinct_source_names(blocks: list[str]) -> set[str]:
        names: set[str] = set()
        for block in blocks:
            first = block.splitlines()[0].strip() if block.splitlines() else ""
            match = re.match(r"^\[\d+\]\s*\((.+?),\s*p\.(\d+)\):?$", first)
            if match:
                names.add(match.group(1))
        return names

    @staticmethod
    def _compact_citation(header: str, single_doc: bool = False) -> str:
        match = re.match(r"^\[\d+\]\s*\((.+?),\s*p\.(\d+)\):?$", header.strip())
        if match:
            name, page = match.group(1), match.group(2)
            if single_doc:
                return f"[p.{page}]"
            stem = strip_document_extension(name)
            short_name = stem[:18].rstrip() + "…" if len(stem) > 18 else stem
            return f"[{short_name} p.{page}]"
        return header.rstrip(":")


def stream_from_provider(
    provider: LLMProvider,
    system_prompt: str,
    user_prompt: str,
) -> Iterator[str]:
    """Stream tokens from any LLMProvider, falling back to single-shot generate()."""
    streamer = getattr(provider, "stream_generate", None)
    if callable(streamer):
        yield from streamer(system_prompt, user_prompt)
        return
    yield provider.generate(system_prompt, user_prompt)


def build_llm_provider(
    provider: str,
    api_key: str = "",
    model_name: str | None = None,
    base_url: str | None = None,
) -> LLMProvider:
    """Build an LLMProvider from provider name and credentials."""
    normalized = provider.strip().lower()
    if normalized == "offline":
        return ExtractiveFallbackProvider()
    if normalized == "gemini":
        if not api_key.strip():
            return ExtractiveFallbackProvider()
        return GeminiProvider(api_key=api_key, model_name=model_name or "gemini-2.5-flash")
    if normalized in OPENAI_COMPATIBLE_PRESETS:
        default_url, default_model = OPENAI_COMPATIBLE_PRESETS[normalized]
        if normalized != "ollama" and not api_key.strip():
            return ExtractiveFallbackProvider()
        return OpenAICompatibleProvider(
            provider_name=normalized,
            api_key=api_key or "ollama",
            model_name=model_name or default_model,
            base_url=base_url or default_url,
        )
    raise ValueError(f"Unsupported LLM provider: {provider}")


def format_context(sources: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit source/page tags for grounding."""
    blocks: list[str] = []
    for idx, item in enumerate(sources, start=1):
        c = item.chunk
        blocks.append(f"[{idx}] ({c.source}, p.{c.page}):\n{c.text}")
    return "\n\n".join(blocks)


def build_qa_prompts(
    question: str,
    sources: list[RetrievedChunk],
    chat_history: list[tuple[str, str]] | None = None,
) -> tuple[str, str]:
    """Build system and user prompts for strictly grounded study Q&A."""
    system_prompt = (
        "You are an accurate AI Study Assistant. Answer using ONLY the provided Study Material "
        "Context in clear student-friendly English structured as:\n"
        "### Short Explanation\n"
        "- 1-2 sentence direct overview.\n\n"
        "### Detailed Points\n"
        "- Bold key terms (`**Term:** explanation`) with real-life examples when present.\n"
        "Do NOT include bracketed citations like [p.X] or [filename p.X] inside the answer "
        "body; the interface shows clickable source pills below your answer. "
        "If the answer is not in the context, say: 'I could not find this in the uploaded notes.'"
    )
    history_text = ""
    if chat_history:
        recent = chat_history[-4:]
        turns = [f"Student: {q}\nAssistant: {a}" for q, a in recent]
        history_text = "Recent Conversation:\n" + "\n".join(turns) + "\n\n"

    context = format_context(sources)
    user_prompt = (
        f"{history_text}"
        f"Study Material Context:\n{context}\n\n"
        f"User Question: {question}"
    )
    return system_prompt, user_prompt


def build_summary_prompts(
    sources: list[RetrievedChunk],
    focus_topic: str = "",
) -> tuple[str, str]:
    """Build prompts for structured study guide generation."""
    system_prompt = (
        "You are an expert academic tutor. Create a structured study guide with clean, "
        "exam-ready study notes from the provided Study Material Context formatted as:\n"
        "### Quick Revision Summary\n"
        "- 2-3 high-level takeaways.\n\n"
        "### Unit & Topic Notes\n"
        "Use #### subheadings per topic with `**Key Term:** clear explanation` bullets and "
        "real-life examples when present. Do NOT include inline [p.X] or [filename p.X] tags "
        "in the text; source pages are linked separately."
    )
    topic_line = f"Focus topic: {focus_topic}\n\n" if focus_topic.strip() else ""
    user_prompt = f"{topic_line}Study Material Context:\n{format_context(sources)}"
    return system_prompt, user_prompt


def build_quiz_prompts(
    sources: list[RetrievedChunk],
    num_questions: int = 5,
    topic: str = "",
) -> tuple[str, str]:
    """Build prompts requesting a strict JSON array of grounded practice MCQs."""
    system_prompt = (
        "You are an exam preparation assistant. Generate grounded multiple-choice questions "
        "strictly from the provided Study Material Context."
    )
    topic_line = f"Topic focus: {topic}\n" if topic.strip() else ""
    user_prompt = (
        f"{topic_line}"
        f"Generate exactly {num_questions} multiple-choice questions.\n"
        "Return ONLY a valid JSON array of objects, each with keys:\n"
        '- "question": string\n'
        '- "options": array of 4 strings (e.g. ["A) ...", "B) ...", "C) ...", "D) ..."])\n'
        '- "correct_option": exact matching string from options\n'
        '- "explanation": 1-2 sentence explanation\n'
        '- "citation": "[filename p.X]"\n\n'
        f"Study Material Context:\n{format_context(sources)}"
    )
    return system_prompt, user_prompt


def parse_quiz_json(
    raw_text: str,
    sources: list[RetrievedChunk],
    num_questions: int = 4,
) -> list[QuizQuestion]:
    """Parse LLM JSON output into validated QuizQuestion models."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return _fallback_quiz_from_sources(sources, num_questions=num_questions)

    if not isinstance(parsed, list) or not parsed:
        return _fallback_quiz_from_sources(sources, num_questions=num_questions)

    questions: list[QuizQuestion] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        try:
            questions.append(QuizQuestion.model_validate(item))
        except Exception:
            continue

    return questions or _fallback_quiz_from_sources(sources, num_questions=num_questions)


def build_flashcard_prompts(
    sources: list[RetrievedChunk],
    num_cards: int = 6,
    topic: str = "",
) -> tuple[str, str]:
    """Build prompts requesting a strict JSON array of grounded study flashcards."""
    system_prompt = (
        "You are an exam preparation tutor. Create concise, memorable study flashcards "
        "grounded strictly in the provided Study Material Context."
    )
    topic_line = f"Topic focus: {topic}\n" if topic.strip() else ""
    user_prompt = (
        f"{topic_line}"
        f"Generate exactly {num_cards} flashcards.\n"
        "Return ONLY a valid JSON array of objects, each with keys:\n"
        '- "card_id": short id string (e.g. "card-1")\n'
        '- "front": concise question or term prompt\n'
        '- "back": clear 1-3 sentence explanation/answer\n'
        '- "hint": short 3-6 word memory cue\n'
        '- "citation": "[filename p.X]"\n\n'
        f"Study Material Context:\n{format_context(sources)}"
    )
    return system_prompt, user_prompt


def parse_flashcards_json(
    raw_text: str,
    sources: list[RetrievedChunk],
    num_cards: int = 6,
) -> list[Flashcard]:
    """Parse LLM JSON output into validated Flashcard models."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return _fallback_flashcards_from_sources(sources, num_cards=num_cards)

    if not isinstance(parsed, list) or not parsed:
        return _fallback_flashcards_from_sources(sources, num_cards=num_cards)

    cards: list[Flashcard] = []
    for idx, item in enumerate(parsed, start=1):
        if not isinstance(item, dict):
            continue
        payload = {"card_id": f"card-{idx}", **item}
        try:
            cards.append(Flashcard.model_validate(payload))
        except Exception:
            continue

    return cards or _fallback_flashcards_from_sources(sources, num_cards=num_cards)


def _fallback_flashcards_from_sources(
    sources: list[RetrievedChunk],
    num_cards: int = 6,
) -> list[Flashcard]:
    """Generate clean active-recall flashcards directly from note concepts offline."""
    if not sources:
        return []

    facts = _extract_concept_facts(sources)
    cards: list[Flashcard] = []
    seen_fronts: set[str] = set()

    for term, _short_def, full_def, item in facts:
        if len(cards) >= num_cards:
            break
        c = item.chunk
        copula = "are" if full_def.lower().startswith("are ") else "is"
        front = f"What {copula} {term}?"
        key = front.lower()
        if key in seen_fronts:
            continue
        seen_fronts.add(key)
        cards.append(
            Flashcard(
                card_id=f"offline-card-{len(cards) + 1}",
                front=front,
                back=full_def,
                hint=f"Active recall • Page {c.page}",
                citation=f"[{c.source} p.{c.page}]",
            )
        )

    # Top up remaining card slots using cleaned non-boilerplate sentences if fewer terms exist
    if len(cards) < num_cards:
        for item in sources:
            if len(cards) >= num_cards:
                break
            c = item.chunk
            _heading, pts = ExtractiveFallbackProvider._extract_structured_points(
                c.text.splitlines()
            )
            for sent in pts:
                if len(cards) >= num_cards:
                    break
                if (
                    ExtractiveFallbackProvider._is_example_only(sent)
                    or ExtractiveFallbackProvider._is_boilerplate_line(sent)
                ):
                    continue
                cleaned_sent = re.sub(
                    r"^(?:Simple\s+Meaning|Meaning)\s*:\s+",
                    "",
                    sent,
                    flags=re.I,
                ).strip()
                if not cleaned_sent or cleaned_sent[0].islower() or cleaned_sent[0] in "[(/":
                    continue
                words = cleaned_sent.split()
                if len(words) < 6:
                    continue
                front = f"Explain: {' '.join(words[:5]).rstrip('.,:')}..."
                if front.lower() in seen_fronts or any(
                    cleaned_sent == existing.back for existing in cards
                ):
                    continue
                seen_fronts.add(front.lower())
                cards.append(
                    Flashcard(
                        card_id=f"offline-card-{len(cards) + 1}",
                        front=front,
                        back=cleaned_sent,
                        hint=f"Active recall • Page {c.page}",
                        citation=f"[{c.source} p.{c.page}]",
                    )
                )

    return cards


_GENERIC_DEF_LABELS = {
    "simple meaning",
    "meaning",
    "why it is useful",
    "why we use",
    "why detect",
    "real-life",
    "real life",
    "real-life example",
    "real-life examples",
    "real life example",
    "real life examples",
    "example",
    "examples",
    "ex",
    "note",
    "notes",
    "formula",
    "key takeaway",
}

_FALLBACK_TERM_DISTRACTORS = [
    "Unrelated Storage Buffer",
    "Static Lookup Table",
    "Manual Batch Scheduler",
    "External Routing Proxy",
]

_FALLBACK_DEF_DISTRACTORS = [
    "Processes raw binary logs sequentially without indexing.",
    "Allocates fixed hardware interrupts strictly during boot time.",
    "Stores temporary display frames outside main memory.",
    "Encrypts outgoing network sockets with static keys only.",
]


def _shorten_quiz_text(text: str, max_len: int = 132) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 1].rsplit(" ", maxsplit=1)[0].rstrip(" ,;:-")
    return f"{cut}..."


_NON_CONCEPT_SUBJECTS = {
    "there",
    "here",
    "this",
    "that",
    "these",
    "those",
    "it",
    "they",
    "we",
    "you",
    "he",
    "she",
    "one",
    "two",
    "three",
    "another",
    "other",
    "others",
    "some",
    "many",
    "most",
    "all",
    "each",
    "every",
    "both",
    "few",
    "several",
    "none",
    "nothing",
    "something",
    "everything",
    "anything",
    "such",
    "below",
    "above",
    "first",
    "second",
    "third",
    "figure",
    "table",
    "equation",
    "eq",
    "section",
    "chapter",
    "unit",
    "example",
    "examples",
    "draft",
    "note",
    "notes",
    "page",
    "pages",
    "however",
    "therefore",
    "meanwhile",
    "instead",
    "moreover",
    "finally",
    "similarly",
    "thus",
    "now",
    "then",
}


def _extract_concept_facts(
    sources: list[RetrievedChunk],
) -> list[tuple[str, str, str, RetrievedChunk]]:
    """Extract unique (term, short_def, full_def, source_chunk) facts from retrieved chunks."""
    facts: list[tuple[str, str, str, RetrievedChunk]] = []
    seen_terms: set[str] = set()

    def add_fact(raw_term: str, raw_def: str, item: RetrievedChunk) -> None:
        term = re.sub(r"^\d+\.\d+\s*", "", raw_term).strip(" .:-•*")
        full_def = re.sub(r"\s+", " ", raw_def).strip()
        if (
            len(term) < 3
            or len(term) > 48
            or len(term.split()) > 6
            or len(full_def) < 16
            or term[0].islower()
            or term[0].isdigit()
            or "&" in term
            or bool(re.search(r"\b[A-Z]\.$", term))
        ):
            return
        lower_term = term.lower()
        first_word = lower_term.split()[0]
        if (
            lower_term in _GENERIC_DEF_LABELS
            or lower_term in _NON_CONCEPT_SUBJECTS
            or first_word in _NON_CONCEPT_SUBJECTS
            or lower_term in {"introduction", "overview", "summary", "conclusion"}
        ):
            return
        if lower_term.startswith(
            ("why ", "how ", "what ", "when ", "where ", "who ", "important ", "simple ")
        ):
            return
        if re.match(r"^(?:unit|chapter|module|section|part)\s+\d+\b", term, re.I):
            return
        if ExtractiveFallbackProvider._is_boilerplate_line(term):
            return
        key = re.sub(r"\W+", "", term.lower())
        if len(key) < 3 or key in seen_terms:
            return
        seen_terms.add(key)
        facts.append((term, _shorten_quiz_text(full_def), full_def, item))

    for item in sources:
        section_topics = [
            re.sub(r"\s*\([^)]*\)", "", m.group(1)).strip()
            for raw_ln in item.chunk.text.splitlines()
            for m in [re.match(r"^[•\-\*]?\s*\d+\.\d+\s+(.+)$", raw_ln.strip())]
            if m
        ]
        clean_heading = section_topics[-1] if section_topics else ""
        _heading, points = ExtractiveFallbackProvider._extract_structured_points(
            item.chunk.text.splitlines()
        )
        for pt in points:
            if ExtractiveFallbackProvider._is_example_only(pt):
                continue
            colon_match = re.match(
                r"^([A-Za-z0-9][A-Za-z0-9+/\-() &]{2,52}?)\s*[:=]\s+(.{16,})$",
                pt,
            )
            if colon_match:
                raw_term, raw_def = colon_match.groups()
                if raw_term.strip().lower() in _GENERIC_DEF_LABELS:
                    heading_tokens = [
                        tok
                        for tok in re.findall(r"[a-z0-9]+", clean_heading.lower())
                        if len(tok) >= 4
                    ]
                    if clean_heading and heading_tokens and any(
                        tok in raw_def.lower() for tok in heading_tokens
                    ):
                        add_fact(clean_heading, raw_def, item)
                else:
                    add_fact(raw_term, raw_def, item)
                continue

            verb_match = re.match(
                r"^(?:A|An|The)?\s*([A-Z][A-Za-z0-9+/\-() ]{2,44}?)\s+"
                r"(is|are|occurs when|stands for|stores|defines|guarantees|adds|"
                r"flushes|separates|caches|prevents|checks|connects|uses|means)\s+(.{16,})$",
                pt,
            )
            if verb_match:
                subj, verb, rest = verb_match.groups()
                add_fact(subj, f"{verb.capitalize()} {rest}", item)

    return facts


def _fallback_quiz_from_sources(
    sources: list[RetrievedChunk],
    num_questions: int = 4,
) -> list[QuizQuestion]:
    """Generate concept-driven MCQs from note definitions when running offline."""
    if not sources:
        return []

    facts = _extract_concept_facts(sources)
    letters = ["A", "B", "C", "D"]
    questions: list[QuizQuestion] = []

    if facts:
        for q_idx, (term, short_def, full_def, item) in enumerate(facts[:num_questions]):
            c = item.chunk
            ask_term = q_idx % 2 == 0
            if ask_term:
                prompt = f'Which concept from your notes best matches: "{short_def}"?'
                correct_raw = term
                pool = [t for t, _sd, _fd, _src in facts if t.lower() != term.lower()]
                fallback_pool = _FALLBACK_TERM_DISTRACTORS
            else:
                prompt = f"According to your notes, what best describes {term}?"
                correct_raw = short_def
                pool = [sd for t, sd, _fd, _src in facts if t.lower() != term.lower()]
                fallback_pool = _FALLBACK_DEF_DISTRACTORS

            distractors: list[str] = []
            seen_opts = {correct_raw.lower()}
            for cand in pool + fallback_pool:
                norm = cand.strip().lower()
                if norm not in seen_opts:
                    seen_opts.add(norm)
                    distractors.append(cand.strip())
                if len(distractors) >= 3:
                    break

            correct_pos = (q_idx * 3 + 1) % 4
            raw_choices = list(distractors[:3])
            raw_choices.insert(correct_pos, correct_raw)
            options = [f"{letters[i]}) {raw_choices[i]}" for i in range(4)]
            questions.append(
                QuizQuestion(
                    question=prompt,
                    options=options,
                    correct_option=options[correct_pos],
                    explanation=f"{term}: {full_def}",
                    citation=f"[{c.source} p.{c.page}]",
                )
            )
        return questions

    # Minimal sentence cloze fallback when notes lack 'Term: Definition' structure
    seen_q: set[str] = set()
    for q_idx, item in enumerate(sources):
        if len(questions) >= num_questions:
            break
        c = item.chunk
        _h, pts = ExtractiveFallbackProvider._extract_structured_points(c.text.splitlines())
        for sent in pts:
            words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{4,}", sent)
            if len(words) < 3:
                continue
            target_word = max(words, key=len)
            blanked = re.sub(rf"\b{re.escape(target_word)}\b", "______", sent, count=1)
            if blanked == sent or blanked in seen_q:
                continue
            seen_q.add(blanked)
            distractors = [
                w
                for w in _FALLBACK_TERM_DISTRACTORS
                if w.lower() != target_word.lower()
            ][:3]
            correct_pos = q_idx % 4
            raw_choices = list(distractors)
            raw_choices.insert(correct_pos, target_word)
            options = [f"{letters[i]}) {raw_choices[i]}" for i in range(4)]
            short_blank = _shorten_quiz_text(blanked, 118)
            prompt_text = f'Fill in the missing concept: "{short_blank}"'
            questions.append(
                QuizQuestion(
                    question=prompt_text,
                    options=options,
                    correct_option=options[correct_pos],
                    explanation=sent,
                    citation=f"[{c.source} p.{c.page}]",
                )
            )
            break
    return questions
