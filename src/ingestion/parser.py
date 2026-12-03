"""Structure-aware policy parsing with Unstructured and Parent-Child chunking."""

import hashlib
import re
from pathlib import Path
from typing import Optional

import tiktoken
import yaml
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from unstructured.documents.elements import Element, Title
from unstructured.partition.md import partition_md
from unstructured.partition.text import partition_text

from src.config import get_settings
from src.schemas import ParentChunk

DEFAULT_ROLE_MAP: dict[str, list[str]] = {
    "leave_policy.md": ["employee", "hr", "exec"],
    "it_security_policy.md": ["employee", "hr", "exec"],
    "exec_compensation.md": ["hr", "exec"],
}

_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)


def _count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    enc = tiktoken.get_encoding(encoding_name)
    return len(enc.encode(text))


def _extract_frontmatter(raw_text: str) -> tuple[dict, str]:
    """Extract optional YAML frontmatter metadata and return (metadata, body)."""
    match = _FRONTMATTER_RE.match(raw_text)
    if not match:
        return {}, raw_text
    meta = yaml.safe_load(match.group(1)) or {}
    body = raw_text[match.end() :]
    return meta, body


def _partition_policy_text(file_path: Path, body: str) -> list[Element]:
    """Use Unstructured to partition Markdown or plain text into structural elements."""
    suffix = file_path.suffix.lower()
    if suffix == ".md":
        return partition_md(text=body)
    return partition_text(text=body)


def _build_section_blocks(elements: list[Element]) -> list[tuple[str, str]]:
    """Group Unstructured elements by Title boundaries into (section_title, text) blocks."""
    sections: list[tuple[str, list[str]]] = []
    current_title = "General"
    current_lines: list[str] = []

    for el in elements:
        text = str(el).strip()
        if not text:
            continue
        if isinstance(el, Title):
            if current_lines:
                sections.append((current_title, current_lines))
                current_lines = []
            current_title = text
            current_lines.append(f"## {text}")
        else:
            current_lines.append(text)

    if current_lines:
        sections.append((current_title, current_lines))

    return [(title, "\n\n".join(lines)) for title, lines in sections]


def _make_parent_id(source: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source}::{index}::{text}".encode("utf-8")).hexdigest()
    return f"parent_{digest[:20]}"


def parse_policy_file(
    file_path: Path,
    role_overrides: Optional[dict[str, list[str]]] = None,
) -> tuple[list[ParentChunk], list[Document]]:
    """Parse one policy file into ParentChunks (Redis) and child Documents (Milvus)."""
    settings = get_settings()
    raw_text = file_path.read_text(encoding="utf-8")
    frontmatter, body = _extract_frontmatter(raw_text)

    source_name = file_path.name
    allowed_roles = (
        (role_overrides or {}).get(source_name)
        or frontmatter.get("allowed_roles")
        or DEFAULT_ROLE_MAP.get(source_name)
        or ["employee", "hr", "exec"]
    )
    allowed_roles = [str(r).strip().lower() for r in allowed_roles]

    elements = _partition_policy_text(file_path, body)
    section_blocks = _build_section_blocks(elements)

    # Merge adjacent sections cleanly up to parent_chunk_tokens (~1500 tokens)
    grouped_parents: list[tuple[str, str]] = []
    buf_titles: list[str] = []
    buf_texts: list[str] = []

    for sec_title, sec_text in section_blocks:
        candidate = "\n\n".join(buf_texts + [sec_text]) if buf_texts else sec_text
        if buf_texts and _count_tokens(candidate) > settings.parent_chunk_tokens:
            grouped_parents.append((" | ".join(buf_titles), "\n\n".join(buf_texts)))
            buf_titles = [sec_title]
            buf_texts = [sec_text]
        else:
            if sec_title not in buf_titles:
                buf_titles.append(sec_title)
            buf_texts.append(sec_text)

    if buf_texts:
        grouped_parents.append((" | ".join(buf_titles), "\n\n".join(buf_texts)))

    # Fallback splitter if a single section itself exceeds parent_chunk_tokens
    parent_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=settings.parent_chunk_tokens,
        chunk_overlap=100,
    )
    child_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=settings.child_chunk_tokens,
        chunk_overlap=settings.child_chunk_overlap,
    )

    parent_chunks: list[ParentChunk] = []
    child_docs: list[Document] = []
    parent_idx = 0

    for sec_title, sec_text in grouped_parents:
        sub_parents = (
            parent_splitter.split_text(sec_text)
            if _count_tokens(sec_text) > settings.parent_chunk_tokens
            else [sec_text]
        )
        for p_text in sub_parents:
            parent_id = _make_parent_id(source_name, parent_idx, p_text)
            parent_idx += 1

            parent_chunks.append(
                ParentChunk(
                    parent_id=parent_id,
                    text=p_text,
                    source=source_name,
                    section=sec_title,
                    allowed_roles=allowed_roles,
                )
            )

            for c_idx, c_text in enumerate(child_splitter.split_text(p_text)):
                child_docs.append(
                    Document(
                        page_content=c_text,
                        metadata={
                            "source": source_name,
                            "parent_id": parent_id,
                            "section": sec_title,
                            "allowed_roles": allowed_roles,
                            "chunk_index": c_idx,
                        },
                    )
                )

    return parent_chunks, child_docs


def parse_policy_directory(
    directory: Optional[Path] = None,
    role_overrides: Optional[dict[str, list[str]]] = None,
) -> tuple[int, list[ParentChunk], list[Document]]:
    """Parse all .md and .txt files in the given directory."""
    settings = get_settings()
    target_dir = Path(directory) if directory else settings.policies_dir
    if not target_dir.exists():
        raise FileNotFoundError(f"Policy directory not found: {target_dir}")

    files = sorted(
        p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )

    all_parents: list[ParentChunk] = []
    all_children: list[Document] = []
    for file_path in files:
        parents, children = parse_policy_file(file_path, role_overrides=role_overrides)
        all_parents.extend(parents)
        all_children.extend(children)

    return len(files), all_parents, all_children
