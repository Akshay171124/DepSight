"""Retriever interface shared by the RAG backends (RAG_BACKEND=numpy|langchain)."""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from ..knowledge.schemas import RefactoringPattern
from ..parser.chunker import CodeChunk

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class RAGContext:
    """Combined context from both knowledge bases."""
    code_chunks: list[CodeChunk] = field(default_factory=list)
    refactoring_patterns: list[RefactoringPattern] = field(default_factory=list)
    
    # Track sources for proper citation
    from_persistent_db: int = 0  # Count of chunks from pre-built DB
    from_user_project: int = 0   # Count of chunks from user's project
    
    def to_prompt(self) -> str:
        """Generate prompt context from retrieved items."""
        code_section = "\n\n".join(
            f"### {chunk.context_header}\n```python\n{chunk.source_code}\n```"
            for chunk in self.code_chunks
        )
        
        pattern_section = "\n\n".join(
            pattern.to_prompt_context()
            for pattern in self.refactoring_patterns
        )
        
        sections = []
        
        if self.code_chunks:
            sections.append(f"""## Code Being Analyzed (Problem Context)

The following code sections are relevant to your query:

{code_section}""")
        
        if self.refactoring_patterns:
            sections.append(f"""## Knowledge Base Sources (Cite These in Recommendations)

The following refactoring patterns from the knowledge base are relevant:

{pattern_section}""")
        else:
            sections.append("""## Knowledge Base Sources

No specific patterns matched. Use general software engineering best practices.""")
        
        return "\n\n".join(sections)

    def to_streamlit_display(
        self, 
        github_url: Optional[str] = None, 
        cdd_github_url: str = "https://github.com/Akshay171124/DepSight"
    ) -> str:
        """Generate display for Streamlit with proper citations."""
        output = []

        if self.code_chunks:
            output.append("<h4>🔍 Code Analyzed:</h4>")
            if self.from_persistent_db > 0 or self.from_user_project > 0:
                output.append(f"<p><em>Retrieved {len(self.code_chunks)} chunks "
                            f"({self.from_persistent_db} from knowledge base, "
                            f"{self.from_user_project} from current project)</em></p>")
            output.append("<ul>")
            for chunk in self.code_chunks:
                file_path_str = str(chunk.file_path)
                
                # Check if this is from persistent DB (Django KB)
                if chunk.source == 'persistent_db' or "django" in file_path_str.lower():
                    # Extract clean Django path from the file_path
                    # Handle paths like "/var/folders/.../T/tmpXXX/repo/tests/..." -> "tests/..."
                    if "/repo/" in file_path_str:
                        # Extract everything after "/repo/"
                        clean_path = file_path_str.split("/repo/")[-1]
                    elif "django" in file_path_str.lower():
                        # Find the 'django' part and everything after it
                        django_path_parts = file_path_str.split('django')
                        if len(django_path_parts) > 1:
                            clean_path = 'django' + django_path_parts[-1]
                            clean_path = clean_path.lstrip('/')
                        else:
                            clean_path = file_path_str
                    else:
                        clean_path = file_path_str
                    
                    django_url = f"https://github.com/django/django/blob/main/{clean_path}#L{chunk.start_line}-L{chunk.end_line}"
                    link_text = f"{Path(clean_path).name} (Lines {chunk.start_line}-{chunk.end_line})"
                    output.append(f'<li><a href="{django_url}" target="_blank">📄 {link_text}</a> <em>(Django KB)</em></li>')
                elif github_url:
                    # User project chunk - need to extract relative path
                    try:
                        # Extract relative path from repo root
                        # Handle paths like: /var/folders/.../repo_123/scipy/sparse/_dok.py -> scipy/sparse/_dok.py
                        relative_path = file_path_str
                        
                        # Common patterns to extract relative path
                        if "/repo_" in file_path_str:
                            # Pattern: .../repo_TIMESTAMP/actual/path
                            parts = file_path_str.split("/repo_")
                            if len(parts) > 1:
                                # Get everything after the repo directory
                                after_repo = parts[1].split("/", 1)
                                if len(after_repo) > 1:
                                    relative_path = after_repo[1]
                        elif "/extracted/" in file_path_str:
                            # Pattern: .../extracted/actual/path
                            relative_path = file_path_str.split("/extracted/", 1)[-1]
                        elif "/clone/" in file_path_str:
                            # Pattern: .../clone/actual/path
                            relative_path = file_path_str.split("/clone/", 1)[-1]
                        
                        # Build clean GitHub URL
                        line_link = f"{github_url}/blob/main/{relative_path}#L{chunk.start_line}-L{chunk.end_line}"
                        link_text = f"{Path(relative_path).name} (Lines {chunk.start_line}-{chunk.end_line})"
                        output.append(f'<li><a href="{line_link}" target="_blank">📄 {link_text}</a></li>')
                    except (ValueError, AttributeError) as e:
                        # Fallback to plain text if something goes wrong
                        output.append(f"<li>📄 {Path(file_path_str).name} (Lines {chunk.start_line}-{chunk.end_line})</li>")
                else:
                    # No GitHub URL available, show plain text
                    output.append(f"<li>📄 {Path(file_path_str).name} (Lines {chunk.start_line}-{chunk.end_line})</li>")
            output.append("</ul>")

        if self.refactoring_patterns:
            output.append("<h4>📚 Sources Cited for Recommendations:</h4>")
            output.append("<ul>")
            for pattern in self.refactoring_patterns:
                strategy = pattern.refactoring_strategy.value.replace("_", " ").title()
                complexity = pattern.complexity.value
                pattern_filename = f"{pattern.pattern_id}.yaml"
                pattern_url = f"{cdd_github_url}/blob/main/knowledge_base/patterns/{pattern_filename}"
                
                output.append(
                    f'<li>'
                    f'<a href="{pattern_url}" target="_blank"><strong>📖 {pattern.title}</strong></a><br/>'
                    f'<em>Source:</em> <a href="{pattern_url}" target="_blank"><code>knowledge_base/patterns/{pattern_filename}</code></a><br/>'
                    f'<em>Strategy:</em> {strategy} · '
                    f'<em>Complexity:</em> {complexity} · '
                    f'<em>Anti-pattern:</em> {pattern.anti_pattern.value}'
                    f'</li>'
                )
            output.append("</ul>")
        
        if not self.refactoring_patterns:
            output.append("<p><em>⚠️ No matching refactoring patterns found in knowledge base.</em></p>")

        return "\n".join(output)


def chunk_key(chunk: CodeChunk) -> tuple:
    """Identity of a chunk across backends: file and line span."""
    return (str(chunk.file_path), chunk.start_line, chunk.end_line)


def select_code_chunks(
    user_results: list[tuple[float, CodeChunk]],
    kb_results: list[tuple[float, CodeChunk]],
    n_code: int,
    min_from_kb: int = 0,
) -> list[CodeChunk]:
    """Pick the code chunks for a query from scored project and knowledge-base results.

    Both lists hold (cosine similarity, chunk), best first. The first
    `min_from_kb` slots go to the best knowledge-base chunks; the rest are
    filled from both sources by score. Both backends use this, so they differ
    only in how the scores are computed.
    """
    selected: list[CodeChunk] = []
    if min_from_kb > 0 and kb_results:
        selected.extend(chunk for _, chunk in kb_results[:min_from_kb])
        kb_results = kb_results[min_from_kb:]
    combined = sorted(user_results + kb_results, key=lambda r: -r[0])
    for _, chunk in combined[: n_code - len(selected)]:
        if chunk not in selected:
            selected.append(chunk)
    return selected


class Retriever(ABC):
    """What chat, explain and the Streamlit citations need from a RAG backend."""

    backend_name: str = ""

    @abstractmethod
    def index_code_chunks(self, chunks: list[CodeChunk], replace: bool = True) -> None:
        """Index the analysed project's chunks (kept for this session only)."""

    @abstractmethod
    def index_patterns(self, patterns: list[RefactoringPattern]) -> None:
        """Index the refactoring patterns."""

    @abstractmethod
    def retrieve(self, query: str, n_code: int = 5, n_patterns: int = 3, min_from_kb: int = 0) -> "RAGContext":
        """Top code chunks (project and knowledge base) and patterns for a query."""

    @abstractmethod
    def get_stats(self) -> dict:
        """Counts: persistent_chunks_available, persistent_chunks_loaded,
        user_chunks, total_code_chunks, patterns, total_entries."""
