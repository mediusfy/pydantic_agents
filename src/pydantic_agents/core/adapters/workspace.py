import json
import logging
import os

from pydantic_agents.core.models.core import Artifact
from pydantic_agents.core.writer import ArtifactWriter

logger = logging.getLogger(__name__)


def _tree(path: str, max_depth: int = 2) -> str:
    """An indented listing of ``path`` (at most ``max_depth`` levels, ten files per directory); "" if it is missing."""
    if not os.path.exists(path):
        return ""
    tree = []
    for root, dirs, files in os.walk(path):
        level = root.replace(path, "").count(os.sep)
        if level >= max_depth:
            dirs[:] = []
            continue
        indent = " " * 2 * level
        tree.append(f"{indent}{os.path.basename(root)}/")
        subindent = " " * 2 * (level + 1)
        for f in files[:10]:
            tree.append(f"{subindent}{f}")
    return "\n".join(tree)


def _labelled_tree(label: str, path: str) -> str | None:
    """``label`` followed by the directory tree, or None when there is nothing to show."""
    tree = _tree(path)
    return f"{label}\n{tree}" if tree else None


def _read_text(filepath: str, description: str) -> str:
    """The stripped contents of a file; "" (and a warning) if it cannot be read."""
    try:
        with open(filepath) as f:
            return f.read().strip()
    except Exception as e:
        logger.warning(f"Failed to read {description}: {e}")
        return ""


class WorkspaceContext:
    def __init__(self, root_dir: str = "."):
        self.root_dir = root_dir

    def _js_dependencies(self) -> str | None:
        path = os.path.join(self.root_dir, "package.json")
        if not os.path.exists(path):
            return None
        try:
            with open(path) as f:
                data = json.load(f)
            deps = [*data.get("dependencies", {}), *data.get("devDependencies", {})]
        except Exception:
            return None
        return f"JS/TS Dependencies: {', '.join(deps)}" if deps else None

    def _go_dependencies(self) -> str | None:
        path = os.path.join(self.root_dir, "go.mod")
        if not os.path.exists(path):
            return None
        try:
            with open(path) as f:
                deps = [line.strip().split()[0] for line in f if "require" in line or line.startswith("\t")]
        except Exception:
            return None
        return f"Go Dependencies: {', '.join(deps[:10])}..." if deps else None

    def get_repo_context(self) -> str:
        sections = [
            self._js_dependencies(),
            self._go_dependencies(),
            _labelled_tree("Existing Go Packages (pkg/):", os.path.join(self.root_dir, "pkg")),
            _labelled_tree(
                "Existing Frontend Components (src/components/):", os.path.join(self.root_dir, "src/components")
            ),
        ]
        context_lines = [section for section in sections if section]

        if not context_lines:
            return "REPOSITORY CONTEXT: No existing repository context found."

        return "REPOSITORY CONTEXT:\n" + "\n\n".join(context_lines)

    def _standard_file_blocks(self) -> list[tuple[str, str]]:
        blocks = []
        for filename in ["AGENTS.md", "CODING_STANDARDS.md"]:
            filepath = os.path.join(self.root_dir, filename)
            if not os.path.exists(filepath):
                continue
            content = _read_text(filepath, filename)
            if content:
                blocks.append((filename, f"### {filename}\n{content}"))
        return blocks

    def _adr_blocks(self) -> list[tuple[str, str]]:
        """One ``(name, text)`` per ADR, so the guideline budget can name each ADR it leaves out. The first carries
        the section heading; joined with blank lines they read as one ADR section."""
        adrs_dir = os.path.join(self.root_dir, "adrs")
        if not os.path.isdir(adrs_dir):
            return []
        blocks = []
        for filename in sorted(os.listdir(adrs_dir)):
            if not filename.endswith(".md"):
                continue
            content = _read_text(os.path.join(adrs_dir, filename), f"ADR {filename}")
            if content:
                blocks.append((f"adrs/{filename}", f"==== {filename} ====\n{content}"))
        if blocks:
            name, text = blocks[0]
            blocks[0] = (name, "### Architectural Decision Records (ADRs)\n" + text)
        return blocks

    def get_markdown_context(self, max_chars: int | None = None) -> str:
        """
        Reads local markdown files (AGENTS.md, CODING_STANDARDS.md, and adrs/*.md)
        to dynamically hydrate the agent prompts with repository-specific rules.

        The result goes into the BA, advisory and implementation prompts, so it is bounded by
        ``settings.workspace_guidelines_max_chars`` (``max_chars`` overrides it; 0 means no bound). Files are kept in
        order (AGENTS.md, CODING_STANDARDS.md, then each ADR); the file that crosses the budget is cut, and a marker
        names every file not shown, so the model knows the guidelines are incomplete.
        """
        blocks = self._standard_file_blocks() + self._adr_blocks()
        if not blocks:
            return ""

        # Imported here, as elsewhere in the adapters, so importing this module does not load the settings.
        from pydantic_agents.core.settings import settings

        budget = settings.workspace_guidelines_max_chars if max_chars is None else max_chars
        return "LOCAL REPOSITORY GUIDELINES:\n" + _within_budget(blocks, budget)


def _within_budget(blocks: list[tuple[str, str]], budget: int) -> str:
    """Join the texts of ``(name, text)`` blocks with blank lines, cutting at ``budget`` characters. Past the cut, a
    marker names every block not shown; a block counts as shown only if some of it beyond its heading lines fits."""
    texts = [text for _, text in blocks]
    joined = "\n\n".join(texts)
    if budget <= 0 or len(joined) <= budget:
        return joined
    kept: list[str] = []
    for index, text in enumerate(texts):
        room = budget - len("\n\n".join(kept)) - (2 if kept else 0)
        if len(text) <= room:
            kept.append(text)
            continue
        cut = text[:room].rstrip() if room > 0 else ""
        shown = _has_content(cut)
        if shown:
            kept.append(cut)
        left_out = [name for name, _ in blocks[index + 1 if shown else index :]]
        marker = f"[Guidelines truncated at {budget} characters"
        marker += f"; also not shown: {', '.join(left_out)}]" if left_out else "]"
        kept.append(marker)
        break
    return "\n\n".join(kept)


def _has_content(cut: str) -> bool:
    """Whether a cut guideline block holds more than its headings: the ``### file`` heading, and for the first ADR
    the ``==== name ====`` line under the section heading. A cut inside either is no content."""
    lines = cut.split("\n")[1:]  # the first line is always a heading
    return any(line.strip() and not line.startswith("==== ") for line in lines)


class ArtifactStorageAdapter:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir

    def write_artifacts(self, artifacts: list[Artifact]):
        if not artifacts:
            logger.warning("No artifacts to write.")
            return

        logger.info(f"Writing {len(artifacts)} artifacts to {self.output_dir}...")
        writer = ArtifactWriter(self.output_dir)
        for art in artifacts:
            writer.write(art)
        logger.info("Pipeline complete. Artifacts written to disk.")
