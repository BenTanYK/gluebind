"""Fix asset paths in the README when it is inlined into the docs site.

``docs/index.md`` pulls in ``README.md`` wholesale with a snippet, so the
README's image paths have to be written relative to the repository root for
GitHub to render them. On the built site the docs directory *is* the root, so
those same paths gain a spurious ``docs/`` segment. Strip it here.

This runs on the rendered HTML rather than the markdown, because the snippet
that inlines the README is a markdown extension - at ``on_page_markdown`` time
the page is still just the ``--8<--`` directive.
"""

import re

_DOCS_PREFIX = re.compile(r'(src|srcset)="docs/')


def on_page_content(html: str, page, config, files) -> str:
    """Rewrite ``docs/``-prefixed asset paths on the README-derived page."""
    if page.file.src_uri != "index.md":
        return html
    return _DOCS_PREFIX.sub(r'\1="', html)
