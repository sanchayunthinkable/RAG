"""Access control: document -> groups (acl.yaml) and user -> groups (users.yaml).

The ACL is attached to every chunk at ingestion time and enforced inside retrieval
(Qdrant payload filter + BM25 candidate mask), so restricted text never reaches the
reranker, the LLM, or the response.
"""
from __future__ import annotations

from fnmatch import fnmatch
from pathlib import Path

import yaml

from .config import PUBLIC_GROUP


class AclManifest:
    """acl.yaml:
        default: [employees]
        rules:             # first match wins; patterns are fnmatch globs on corpus-relative paths
          - match: "hr/*"
            groups: [hr]
    """

    def __init__(self, path: Path):
        data = yaml.safe_load(path.read_text()) if path.exists() else {}
        self.default: list[str] = data.get("default", [])
        self.rules: list[dict] = data.get("rules", [])

    def groups_for(self, doc_id: str) -> list[str]:
        for rule in self.rules:
            if fnmatch(doc_id, rule["match"]):
                return sorted(rule["groups"])
        if not self.default:
            raise ValueError(f"No ACL rule matches {doc_id} and no default is set")
        return sorted(self.default)


class UserDirectory:
    """users.yaml:  users: {alice: [employees, engineering]}
    Every known user implicitly gets the 'public' group. Unknown users get nothing.
    In production replace this with your IdP's group claims (OIDC/SAML)."""

    def __init__(self, path: Path):
        data = yaml.safe_load(path.read_text()) if path.exists() else {}
        self.users: dict[str, list[str]] = data.get("users", {})

    def groups(self, user: str) -> set[str] | None:
        if user not in self.users:
            return None
        return set(self.users[user]) | {PUBLIC_GROUP}
