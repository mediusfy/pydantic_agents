AGENT_TOOL_CATEGORIES = {
    "ba": ["web", "memory", "documentation", "a2a", "fs_read"],
    "backend": ["web", "search", "security", "validation", "go_build", "deps", "memory", "a2a", "fs_read"],
    "frontend": ["web", "search", "deps", "frontend_validation", "memory", "a2a", "fs_read"],
    "execution_manager": [],
    "production_impact": [],
    "test_recommendation": [],
    "test_eng": ["search", "validation", "go_build", "test_run", "memory", "a2a", "fs_read"],
    "qa_executor": ["validation", "go_build", "test_run", "memory", "a2a", "fs_read"],
    "sre": ["web", "security", "validation", "deps", "memory", "a2a", "fs_read"],
    # Verifiers get read and execute tools only: a gate that could delegate to the agent it judges is no gate.
    # Nor do they get memory: query_history only sees the current run, so a one-shot review finds nothing in it, and
    # each log_activity call is an extra request that resends the whole artifact. review and security judge the
    # artifact in the request; their secret scan runs in code (secret_scan_note), not as a tool the model has to
    # feed the artifact back into, and only the workspace tools (hidden while it is empty) remain.
    "quality_gate": ["validation", "go_build"],
    "review": ["code_review", "fs_read"],
    "security": ["code_review", "fs_read"],
    "docs": ["web", "documentation", "a2a", "fs_read"],
    "cto": ["search", "memory", "a2a", "fs_read"],
    "ux": ["web", "search", "memory", "documentation", "a2a", "fs_read"],
    "planner": ["web", "search", "memory", "a2a", "planning", "fs_read"],
    "service_engineer": ["search", "memory", "a2a"],
    # database and devops return their docs inside the Artifact; "documentation" (update_documentation, a PDF reader)
    # only added two tool schemas to every request.
    "database": ["web", "search", "memory", "a2a", "fs_read"],
    "devops": ["web", "search", "config_validation", "memory", "a2a", "fs_read"],
}


def get_tool_categories(agent_name: str) -> list[str]:
    return AGENT_TOOL_CATEGORIES.get(agent_name, [])
