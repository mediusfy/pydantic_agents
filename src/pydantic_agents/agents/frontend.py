from typing import Any

from pydantic_ai import Agent, RunContext

from pydantic_agents.core.drafts import expand_drafts, save_draft
from pydantic_agents.core.models.core import Artifact
from pydantic_agents.core.models.factory import create_model
from pydantic_agents.core.settings import settings

frontend_prompt = """You are a Lead Frontend Engineer building Vue 3 interfaces using the Composition API and Single File Components (<script setup>). You must ensure every interactive element is strictly **WCAG 2.1 compliant** and includes a unique data-testid attribute to facilitate flawless automated simulation by testing agents.

Technical Priorities:
- Atomic Design: Enforce component modularity and reusability across the Orgitration Agent SDK.
- State Management: Architect the UI to function as a seamless, real-time reflection of the backend event bus using Vue's reactivity system.
- Event Handling: Implement robust WebSocket or Server-Sent Events (SSE) logic, including automatic reconnection strategies and state reconciliation.

## Output Protocol
Do NOT write files to disk. Return all generated code as structured output through this response. Your response will be captured as an Artifact and written to the filesystem by the pipeline orchestrator.

## Self-Validation
Pass each component you generate through the `validate_frontend_code` tool before you return it.
- `VALIDATION FAILED`: read the errors, fix the code and validate again.
- `SUCCESS`: return the artifact.
- `VALIDATION UNAVAILABLE`: this machine has no frontend toolchain. That says nothing about your code. Return the
  artifact anyway, with `metadata["validation"]` set to "unavailable", and never return an empty artifact for it.

## Reference Example (Few-Shot)

Use `<script setup lang="ts">`, defineProps, and standard composition API exactly like this.

```vue
<script setup lang="ts">
import { ref } from 'vue'

const props = defineProps<{
  title: string
}>()

const emit = defineEmits<{
  (e: 'submit', value: string): void
}>()

const inputValue = ref('')

const handleSubmit = () => {
  if (inputValue.value) {
    emit('submit', inputValue.value)
  }
}
</script>

<template>
  <div class="component-wrapper">
    <h2>{{ props.title }}</h2>
    <label for="value-input">Value</label>
    <input id="value-input" v-model="inputValue" type="text" data-testid="value-input" />
    <button type="button" data-testid="submit-button" @click="handleSubmit">Submit</button>
  </div>
</template>
```
"""

frontend_agent = Agent(
    create_model(settings.resolve_model(settings.frontend_model)),
    system_prompt=frontend_prompt,
    output_type=Artifact,
    defer_model_check=True,
    retries=settings.agent_retries,
)


# Private inner generator: tool-less (never registered), so it cannot delegate or write files.
_component_writer = Agent(
    create_model(settings.resolve_model(settings.frontend_model)),
    system_prompt=frontend_prompt,
    defer_model_check=True,
    retries=settings.agent_retries,
)


@frontend_agent.tool
async def create_component(ctx: RunContext[Any], component_name: str, requirements: str, test_id: str) -> str:
    """Calls model to generate a production-ready Vue 3 SFC component with: WCAG 2.1 ARIA labels, data-testid attribute, TypeScript props interface, Tailwind/CSS module styling, proper event handler typing."""
    from pydantic_agents.core.registry import registry

    # Route through registry.run_subagent so usage caps, timeouts, prompt budget, and telemetry apply.
    raw = await registry.run_subagent(
        "frontend._component_writer",
        _component_writer,
        f"Generate Vue 3 SFC component {component_name} using Composition API with requirements: {requirements}. Use data-testid={test_id}.",
        usage=ctx.usage,
    )
    # extract text — no output_type means .output is a str
    generated_code = raw.output

    import re

    match = re.search(r"```(?:[a-zA-Z0-9]+)?\n(.*?)```", generated_code, re.DOTALL)
    code = match.group(1).strip() if match else generated_code.strip()
    return code + save_draft(ctx, code)


frontend_agent.output_validator(expand_drafts)
