# Agentic Mesh API endpoint roadmap

The mesh exposes named workflows through `POST /api/invoke`. For `qa.answer`, the service owns the prompt, optional Qdrant retrieval, and model selection. An LLM gateway serves a different caller need by letting applications supply their own prompts and use their existing model SDKs. See the [mesh README](README.md#query-the-agent-mesh) and [LiteLLM endpoint reference](https://docs.litellm.ai/docs/supported_endpoints).

## What to build first

- For the project's frontend or Finance app, implement the workflow behind `/api/invoke`.
- For a remote agent, expand the existing A2A interface to expose a real workflow. The mesh already discovers and calls remote peers. Its inbound `/a2a/message:send` handler serves `animal.name` and `monthly.report`.
- For an application that needs direct model access, implement the API contract its SDK already uses. Start with Chat Completions for general OpenAI-compatible clients, or Responses if the first client uses that API. A shared backend such as LiteLLM can handle provider routing behind the mesh and serve model SDK clients directly if both interfaces are needed.

## When each endpoint earns its place

| Endpoint | Add when |
| --- | --- |
| `/v1/chat/completions` | Other apps need a shared model endpoint with OpenAI-compatible message history and streaming. Match SDK request, response, and streaming formats. The current QA stream uses custom events. Include `/v1/models` if clients need discovery. |
| `/v1/responses` | A target client uses `client.responses.create()` or depends on Responses features such as structured output items and tool-call events. |
| `/v1/messages` | A target client needs the Anthropic SDK contract. Claude can also be used behind `qa.answer` through the model backend. |
| `/v1/embeddings` | A separate app or ingestion worker needs shared vector generation. The repo already embeds queries locally. Keep the query and document embedding models compatible with the Qdrant collection, or re-embed the documents when changing models. |
| `/v1/rerank` | Other apps need to rank their own retrieved candidates. If QA evaluations show relevant Qdrant results are ranked too low, try reranking inside QA first. |
| `/v1/images/*`, `/v1/audio/*` | A client needs image generation or editing, speech transcription, or text-to-speech. Reading scanned remittance notices calls for multimodal input or document extraction. |
| `/v1/batches` | Clients need to submit large asynchronous jobs and retrieve the results later, such as bulk evaluations or a document backlog. A scheduled workflow can also use upstream batches internally. |
| `/a2a` | Remote agents need standard discovery and task delegation for mesh workflows. Build on the existing agent card and inbound message handler. |
