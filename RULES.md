# Project Rules

## Preserve existing API field names

Every bug fix, feature, and refactor must preserve all existing API field names exactly, including spelling, casing, and underscores. This applies to request body keys, multipart form fields, query and path parameters, response keys at every nesting level, and existing aliases across all endpoints.

Keep accepting existing request field names and returning existing response field names. Do not rename or remove an existing field, replace it with a new name, or move it to a different level of the payload. When a feature requires an additional field, add it alongside the existing fields.
