# Serving Examples

Install vLLM and RLT and download the checkpoint first.
[Getting Started](../docs/getting-started.md) · [Model Recipes](../docs/model-recipes.md)

From the repository root, start one server.

```bash
bash examples/serve.sh varloop /path/to/inkling-varloop
```

Use `fixed /path/to/inkling-fixed` or `ouro /path/to/ouro` for the other
recipes. Additional serving arguments go after the checkpoint path.

In a second terminal, check health and request a full-depth completion.

```bash
curl --fail --silent --show-error http://localhost:8000/health
bash examples/request.sh http://localhost:8000 inkling
```

To select two decode loops for VarLoop, pass the optional argument.

```bash
bash examples/request.sh http://localhost:8000 inkling 2
```

Use `ouro` as the served model name for an Ouro server. See the
[request options](../docs/serving.md#request-level-loop-options) for Ouro's
adaptive exit fields.
