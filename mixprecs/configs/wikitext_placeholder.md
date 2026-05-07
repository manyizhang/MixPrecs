# WikiText Placeholder

Use a local WikiText file here when running `eval-ppl`.

Suggested paths:
- `data/wikitext-2-raw/wiki.test.raw`
- `data/wikitext-103-raw/wiki.test.raw`

Example:

```bash
conda run -n mixprecs env PYTHONPATH=. python -m mixprecs eval-ppl \
  --model /data/zhangmy/workspace/models/Qwen3-8B \
  --data /data/zhangmy/workspace/data/wikitext-2-raw/wiki.test.raw \
  --output outputs/qwen3_8b_ppl_wikitext.json \
  --device cuda:0 \
  --seqlen 2048 \
  --max-samples 128
```

For plan-aware evaluation, add:

```bash
  --plan outputs/qwen3_8b_plan_bpw6_group_output_error_g144_s4_l128.json
```

If you do not have WikiText locally yet, place the dataset at one of the paths above and rerun the command.

