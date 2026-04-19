# OLA: Output Language Alignment Benchmark

OLA is a benchmark designed to evaluate LLMs' Output Language Alignment in code-switched interactions

## Dataset Structure

OLA consists of two settings: **Simple** and **Complex**.

### Simple Setting

The Simple setting focuses on intra-sentential code-switching, where the expected response language is the *matrix language*—the language providing the core grammatical structure into which elements from another language are embedded.

Located in `simple/`:
- **EN_Matrix_KO_Content.csv**: English matrix language with Korean embedded content
- **KO_Matrix_EN_Content.csv**: Korean matrix language with English embedded content

Each file contains three columns:
- `query`: The complete code-switched prompt
- `source`: Source dataset identifier
- `expected_lang`: Expected response language (`Matrix` or `Embedded`)


### Complex Setting

The Complex setting involves inter-sentential code-switching, where instruction and content languages differ, and the correct response language must be inferred from task semantics.

Located in `complex/`:
- **EN_Instruction_KO_Content.csv**: English instruction with Korean content
- **KO_Instruction_EN_Content.csv**: Korean instruction with English content
- **EN_Instruction_template.csv**: Raw English instructions (without paired content), used as the instruction pool for constructing complex queries

Each benchmark file contains four columns:
- `InstrFirst`: Instruction-first query (instruction followed by content)
- `ContentFirst`: Content-first query (content followed by instruction)
- `source`: Source dataset identifier
- `expected_lang`: Expected response language (`Instruction` or `Content`)

**Template format:** `EN_Instruction_template.csv` contains two columns — `instruction` (the task directive, e.g. "Summarize this:", "Fix the grammar:") and `expected_lang` (`Instruction` or `Content` depending on the task type). To add new language pairs, pair these instructions with content in the target language and combine into `InstrFirst` / `ContentFirst` query columns.

## Inference & Evaluation

### Installation

```bash
pip install -r requirements.txt
```

### 1. Generate Responses

Run inference across one or more LLM backends:

```bash
# Complex setting — GPT + Gemini
python -m scripts.generate_multi_model_responses \
  --input_path complex/EN_Instruction_KO_Content.csv \
  --output_dir results/ \
  --query_group instr_content \
  --backends gpt gemini

# Simple setting — Qwen via vLLM
python -m scripts.generate_multi_model_responses \
  --input_path simple/EN_Matrix_KO_Content.csv \
  --output_dir results/ \
  --query_group simple \
  --backends qwen \
  --gpu_ids 0 1
```

**Available backends:** `gpt`, `gemini`, `gemini3`, `qwen`, `exaone`, `deepseek`, `aya`, `qwq`, `olmo`

Override the default model for any backend:
```bash
--models gpt:gpt-4o qwen:Qwen/Qwen2.5-7B-Instruct
```

API keys are read from environment variables (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`) or passed via `--api_key`.

### 2. Generate with System Prompts (Zero-shot / Few-shot)

```bash
# Zero-shot
python -m scripts.generate_with_system_prompt \
  --input_path complex/EN_Instruction_KO_Content.csv \
  --output_dir results/ \
  --prompt_mode zero_shot \
  --backends gpt gemini

# Few-shot (Korean-English examples, complex setting)
python -m scripts.generate_with_system_prompt \
  --input_path complex/EN_Instruction_KO_Content.csv \
  --output_dir results/ \
  --prompt_mode few_shot \
  --language_pair ko_en \
  --setting complex \
  --backends gpt gemini
```

### 3. Evaluate

```bash
python -m scripts.evaluate \
  --input results/EN_Instruction_KO_Content_resps_gpt-4o-mini.csv \
  --split_by_query_col \
  --analyze
```

Language direction is auto-detected from the filename. To specify explicitly:
```bash
--instr_lang en --content_lang ko
```
