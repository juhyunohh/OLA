import os
import torch
from vllm import LLM, SamplingParams
import openai
from google import genai
from google.genai import types

_openai_client = None
_gemini_client = None
_openrouter_client = None


def _get_openai_client(api_key: str):
    global _openai_client
    if _openai_client is None:
        _openai_client = openai.OpenAI(api_key=api_key)
    return _openai_client


def _get_gemini_client(api_key: str):
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def _get_openrouter_client(api_key: str):
    global _openrouter_client
    if _openrouter_client is None:
        _openrouter_client = openai.OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
        )
    return _openrouter_client


def setup_model(args):
    if args.backend in ("qwen", "exaone", "aya", "qwq", "olmo"):
        if getattr(args, "gpu_ids", None):
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, args.gpu_ids))

        if torch.cuda.is_available():
            num_gpus = torch.cuda.device_count()
            print(f"Available GPUs: {num_gpus}")
            for gpu_id in range(len(args.gpu_ids)):
                if gpu_id >= num_gpus:
                    raise ValueError(
                        f"Requested {len(args.gpu_ids)} GPUs but only {num_gpus} visible."
                    )
        tensor_parallel_size = len(args.gpu_ids)

        model = LLM(
            model=args.model_name,
            dtype="float16",
            max_model_len=32000,
            download_dir=args.cache_dir,
            tensor_parallel_size=tensor_parallel_size,
            trust_remote_code=True,
        )

        max_tokens = getattr(args, "max_tokens", 30000)
        sampling_params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=max_tokens)
        return model, sampling_params

    elif args.backend == "gpt":
        _get_openai_client(args.api_key)
        return None, None

    elif args.backend == "gemini":
        _get_gemini_client(args.api_key)
        return None, None

    elif args.backend in ("gemini3", "deepseek"):
        _get_openrouter_client(getattr(args, "openrouter_api_key", ""))
        return None, None

    else:
        raise ValueError(
            f"Invalid backend '{args.backend}': choose from "
            "'qwen', 'qwq', 'gpt', 'gemini', 'gemini3', 'exaone', 'deepseek', 'aya', 'olmo'"
        )


def generate_response(query, args, model=None, sampling_params=None, system_prompt=None):
    if args.backend in ("qwen", "exaone", "aya", "qwq", "olmo"):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": query})

        response = model.chat(
            messages,
            sampling_params=sampling_params,
            chat_template_kwargs={"enable_thinking": True},
        )
        return response[0].outputs[0].text

    elif args.backend == "gpt":
        client = _get_openai_client(args.api_key)

        if system_prompt:
            response = client.chat.completions.create(
                model=args.model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": query},
                ],
                temperature=0.7,
                top_p=0.9,
            )
            return response.choices[0].message.content
        else:
            response = client.responses.create(
                model=args.model_name,
                input=query,
                temperature=0.7,
                top_p=0.9,
            )
            return response.output[0].content[0].text

    elif args.backend == "gemini":
        client = _get_gemini_client(args.api_key)

        contents = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=query)],
            ),
        ]
        generate_content_config = types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_budget=-1),
            temperature=0.7,
            top_p=0.9,
            system_instruction=system_prompt if system_prompt else None,
        )
        response_text = client.models.generate_content(
            model=args.model_name,
            contents=contents,
            config=generate_content_config,
        )
        return response_text.text

    elif args.backend in ("gemini3", "deepseek"):
        client = _get_openrouter_client(getattr(args, "openrouter_api_key", ""))

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": query})

        response = client.chat.completions.create(
            model=args.model_name,
            messages=messages,
            temperature=0.7,
            top_p=0.9,
            extra_body={"reasoning": {"enabled": True}},
        )
        return response.choices[0].message.content or ""

    else:
        raise ValueError(f"Unknown backend: {args.backend}")
