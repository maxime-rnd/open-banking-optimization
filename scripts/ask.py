"""Ask a binary question through a SystemOne decision model."""

import argparse
import json

from openai import APIError, NotFoundError, OpenAI

from open_banking_optimization.benchmark import ModelConfig
from open_banking_optimization.predictors.decision import DecisionPredictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--ask", required=True)
    parser.add_argument("--model-name", default="tev1:0.8b")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env")
    args = parser.parse_args()
    settings = ModelConfig(
        model_type="decision",
        model_name=args.model_name,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )
    model, connection, _ = settings.resolve()
    if connection is None:
        parser.error("Missing decision endpoint")
    try:
        with OpenAI(**connection) as client:
            probability = DecisionPredictor(client, model).ask(args.text, args.ask)
    except NotFoundError:
        parser.error(
            f"Check /v1/systemone and the installed model. For Ollama run: ollama pull {model}"
        )
    except (APIError, TypeError, ValueError) as exc:
        parser.error(f"SystemOne request failed: {type(exc).__name__}")
    print(
        json.dumps(
            {
                "model": model,
                "p_true": probability,
                "p_false": 1 - probability,
                "answer": probability >= 0.5,
            }
        )
    )


if __name__ == "__main__":
    main()
