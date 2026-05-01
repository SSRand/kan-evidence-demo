from __future__ import annotations

import json

from kan_engine import ARTIFACT_ROOT, EXAMPLES, train_artifact, write_payload


def main() -> None:
    generated = []
    examples_dir = ARTIFACT_ROOT / "examples"

    for example in EXAMPLES:
        out_dir = examples_dir / example["id"]
        payload = train_artifact(example["expression"], label=example["label"], out_dir=out_dir)
        generated.append({**example, "artifact": payload})
        print(f"wrote {out_dir / 'artifacts.json'}")

    default_payload = generated[0]["artifact"]
    write_payload(ARTIFACT_ROOT, default_payload)

    examples_js = ARTIFACT_ROOT / "examples.js"
    examples_js.write_text("window.KAN_EXAMPLES = " + json.dumps({"examples": generated}) + ";\n", encoding="utf-8")
    print(f"wrote {ARTIFACT_ROOT / 'artifacts.json'}")
    print(f"wrote {ARTIFACT_ROOT / 'artifacts.js'}")
    print(f"wrote {examples_js}")


if __name__ == "__main__":
    main()
