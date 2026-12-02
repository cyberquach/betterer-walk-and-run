#!/usr/bin/env python3
"""Check the mod's C++ tokeniser against the reference token ids.

  tools/check_tokenizer.py [build/linux/core_test] [models/text_encoder]

Runs `core_test --tokens` over every prompt of tokenizer_tests.json (written
by tools/export_text_encoder.py from ARDY's own LLM2Vec pipeline) and compares
the ids and pool weights.
"""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    binary = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'build/linux/core_test'
    directory = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / 'models/text_encoder'
    data = json.loads((directory / 'tokenizer_tests.json').read_text(encoding='utf-8'))
    cases = data['tests'] + data['edge_cases']

    def escape(prompt):
        return prompt.replace('\\', '\\\\').replace('\n', '\\n').replace('\t', '\\t').replace('\r', '\\r')

    with tempfile.NamedTemporaryFile('w', suffix='.txt', encoding='utf-8', delete=False) as file:
        file.write(''.join(escape(case['prompt']) + '\n' for case in cases))
    lines = subprocess.run([str(binary), '--tokens', str(directory / 'tokenizer.bin'), file.name],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    Path(file.name).unlink()
    wrong = len(cases) - len(lines) if len(lines) < len(cases) else 0
    for case, line in zip(cases, lines):
        ids, pool = None, None
        if line != 'refused':
            left, right = line.split('|')
            ids, pool = [int(x) for x in left.split()], [float(x) for x in right.split()]
        if ids != case['input_ids'] or pool != [float(x) for x in case['pool_mask']]:
            wrong += 1
            print(f'{case["prompt"]!r}\n  want {case["input_ids"]}\n  got  {ids}')
    print(f'{len(cases) - wrong} of {len(cases)} prompts tokenised as the reference does')
    return 1 if wrong else 0


if __name__ == '__main__':
    sys.exit(main())
