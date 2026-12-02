#!/usr/bin/env python3
"""Unpacks a bank of baked ARDY text embeddings (ardy_text.bin with its
ardy_text.json) into the files the plugin keeps: OUT/<sha256 of the
sentence>.bin, 4096 float32 each.

  tools/import_text_bank.py BANK_DIR models/prompts
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

bank, out = Path(sys.argv[1]), Path(sys.argv[2])
data = (bank / 'ardy_text.bin').read_bytes()
magic, count, width = data[:8], *struct.unpack_from('<II', data, 8)
assert magic == b'ARDYTXT1' and width == 4096
out.mkdir(parents=True, exist_ok=True)
for entry in json.loads((bank / 'ardy_text.json').read_text())['entries']:
    prompt = ' '.join(entry['prompt'].split())
    start = 16 + entry['index'] * width * 4
    (out / (hashlib.sha256(prompt.encode()).hexdigest() + '.bin')).write_bytes(data[start:start + width * 4])
print(count, 'embeddings in', out)
