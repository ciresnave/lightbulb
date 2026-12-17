# SPDX-License-Identifier: MIT OR Apache-2.0
"""Split a GGUF into two llama.cpp-style shards (`NAME-00001-of-00002.gguf`).

Usage: python scripts/split_gguf.py SRC.gguf OUT_DIR   (needs `pip install gguf`)
Shard 1 carries every metadata key; each shard carries split.no/count/tensors.count.
Used to check sharded-GGUF loading end to end (ROADMAP B5).
"""
import sys, os
from gguf import GGUFReader, GGUFWriter, GGUFValueType
src, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir, exist_ok=True)
r = GGUFReader(src)
arch = bytes(r.fields['general.architecture'].parts[-1]).decode()
tensors = list(r.tensors); n = len(tensors); half = n // 2
def array_value(f):
    if f.types[-1] == GGUFValueType.STRING:
        return [bytes(f.parts[j]).decode() for j in f.data]
    return [f.parts[j].tolist()[0] for j in f.data]


def add_field(w, k, f):
    t = f.types[0]
    if t == GGUFValueType.ARRAY:
        w.add_array(k, array_value(f))
    elif t == GGUFValueType.STRING:
        w.add_string(k, bytes(f.parts[-1]).decode())
    else:
        w.add_key_value(k, f.parts[-1][0].item(), t)


def copy_kv(w):
    for k, f in r.fields.items():
        if not (k.startswith('GGUF.') or k == 'general.architecture'):
            add_field(w, k, f)


for i, g in enumerate([tensors[:half], tensors[half:]], 1):
    p = os.path.join(outdir, f"model-{i:05d}-of-00002.gguf")
    w = GGUFWriter(p, arch)
    if i == 1: copy_kv(w)
    w.add_uint16('split.no', i - 1); w.add_uint16('split.count', 2); w.add_int32('split.tensors.count', n)
    for t in g: w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    print(p, os.path.getsize(p), len(g))
