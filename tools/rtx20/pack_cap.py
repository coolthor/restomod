#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Put an output cap file into a model file, as metadata.

    pack_cap.py model.gguf cap.gguf out.gguf [--set general.name="My model"] ...
    pack_cap.py --show model.gguf

The tensors are copied byte for byte. The cap is stored under output_cap.*; engines that don't know these keys skip them.
"""
import argparse, os, struct, sys

SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # GGUF value types with a fixed size
F32, STR, ARR = 6, 8, 9


class Reader:
    def __init__(self, path):
        self.f = open(path, 'rb')
        magic, version, self.n_tensors, self.n_kv = struct.unpack('<4sIQQ', self.f.read(24))
        if magic != b'GGUF' or version not in (2, 3):
            sys.exit(f'{path} is not a GGUF v2 or v3 file')
        self.version, self.kv, self.tensors, align = version, [], [], 32
        for _ in range(self.n_kv):
            start = self.f.tell()
            key, kind = self.string().decode(), self.u32()
            value = self.value(kind)
            end = self.f.tell()
            self.f.seek(start)
            self.kv.append((key, kind, value, self.f.read(end - start)))
            if key == 'general.alignment':
                align = value
        start = self.f.tell()
        for _ in range(self.n_tensors):
            name = self.string().decode()
            dims = [self.u64() for _ in range(self.u32())]
            self.tensors.append((name, dims, self.u32(), self.u64()))
        end = self.f.tell()
        self.f.seek(start)
        self.tensor_info, self.align, self.data = self.f.read(end - start), align, end + -end % align

    def u32(self): return struct.unpack('<I', self.f.read(4))[0]
    def u64(self): return struct.unpack('<Q', self.f.read(8))[0]
    def string(self): return self.f.read(self.u64())

    def value(self, kind):
        if kind == STR:
            return self.string().decode('utf-8', 'replace')
        if kind == ARR:
            item, n = self.u32(), self.u64()
            if item in (STR, ARR):
                for _ in range(n):
                    self.value(item)
            else:
                self.f.seek(SIZE[item] * n, 1)
            return f'[{n} values]'
        raw = self.f.read(SIZE[kind])
        return struct.unpack('<' + {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[kind], raw)[0]

    def floats(self, name):
        for n, dims, kind, offset in self.tensors:
            if n == name:
                if kind != 0:
                    sys.exit(f'{name} is not in 32-bit floats')
                count = 1
                for d in dims:
                    count *= d
                self.f.seek(self.data + offset)
                return self.f.read(4 * count)
        return None


def text(s): return struct.pack('<Q', len(s.encode())) + s.encode()
def kv_string(key, s): return text(key) + struct.pack('<I', STR) + text(s)
def kv_f32(key, x): return text(key) + struct.pack('<If', F32, x)
def kv_floats(key, raw): return text(key) + struct.pack('<IIQ', ARR, F32, len(raw) // 4) + raw


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument('model')
p.add_argument('cap', nargs='?')
p.add_argument('out', nargs='?')
p.add_argument('--set', action='append', default=[], metavar='KEY=TEXT', help='replace or add a text field')
p.add_argument('--show', action='store_true', help='print the metadata and stop')
a = p.parse_args()

m = Reader(a.model)
if a.show:
    for key, kind, value, _ in m.kv:
        print(f'{key} = {str(value)[:110]!r}')
    print(len(m.tensors), 'tensors, data starts at', m.data)
    sys.exit()
if not a.cap or not a.out:
    p.error('give a model, a cap file and an output file')
if os.path.exists(a.out):
    sys.exit(f'{a.out} already exists')

c = Reader(a.cap)
strength = [v for k, _, v, _ in c.kv if k == 'cap.strength']
if not strength:
    sys.exit(f'{a.cap} has no cap.strength')
new = [kv_f32('output_cap.strength', strength[0])]
layers = sorted({int(n.split('.')[1]) for n, *_ in c.tensors if n.startswith('cap.')})
for il in layers:
    for what in ('dir', 'limit', 'add'):
        raw = c.floats(f'cap.{il}.{what}')
        if raw is not None:
            new.append(kv_floats(f'output_cap.{il}.{what}', raw))
        elif what != 'add':
            sys.exit(f'layer {il} has no {what}')

fields = dict(s.split('=', 1) for s in a.set)
keep = [raw for k, _, _, raw in m.kv if not k.startswith('output_cap.') and k not in fields]
new += [kv_string(k, v) for k, v in fields.items()]
head = struct.pack('<4sIQQ', b'GGUF', m.version, m.n_tensors, len(keep) + len(new)) + b''.join(keep) + b''.join(new) + m.tensor_info
head += b'\0' * (-len(head) % m.align)
with open(a.out + '.part', 'wb') as o:
    o.write(head)
    m.f.seek(m.data)
    while block := m.f.read(1 << 24):
        o.write(block)
size = os.path.getsize(a.out + '.part')
if size - len(head) != os.path.getsize(a.model) - m.data:
    sys.exit('the copy is incomplete')
os.rename(a.out + '.part', a.out)
print(f'{a.out}: {size} bytes, cap on {len(layers)} layers, strength {strength[0]:.2f}')
