#!/usr/bin/env python3
"""wait_test.py <url> [rounds]: two requests that wait for each other. Start the server with -np 4 -kvu.
The server lets a new request copy the start of its prompt from a busy one. This test builds the case in which
the source loses what the other one is waiting for:
  busy    S + P      a long reply, keeps its slot
  old     S + C      a finished request, its text is still in slot X
  first   S + P + ..  goes to slot X and waits for "busy"; slot X still holds S + C
  second  S + C + ..  waits for slot X because of the old text there
  filler  a long unrelated prompt, so that first and second arrive during one batch
The slots are given in the requests: the server looks at slot X (0) before it looks at the slot of "second" (2). Needs 4 slots.
Lengths: S + P < S + C < first, so slot X stops at the length that "second" waits for.
Both must finish. Prints WAIT PASS, or WAIT HANG and the round."""
import json, random, sys, threading, time, urllib.request
U = sys.argv[1].rstrip('/'); N = int(sys.argv[2]) if len(sys.argv) > 2 else 12
rnd = random.Random(9)
W = ('river stone garden window paper silver morning letter bridge market forest yellow engine winter pocket ladder candle '
     'orange station blanket kitchen mirror basket copper island thunder velvet harbor meadow lantern').split()


def words(n, tag): return tag + ' ' + ' '.join(rnd.choice(W) for _ in range(n))


def post(prompt, n, slot, timeout, stream=False):
    q = urllib.request.Request(U + '/completion', json.dumps(dict(prompt=prompt, n_predict=n, temperature=0, ignore_eos=True, cache_prompt=True, id_slot=slot, stream=stream)).encode(), {'Content-Type': 'application/json'})
    return urllib.request.urlopen(q, timeout=timeout)


def ask(prompt, n, slot, out, key, timeout=60):
    t = time.time()
    try: r = json.load(post(prompt, n, slot, timeout)); out[key] = ('ok', round(time.time() - t, 2), r['timings'].get('cache_n'), r['content'])
    except Exception as e: out[key] = ('BAD', round(time.time() - t, 2), type(e).__name__, '')


shared = 0
for i in range(N):
    S = words(1500, f'Round {i}.'); P = words(700, ' Part P.'); C = words(1500, ' Part C.')
    b = post(S + P, 600, 1, 120, True); b.readline()            # the busy one has started to write
    o = {}; ask(S + C, 4, 0, o, 'old')                          # leaves S + C in slot X
    a = threading.Thread(target=ask, args=(S + P + words(1800, ' First.'), 8, 0, o, 'first'))
    c = threading.Thread(target=ask, args=(S + C + words(300, ' Second.'), 8, 2, o, 'second'))
    f = threading.Thread(target=ask, args=(words(5000, f'Filler {i}.'), 1, 3, o, 'filler'))
    f.start(); time.sleep(0.03 + 0.01 * (i % 6)); a.start(); time.sleep(0.012); c.start(); a.join(); c.join(); f.join()
    b.close()
    print(i, {k: v[:3] for k, v in o.items()}, flush=True)
    if any(v[0] != 'ok' for v in o.values()): print(f'WAIT HANG in round {i}'); sys.exit(1)
    time.sleep(0.3)
print('WAIT PASS', N, 'rounds')
