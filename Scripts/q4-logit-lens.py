"""Summarize NOVA_Q4_LENS=1 Release test output. Layer indices are zero-based."""
import ast
import math
import re
import sys


def summarize(lines):
    traces = {}
    checks = {}
    for line in lines:
        if 'Q4-LENS index=' in line:
            d = dict(re.findall(r'(\w+)=([^\s]+)', line.split('Q4-LENS ', 1)[1]))
            traces.setdefault(int(d['index']), []).append(d)
        if 'Q4-CHECK index=' in line:
            index = int(re.search(r'index=(\d+)', line)[1])
            checks[index] = [ast.literal_eval(pair) for pair in re.findall(r'=(\[[^\]]+\])', line)]
    if not traces or traces.keys() != checks.keys():
        raise ValueError('missing trace or final projection control')
    for index, rows in sorted(traces.items()):
        p, actual_p, f, actual_f = checks[index]
        if p != actual_p or f != actual_f:
            raise ValueError(f'{index}: single-row readout differs from original: {checks[index]}')
        if len(rows) % 2:
            raise ValueError('missing residual')
        previous = 0.0
        for n, row in enumerate(rows):
            stages = ('MoE',) if n % 2 else ('QSA', 'GDN')
            if int(row['layer']) != n // 2 or row['stage'] not in stages:
                raise ValueError('incomplete or duplicate layer trace')
            if not all(math.isfinite(float(row[key])) for key in ('plain', 'flash', 'rms', 'change')):
                raise ValueError('non-finite lens value')
            delta = float(row['flash']) - float(row['plain'])
            if not (math.isclose(delta, float(row['delta']), abs_tol=1e-6) and
                    math.isclose(delta - previous, float(row['change']), abs_tol=1e-6)):
                raise ValueError('inconsistent margin or step')
            previous = delta
        if not (math.isclose(float(rows[-1]['plain']), p[0] - p[1], abs_tol=1e-6) and
                math.isclose(float(rows[-1]['flash']), f[0] - f[1], abs_tol=1e-6)):
            raise ValueError('last margin does not match the captured logits')
        print(f'index={index} layers={len(rows)//2} plain={p} flash={f} control=OK')
        def show(label, r):
            print(label, 'L'+r['layer'], r['stage'], *(k+'='+r[k] for k in ('plain','flash','delta','change','rms')))
        for key in ('rms', 'delta'):
            hit = next((r for r in rows if float(r[key]) != 0), None)
            if hit:
                show('first-'+key, hit)
        # A large positive step can undo a negative drift. Distinguish the
        # largest movement from the strongest push toward the DFlash token.
        for key in ('delta', 'change', 'rms'):
            peak = max(abs(float(r[key])) for r in rows)
            for r in rows:
                if abs(float(r[key])) == peak:
                    show('peak-'+key, r)
        show('toward-flash', min(rows, key=lambda r: float(r['change'])))
        for stage in sorted({r['stage'] for r in rows}):
            steps = [float(r['change']) for r in rows if r['stage'] == stage]
            print(stage, 'net=', sum(steps), 'absSum=', sum(map(abs, steps)))
        last = len(rows)
        while last and float(rows[last-1]['plain']) > 0 > float(rows[last-1]['flash']):
            last -= 1
        if last < len(rows):
            show('persistent-split', rows[last])
        show('final', rows[-1])


if __name__ == '__main__':
    with open(sys.argv[1], errors='replace') as log:
        summarize(log)
