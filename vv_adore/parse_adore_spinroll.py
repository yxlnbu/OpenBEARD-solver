import re, sys

# Parse an ADORE 9.00 PRINT.txt: extract every per-ball Spin/Roll snapshot with its step+time.
# 9.00 "RE Rolling Velocity | Spin/Roll | Isothermal Lub Film | ..." table; fields (0-based after ball#):
#   0 rollVel_o 1 rollVel_i  2 SR_outer  3 SR_inner  4 film_o 5 film_i 6 redFac_o 7 redFac_i ...
path = sys.argv[1]
lines = open(path, encoding='utf-8', errors='replace').read().split('\n')

# step-time rows: "<step> <tau> <time_s> <outRot> <inRot> BallBearingTestCase"
steptime = {}  # line_index -> (step, time_s)
st_re = re.compile(r'^\s*(\d+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+\w')
for i, l in enumerate(lines):
    if 'TestCase' in l and 'Rec' not in l:
        m = st_re.match(l)
        if m:
            steptime[i] = (int(m.group(1)), float(m.group(3)))

def last_steptime(idx):
    best = None
    for li, v in steptime.items():
        if li < idx and (best is None or li > best[0]):
            best = (li, v)
    return best[1] if best else (None, None)

snaps = []
for i, l in enumerate(lines):
    if 'Spin/Roll' in l:
        # data rows start a few lines below (skip 2 subheader + blank lines)
        j = i + 1
        rows = []
        while j < len(lines) and len(rows) < 18:
            m = re.match(r'^\s*(\d+)\s+(.*)', lines[j])
            if m and int(m.group(1)) == len(rows) + 1:
                nums = re.findall(r'[-+]?\d*\.?\d+[eE][-+]?\d+|[-+]?\d+\.\d+', lines[j])
                rows.append([float(x) for x in nums])
            j += 1
        if len(rows) == 18:
            sr_out = [r[2] for r in rows]   # spin/roll outer
            sr_in  = [r[3] for r in rows]   # spin/roll inner
            step, t = last_steptime(i)
            snaps.append((step, t, min(sr_in), max(sr_in), sum(sr_in)/18,
                          min(sr_out), max(sr_out), sum(sr_out)/18))

if len(sys.argv) > 2:
    with open(sys.argv[2], 'w') as f:
        f.write("t_ms,ad_si_lo,ad_si_hi,ad_si_mean,ad_so_lo,ad_so_hi,ad_so_mean\n")
        for step, t, imn, imx, imean, omn, omx, omean in snaps:
            if t is None:
                continue
            f.write(f"{t*1e3:.5f},{imn:.5f},{imx:.5f},{imean:.5f},{omn:.5f},{omx:.5f},{omean:.5f}\n")
    print("wrote", sys.argv[2])

print(f"{path}: {len(snaps)} spin/roll snapshots")
print(f"{'step':>5} {'t(ms)':>9} | {'in_min':>7} {'in_max':>7} {'in_mean':>7} | {'out_min':>7} {'out_max':>7} {'out_mean':>7}")
for s in snaps:
    step, t, imn, imx, imean, omn, omx, omean = s
    tms = t*1e3 if t is not None else float('nan')
    print(f"{step:>5} {tms:>9.4f} | {imn:>7.4f} {imx:>7.4f} {imean:>7.4f} | {omn:>7.4f} {omx:>7.4f} {omean:>7.4f}")
